"""VolDec-V4: Pure-Vision Physically Decoupled Three-Branch Encoder.

Architecture (ZERO text encoder / JEPA predictor params at inference!):
  - Backbone: Frozen Cat2Real-DINOv3-384 + LoRA (rank=16, alpha=32) on last 6 blocks
  - Branch 1: z_series ∈ R^768   (Square Resize CLS -> HNSW coarse recall)
  - Branch 2: z_vol    ∈ R^256   (Letterbox -> 2D AR-aware RoPE Attention +
                                  Masked Strip Pooling + 32-d Fourier-AR envelope)
  - Branch 3: z_detail ∈ R^{64x128} (Letterbox 24x24 -> 8x8 masked avg+max pool
                                     for ColBERT MaxSim late interaction)

Split-forward optimization:
  Frozen prefix (embeddings, rope_embeddings, layers[:-lora_last_n]) executes inside
  torch.no_grad(), saving activation VRAM and ~2.5x training step time while remaining
  numerically identical to full backbone forward.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from voldec.models.voldec_v2 import LoRALinear


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class ARRoPEAttentionBlock(nn.Module):
    """Lightweight 2D Aspect-Ratio-Aware RoPE Transformer block on Letterbox patches.

    Computes isotropic metric coordinates (y_tilde, x_tilde) centered at the valid
    foreground centroid from patch_mask, rotates Q/K in 2D, and masks padded keys.
    """

    def __init__(self, dim: int = 256, num_heads: int = 4, mlp_ratio: float = 2.0, rope_base: float = 10.0):
        super().__init__()
        assert dim % num_heads == 0 and (dim // num_heads) % 4 == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.half_dim = self.head_dim // 2

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hid),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(mlp_hid, dim),
        )
        # Residual identity-init: preserve pre-trained Cat2Real spatial geometry at epoch 0
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # Frequencies for 2D axial rotary embedding (quarter head_dim per axis -> cos/sin pair)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.half_dim, 2).float() / self.half_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_2d_rope(self, patch_mask: torch.Tensor, dtype: torch.dtype):
        """Return cos_y, sin_y, cos_x, sin_x of shape (B, 1, H*W, half_dim)."""
        B, H, W = patch_mask.shape
        device = patch_mask.device
        with torch.autocast(device_type=device.type if device.type != "mps" else "cpu", enabled=False):
            m = patch_mask.float()
            ys = torch.arange(H, device=device, dtype=torch.float32)
            xs = torch.arange(W, device=device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)

            mass = m.sum(dim=(1, 2)).clamp(min=1.0)
            cy = (m * grid_y.unsqueeze(0)).sum(dim=(1, 2)) / mass
            cx = (m * grid_x.unsqueeze(0)).sum(dim=(1, 2)) / mass

            # Isotropic scaling by canvas half-side preserves physical aspect ratio!
            scale_ref = max(1.0, 0.5 * (max(H, W) - 1))
            y_rel = (grid_y.unsqueeze(0) - cy[:, None, None]) / scale_ref  # (B, H, W)
            x_rel = (grid_x.unsqueeze(0) - cx[:, None, None]) / scale_ref  # (B, H, W)

            ang_y = math.pi * y_rel.reshape(B, H * W, 1) * self.inv_freq[None, None, :]
            ang_x = math.pi * x_rel.reshape(B, H * W, 1) * self.inv_freq[None, None, :]
            ang_y = torch.cat([ang_y, ang_y], dim=-1)  # (B, N, half_dim)
            ang_x = torch.cat([ang_x, ang_x], dim=-1)

            cos_y = torch.cos(ang_y).unsqueeze(1).to(dtype)
            sin_y = torch.sin(ang_y).unsqueeze(1).to(dtype)
            cos_x = torch.cos(ang_x).unsqueeze(1).to(dtype)
            sin_x = torch.sin(ang_x).unsqueeze(1).to(dtype)
        return cos_y, sin_y, cos_x, sin_x

    def forward(self, x: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, H*W, dim), patch_mask: (B, H, W) in {0, 1}."""
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, heads, N, head_dim)

        cos_y, sin_y, cos_x, sin_x = self._build_2d_rope(patch_mask, q.dtype)
        qy, qx = q.chunk(2, dim=-1)
        ky, kx = k.chunk(2, dim=-1)
        qy = qy * cos_y + _rotate_half(qy) * sin_y
        qx = qx * cos_x + _rotate_half(qx) * sin_x
        ky = ky * cos_y + _rotate_half(ky) * sin_y
        kx = kx * cos_x + _rotate_half(kx) * sin_x
        q = torch.cat([qy, qx], dim=-1)
        k = torch.cat([ky, kx], dim=-1)

        # Scaled dot-product attention masking out invalid pad keys
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        valid_flat = (patch_mask.reshape(B, 1, 1, N) > 0.5)
        attn_logits = attn_logits.masked_fill(~valid_flat, -1e9)
        attn = torch.softmax(attn_logits, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        # Keep pure-pad positions clean
        x = x * (patch_mask.reshape(B, N, 1) > 0.5).to(x.dtype)
        return x


class ARRoPEStripPoolHead(nn.Module):
    """VolDec-V4 Geometry Branch: 2D AR-RoPE + FiLM + Strip Pooling + 32-d Fourier-AR Envelope.

    Splits z_vol (256-d) orthogonally into:
      - z_vis_224 (224-d): Homography-invariant visual geometry from 2D AR-RoPE + strip pooling
      - z_ar_32   (32-d):  Multi-scale Fourier-AR envelope + learned geo_meta residual
    Combined as:
      z_vol = normalize([sqrt(1 - ar_alpha) * z_vis_224, sqrt(ar_alpha) * z_ar_32])
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        out_dim: int = 256,
        rope_dim: int = 224,
        ar_dim: int = 32,
        meta_dim: int = 4,
        ar_alpha: float = 0.08,
        use_ar_meta: bool = True,
        use_contour_stem: bool = False,
    ):
        super().__init__()
        assert rope_dim + ar_dim == out_dim
        self.rope_dim = rope_dim
        self.ar_dim = ar_dim
        self.ar_alpha = float(ar_alpha)
        self.use_ar_meta = use_ar_meta
        self.use_contour_stem = bool(use_contour_stem)

        attn_dim = 256
        self.in_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, attn_dim),
        )
        if self.use_contour_stem:
            # Lightweight 2-ch (silhouette + Sobel edge) contour stem, zero-init final conv (~36K params)
            self.contour_stem = nn.Sequential(
                nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, attn_dim, kernel_size=1),
            )
            nn.init.zeros_(self.contour_stem[-1].weight)
            nn.init.zeros_(self.contour_stem[-1].bias)
        else:
            self.contour_stem = None
        self.rope_block = ARRoPEAttentionBlock(dim=attn_dim, num_heads=4, mlp_ratio=2.0)
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, attn_dim * 2),
        )
        # g_avg + h_mean + h_max + v_mean + v_max = 5 * attn_dim (+ geo_meta)
        in_pool = attn_dim * 5 + (meta_dim if use_ar_meta else 0)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_pool),
            nn.Linear(in_pool, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, rope_dim),
        )
        # Learned 16-d half of z_ar_32
        self.geo_proj = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, ar_dim - 16),
        )
        # Multi-scale Fourier frequencies on log(W/H) (4 freqs -> sin/cos = 8 dims)
        self.register_buffer("ar_freqs", torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32), persistent=False)

    def _build_fourier_ar(self, geo_meta: torch.Tensor) -> torch.Tensor:
        """Build 32-d normalized metric Fourier-AR envelope vector."""
        gm = geo_meta.float()
        log_ar = gm[:, 0:1]  # clip(log(W/H), -2.5, 2.5)
        wf = gm[:, 1:2]      # W/(W+H)
        hf = gm[:, 2:3]      # H/(W+H)
        ar_area = gm[:, 3:4] # area_ratio

        ang = log_ar * self.ar_freqs.unsqueeze(0)  # (B, 4)
        fixed_log = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # (B, 8)
        fixed_frac = torch.cat(
            [
                wf, hf, ar_area,
                torch.sin(math.pi * wf), torch.cos(math.pi * wf),
                torch.sin(math.pi * hf), torch.cos(math.pi * hf),
                torch.sin(math.pi * ar_area),
            ],
            dim=-1,
        )  # (B, 8)
        learned_16 = self.geo_proj(geo_meta).float()  # (B, 16)
        z_ar = torch.cat([fixed_log, fixed_frac, learned_16], dim=-1)  # (B, 32)
        return F.normalize(z_ar, dim=-1)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        return_grid_tokens: bool = False,
        vol_geo_map: torch.Tensor | None = None,
    ):
        B, N, _ = patch_tokens.shape
        H, W = patch_mask.shape[1], patch_mask.shape[2]
        assert H * W == N, f"Token mismatch: {N} vs {H}x{W}"

        h = self.in_proj(patch_tokens)
        if self.contour_stem is not None and vol_geo_map is not None:
            cm = self.contour_stem(vol_geo_map.to(dtype=self.contour_stem[0].weight.dtype))
            cm = F.interpolate(cm, size=(H, W), mode="bilinear", align_corners=False)
            h = h + cm.flatten(2).transpose(1, 2).to(dtype=h.dtype)
        h = self.rope_block(h, patch_mask)

        if self.use_ar_meta:
            gamma, beta = self.meta_mlp(geo_meta).chunk(2, dim=-1)
            h = h * (1.0 + 0.15 * torch.tanh(gamma.unsqueeze(1))) + 0.15 * beta.unsqueeze(1)
        vol_grid_tokens = h

        D = h.shape[-1]
        x = h.view(B, H, W, D)
        m = patch_mask.unsqueeze(-1).to(h.dtype)

        g_avg = (x * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)

        w_cnt = m.sum(dim=2).clamp(min=1.0)
        h_valid = (m.sum(dim=2) > 0).to(h.dtype)
        h_strips = (x * m).sum(dim=2) / w_cnt
        h_mean = (h_strips * h_valid).sum(dim=1) / h_valid.sum(dim=1).clamp(min=1.0)
        h_max = h_strips.masked_fill(h_valid <= 0, -1e4).max(dim=1).values

        h_cnt = m.sum(dim=1).clamp(min=1.0)
        w_valid = (m.sum(dim=1) > 0).to(h.dtype)
        v_strips = (x * m).sum(dim=1) / h_cnt
        v_mean = (v_strips * w_valid).sum(dim=1) / w_valid.sum(dim=1).clamp(min=1.0)
        v_max = v_strips.masked_fill(w_valid <= 0, -1e4).max(dim=1).values

        parts = [g_avg, h_mean, h_max, v_mean, v_max]
        if self.use_ar_meta:
            parts.append(geo_meta.to(h.dtype))
        z_vis = F.normalize(self.proj(torch.cat(parts, dim=-1)).float(), dim=-1)

        if self.use_ar_meta and self.ar_alpha > 0.0:
            z_ar = self._build_fourier_ar(geo_meta)
            w_vis = math.sqrt(max(0.0, 1.0 - self.ar_alpha))
            w_ar = math.sqrt(min(1.0, self.ar_alpha))
            z_vol = F.normalize(torch.cat([w_vis * z_vis, w_ar * z_ar], dim=-1), dim=-1)
        else:
            z_pad = torch.zeros(B, self.ar_dim, device=z_vis.device, dtype=z_vis.dtype)
            z_vol = F.normalize(torch.cat([z_vis, z_pad], dim=-1), dim=-1)
        if return_grid_tokens:
            return z_vol, vol_grid_tokens
        return z_vol


class DetailTokenHead(nn.Module):
    """Maps 24x24 patch tokens to 8x8=64 high-res detail tokens (dim=128) via masked avg+max pool."""

    def __init__(self, hidden_dim: int = 1024, out_dim: int = 128, detail_grid: int = 8):
        super().__init__()
        self.detail_grid = detail_grid
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, 512),
            nn.GELU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, patch_tokens: torch.Tensor, patch_mask: torch.Tensor):
        B, N, D = patch_tokens.shape
        g_in = int(round(math.sqrt(N)))
        dg = self.detail_grid
        x = patch_tokens.transpose(1, 2).reshape(B, D, g_in, g_in)
        m = patch_mask.unsqueeze(1).to(x.dtype)  # (B, 1, g_in, g_in)

        if g_in % dg == 0:
            k = g_in // dg
            num = F.avg_pool2d(x * m, kernel_size=k, stride=k)
            den = F.avg_pool2d(m, kernel_size=k, stride=k).clamp(min=1e-4)
            p_avg = num / den
            x_masked = x.masked_fill(m <= 0.5, -1e4)
            p_max = F.max_pool2d(x_masked, kernel_size=k, stride=k)
            valid = (F.avg_pool2d(m, kernel_size=k, stride=k) > 0.25).float()
            p_max = p_max * valid.to(p_max.dtype)
            p_avg = p_avg * valid.to(p_avg.dtype)
        else:
            p_avg = F.adaptive_avg_pool2d(x * m, (dg, dg)) / F.adaptive_avg_pool2d(m, (dg, dg)).clamp(min=1e-4)
            p_max = F.adaptive_max_pool2d(x.masked_fill(m <= 0.5, -1e4), (dg, dg))
            valid = (F.adaptive_avg_pool2d(m, (dg, dg)) > 0.25).float()
            p_max = p_max * valid.to(p_max.dtype)

        cat = torch.cat([p_avg, p_max], dim=1).flatten(2).transpose(1, 2)  # (B, 64, 2D)
        z_det = F.normalize(self.proj(cat).float(), dim=-1)
        det_mask = valid.flatten(1)  # (B, 64)
        return z_det, det_mask


class VolDecNetV4(nn.Module):
    """VolDec-V4 Pure-Vision Three-Branch Image Encoder (0 text / 0 JEPA params)."""

    def __init__(
        self,
        backbone_name: str = "/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384",
        lora_last_n: int = 6,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        series_dim: int = 768,
        vol_dim: int = 256,
        detail_dim: int = 128,
        detail_grid: int = 8,
        ar_alpha: float = 0.08,
        use_ar_meta: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.lora_last_n = lora_last_n
        self.series_dim = series_dim
        self.vol_dim = vol_dim
        self.detail_dim = detail_dim
        self.detail_grid = detail_grid
        self.ar_alpha = ar_alpha
        self.use_ar_meta = use_ar_meta

        self.backbone = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        cfg = self.backbone.config
        self.hidden_dim = cfg.hidden_size
        self.num_register_tokens = getattr(cfg, "num_register_tokens", 0)
        self.patch_size = getattr(cfg, "patch_size", 16)

        # Freeze 100% of base backbone weights
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Inject LoRA into attention.{q,k,v,o}_proj of the last N blocks
        if lora_last_n > 0:
            for blk in self.backbone.layer[-lora_last_n:]:
                attn = blk.attention
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if hasattr(attn, proj_name):
                        base_lin = getattr(attn, proj_name)
                        setattr(attn, proj_name, LoRALinear(base_lin, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout))

        # Branch 1: z_series (768-d for Milvus HNSW coarse recall)
        self.series_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, series_dim),
        )
        # Branch 2: z_vol (256-d = 224-d 2D AR-RoPE + StripPool + 32-d Fourier-AR)
        self.vol_head = ARRoPEStripPoolHead(
            hidden_dim=self.hidden_dim,
            out_dim=vol_dim,
            rope_dim=vol_dim - 32,
            ar_dim=32,
            meta_dim=4,
            ar_alpha=ar_alpha,
            use_ar_meta=use_ar_meta,
        )
        # Branch 3: z_detail (64 x 128-d for ColBERT MaxSim)
        self.detail_head = DetailTokenHead(
            hidden_dim=self.hidden_dim,
            out_dim=detail_dim,
            detail_grid=detail_grid,
        )

    def trainable_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state: dict):
        own = dict(self.named_parameters())
        missing = 0
        for k, v in state.items():
            if k in own:
                own[k].data.copy_(v.to(own[k].device))
            else:
                missing += 1
        if missing:
            raise RuntimeError(f"Unmatched keys when loading trainable state: {missing}")

    def extract_tokens(self, pixel_values: torch.Tensor, bool_masked_pos: torch.Tensor | None = None):
        """Split-forward: frozen prefix under no_grad(), LoRA suffix with gradients."""
        bb = self.backbone
        n_lora = self.lora_last_n
        split_idx = len(bb.layer) - n_lora if n_lora > 0 else len(bb.layer)

        with torch.no_grad():
            pv = pixel_values.to(bb.embeddings.patch_embeddings.weight.dtype)
            hidden = bb.embeddings(pv, bool_masked_pos=bool_masked_pos)
            pos_emb = bb.rope_embeddings(pv)
            for layer_module in bb.layer[:split_idx]:
                hidden = layer_module(hidden, attention_mask=None, position_embeddings=pos_emb)

        if n_lora > 0:
            hidden = hidden.detach()
            use_ckpt = self.training and torch.is_grad_enabled()
            for layer_module in bb.layer[split_idx:]:
                if use_ckpt:
                    def _run_blk(h_in, pe, mod=layer_module):
                        return mod(h_in, attention_mask=None, position_embeddings=pe)
                    hidden = torch.utils.checkpoint.checkpoint(_run_blk, hidden, pos_emb, use_reentrant=False)
                else:
                    hidden = layer_module(hidden, attention_mask=None, position_embeddings=pos_emb)
        seq = bb.norm(hidden)
        cls_tok = seq[:, 0, :]
        patch_toks = seq[:, 1 + self.num_register_tokens :, :]
        return cls_tok, patch_toks

    def encode_series(self, x_resize: torch.Tensor) -> torch.Tensor:
        cls_tok, _ = self.extract_tokens(x_resize)
        return F.normalize(self.series_head(cls_tok).float(), dim=-1)

    def encode_vol_and_detail(
        self,
        x_letterbox: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        return_raw_patches: bool = False,
    ):
        _, patch_toks = self.extract_tokens(x_letterbox)
        g_in = int(round(math.sqrt(patch_toks.shape[1])))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        z_vol = self.vol_head(patch_toks, pm, geo_meta)
        z_det, det_mask = self.detail_head(patch_toks, pm)
        if return_raw_patches:
            return z_vol, z_det, det_mask, patch_toks
        return z_vol, z_det, det_mask

    def forward(
        self,
        x_resize: torch.Tensor,
        x_vol: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        x_detail: torch.Tensor | None = None,
        return_raw_patches: bool = False,
    ):
        z_series = self.encode_series(x_resize)
        if x_detail is None:
            out_vd = self.encode_vol_and_detail(x_vol, patch_mask, geo_meta, return_raw_patches=return_raw_patches)
            if return_raw_patches:
                z_vol, z_det, det_mask, raw_pt = out_vd
                return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask, "raw_patches": raw_pt}
            z_vol, z_det, det_mask = out_vd
            return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask}

        # Optional separate x_vol vs crisp x_detail forward
        _, pt_vol = self.extract_tokens(x_vol)
        g_in = int(round(math.sqrt(pt_vol.shape[1])))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        z_vol = self.vol_head(pt_vol, pm, geo_meta)
        _, pt_det = self.extract_tokens(x_detail)
        z_det, det_mask = self.detail_head(pt_det, pm)
        res = {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask}
        if return_raw_patches:
            res["raw_patches"] = pt_det
        return res
