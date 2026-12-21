"""VolDec-v2: LoRA-Adapted Backbone + Stronger Pure-Geometry z_vol + Decoupled Color Detail.

Key upgrades over v1 (from 100-SKU MVP findings):
1. Backbone LoRA (rank=16, alpha=32, dropout=0.05) on attention.{q,k,v,o}_proj of the
   last N transformer blocks; ALL base Cat2Real-DINOv3-384 weights remain 100% frozen.
   - Prevents unseen-cluster catastrophic forgetting.
   - Reduces checkpoint size from ~1.2 GB to ~15 MB (trainable-only state dict!).
2. Stronger Pure-Geometry z_vol:
   - Accepts grayscale/color-jittered Letterbox input (x_vol) during training so z_vol
     cannot shortcut via label color.
   - Enhanced ARStripPoolHeadV2: masked global avg + horiz/vert mean & max strip profiles
     + FiLM conditioning + stronger explicit geometric residual (0.65 * geo_proj).
3. Dedicated crisp-color Letterbox input (x_detail) for z_detail ColBERT MaxSim so
   micro-text digits and subtle flavor colors remain completely sharp.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.bypass = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bypass:
            return self.base(x)
        return self.base(x) + self.lora_b(self.lora_a(self.drop(x))) * self.scale


class MultiBranchLoRALinear(nn.Module):
    """Branch-Specific Low-Rank Adapters over a single frozen base Linear layer.

    Routes gradients strictly to the active branch subspace ('series', 'vol', or 'detail')
    so macro appearance (Flavor) cannot overwrite geometric or local micro-text subspaces.
    """

    def __init__(
        self,
        base: nn.Linear,
        branches: tuple[str, ...] = ("series", "vol", "detail"),
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.branches = tuple(branches)
        self.active_branch = self.branches[0]
        self.bypass = False
        self.scale = alpha / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.ModuleDict()
        self.lora_b = nn.ModuleDict()
        for br in self.branches:
            la = nn.Linear(base.in_features, rank, bias=False)
            lb = nn.Linear(rank, base.out_features, bias=False)
            nn.init.kaiming_uniform_(la.weight, a=math.sqrt(5))
            nn.init.zeros_(lb.weight)
            self.lora_a[br] = la
            self.lora_b[br] = lb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bypass:
            return self.base(x)
        br = self.active_branch
        return self.base(x) + self.lora_b[br](self.lora_a[br](self.drop(x))) * self.scale


class ARStripPoolHeadV2(nn.Module):
    """Enhanced AR-aware FiLM + Horiz/Vert Mean & Max Strip Pooling + Strong Geo Residual."""

    def __init__(self, hidden_dim: int, out_dim: int = 256, meta_dim: int = 4, use_ar_meta: bool = True, geo_res_scale: float = 0.65):
        super().__init__()
        self.use_ar_meta = use_ar_meta
        self.geo_res_scale = geo_res_scale
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, hidden_dim * 2),
        )
        # global_avg + h_mean + h_max + v_mean + v_max = 5 * D (+ geo_meta)
        in_dim = hidden_dim * 5 + (meta_dim if use_ar_meta else 0)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, out_dim),
        )
        self.geo_proj = nn.Sequential(
            nn.Linear(meta_dim, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, patch_tokens: torch.Tensor, patch_mask: torch.Tensor, geo_meta: torch.Tensor):
        B, N, D = patch_tokens.shape
        H, W = patch_mask.shape[1], patch_mask.shape[2]
        assert H * W == N, f"Token mismatch: {N} vs {H}x{W}"

        if self.use_ar_meta:
            gamma, beta = self.meta_mlp(geo_meta).chunk(2, dim=-1)
            tokens = patch_tokens * (1.0 + 0.15 * torch.tanh(gamma.unsqueeze(1))) + 0.15 * beta.unsqueeze(1)
        else:
            tokens = patch_tokens

        x = tokens.view(B, H, W, D)
        m = patch_mask.unsqueeze(-1)  # (B, H, W, 1)

        g_avg = (x * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)

        w_cnt = m.sum(dim=2).clamp(min=1.0)
        h_valid = (m.sum(dim=2) > 0).float()
        h_strips = (x * m).sum(dim=2) / w_cnt  # (B, H, D)
        h_mean = (h_strips * h_valid).sum(dim=1) / h_valid.sum(dim=1).clamp(min=1.0)
        h_max = h_strips.masked_fill(h_valid <= 0, -1e4).max(dim=1).values

        h_cnt = m.sum(dim=1).clamp(min=1.0)
        w_valid = (m.sum(dim=1) > 0).float()
        v_strips = (x * m).sum(dim=1) / h_cnt  # (B, W, D)
        v_mean = (v_strips * w_valid).sum(dim=1) / w_valid.sum(dim=1).clamp(min=1.0)
        v_max = v_strips.masked_fill(w_valid <= 0, -1e4).max(dim=1).values

        parts = [g_avg, h_mean, h_max, v_mean, v_max]
        if self.use_ar_meta:
            parts.append(geo_meta)
        out = self.proj(torch.cat(parts, dim=-1))
        if self.use_ar_meta and self.geo_res_scale > 0:
            out = out + self.geo_res_scale * self.geo_proj(geo_meta)
        return F.normalize(out, dim=-1)


class VolDecNetV2(nn.Module):
    def __init__(
        self,
        backbone_name: str = "/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384",
        lora_last_n: int = 6,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        series_dim: int = 256,
        vol_dim: int = 256,
        detail_dim: int = 128,
        use_ar_meta: bool = True,
        geo_res_scale: float = 0.65,
        single_vector_only: bool = False,
        detail_grid: int = 12,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.single_vector_only = single_vector_only
        self.detail_grid = detail_grid

        self.backbone = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        cfg = self.backbone.config
        self.hidden_dim = cfg.hidden_size
        self.num_register_tokens = getattr(cfg, "num_register_tokens", 0)
        self.patch_size = getattr(cfg, "patch_size", 16)

        # Freeze 100% of base backbone weights
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Inject LoRA adapters into attention.{q,k,v,o}_proj of the last N layers
        if lora_last_n > 0:
            layers = self.backbone.layer
            for blk in layers[-lora_last_n:]:
                attn = blk.attention
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if hasattr(attn, proj_name):
                        base_lin = getattr(attn, proj_name)
                        setattr(attn, proj_name, LoRALinear(base_lin, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout))

        # Branch 1: z_series
        self.series_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, series_dim),
        )
        # Branch 2: z_vol (geometry-first)
        self.vol_head = ARStripPoolHeadV2(self.hidden_dim, out_dim=vol_dim, meta_dim=4, use_ar_meta=use_ar_meta, geo_res_scale=geo_res_scale)
        # Branch 3: z_detail (crisp color patch tokens for ColBERT MaxSim)
        self.detail_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, detail_dim),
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

    def extract_tokens(self, pixel_values: torch.Tensor):
        out = self.backbone(pixel_values=pixel_values)
        seq = out.last_hidden_state
        cls_tok = seq[:, 0, :]
        patch_toks = seq[:, 1 + self.num_register_tokens :, :]
        return cls_tok, patch_toks

    def encode_series(self, x_resize: torch.Tensor) -> torch.Tensor:
        cls_tok, _ = self.extract_tokens(x_resize)
        return F.normalize(self.series_head(cls_tok), dim=-1)

    def encode_vol(self, x_vol: torch.Tensor, patch_mask: torch.Tensor, geo_meta: torch.Tensor) -> torch.Tensor:
        _, patch_toks = self.extract_tokens(x_vol)
        g_in = int(round(math.sqrt(patch_toks.shape[1])))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        return self.vol_head(patch_toks, pm, geo_meta)

    def encode_detail(self, x_detail: torch.Tensor, patch_mask: torch.Tensor):
        _, patch_toks = self.extract_tokens(x_detail)
        B, N, D = patch_toks.shape
        g_in = int(round(math.sqrt(N)))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        pt_2d = patch_toks.transpose(1, 2).reshape(B, D, g_in, g_in)
        dg = self.detail_grid
        if g_in != dg:
            pt_pool = F.adaptive_avg_pool2d(pt_2d, (dg, dg))
            pm_pool = (F.adaptive_avg_pool2d(pm.unsqueeze(1), (dg, dg)).squeeze(1) > 0.25).float()
        else:
            pt_pool = pt_2d
            pm_pool = pm
        z_det = F.normalize(self.detail_proj(pt_pool.flatten(2).transpose(1, 2)), dim=-1)
        return z_det, pm_pool.flatten(1)

    def forward(
        self,
        x_resize: torch.Tensor,
        x_vol: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        x_detail: torch.Tensor | None = None,
    ):
        z_series = self.encode_series(x_resize)
        if self.single_vector_only:
            return {"z_series": z_series}
        if x_detail is None:
            # Inference path (and B3' forced-resize): single shared forward for vol+detail
            _, patch_toks = self.extract_tokens(x_vol)
            B, N, D = patch_toks.shape
            g_in = int(round(math.sqrt(N)))
            pm = (
                F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
                if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
                else patch_mask.float()
            )
            z_vol = self.vol_head(patch_toks, pm, geo_meta)
            pt_2d = patch_toks.transpose(1, 2).reshape(B, D, g_in, g_in)
            dg = self.detail_grid
            if g_in != dg:
                pt_pool = F.adaptive_avg_pool2d(pt_2d, (dg, dg))
                pm_pool = (F.adaptive_avg_pool2d(pm.unsqueeze(1), (dg, dg)).squeeze(1) > 0.25).float()
            else:
                pt_pool, pm_pool = pt_2d, pm
            z_det = F.normalize(self.detail_proj(pt_pool.flatten(2).transpose(1, 2)), dim=-1)
            return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": pm_pool.flatten(1)}
        # Training path with color-dropout x_vol separate from crisp-color x_detail
        z_vol = self.encode_vol(x_vol, patch_mask, geo_meta)
        z_det, det_mask = self.encode_detail(x_detail, patch_mask)
        return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask}
