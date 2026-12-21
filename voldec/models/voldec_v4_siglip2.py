"""VolDec-V4 (Homologous SigLIP 2-384 Backbone): Pure-Vision Three-Branch Encoder.

Replaces Cat2Real-DINOv3-384 with google/siglip2-base-patch16-384 (SigLIP 2 Image Encoder)
so that the visual backbone and the training-only SigLIP 2 Text Encoder share the EXACT
same natively aligned 768-d embedding space and 384x384 (24x24=576 patch) resolution!

CRITICAL DEPLOYMENT GUARANTEE:
  ZERO text encoder / ZERO JEPA predictor params in trainable_state_dict() -> 0 latency
  overhead at inference time.
"""

import contextlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SiglipVisionModel

from voldec.models.voldec_v2 import LoRALinear, MultiBranchLoRALinear
from voldec.models.voldec_v4 import ARRoPEStripPoolHead, DetailTokenHead


class VolDecNetV4SigLIP2(nn.Module):
    """Homologous SigLIP 2-384 Pure-Vision Three-Branch Image Encoder (~3.77M trainable)."""

    def __init__(
        self,
        backbone_name: str = "/datadrive/haoyu/VolDec/models/siglip2-base-patch16-384",
        lora_last_n: int = 6,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        series_dim: int | None = None,
        vol_dim: int = 256,
        detail_dim: int = 128,
        detail_grid: int = 8,
        ar_alpha: float = 0.10,
        use_ar_meta: bool = True,
        unlock_shallow_ln_bias: bool = False,
        shallow_layers: int = 12,
        use_contour_stem: bool = False,
        branch_lora: bool = False,
        branch_lora_rank: int = 8,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.lora_last_n = lora_last_n
        self.vol_dim = vol_dim
        self.detail_dim = detail_dim
        self.detail_grid = detail_grid
        self.ar_alpha = ar_alpha
        self.use_ar_meta = use_ar_meta
        self.unlock_shallow_ln_bias = bool(unlock_shallow_ln_bias)
        self.shallow_layers = int(shallow_layers)
        self.use_contour_stem = bool(use_contour_stem)
        self.branch_lora = bool(branch_lora)
        self.branch_lora_rank = int(branch_lora_rank)

        self.backbone = SiglipVisionModel.from_pretrained(backbone_name, local_files_only=True)
        cfg = self.backbone.config
        self.hidden_dim = cfg.hidden_size  # 768 (Base) or 1024 (Large)
        self.patch_size = cfg.patch_size   # 16
        self.series_dim = self.hidden_dim if series_dim is None else series_dim
        series_dim = self.series_dim
        assert self.series_dim == self.hidden_dim, f"Expected series_dim={self.hidden_dim}, got {self.series_dim}"

        # Freeze 100% of base SigLIP 2 vision weights
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Optional Unlocked-V2: unfreeze shallow patch_embedding.bias + shallow LayerNorm & Linear bias
        if self.unlock_shallow_ln_bias:
            vm_init = self.backbone.vision_model
            if vm_init.embeddings.patch_embedding.bias is not None:
                vm_init.embeddings.patch_embedding.bias.requires_grad = True
            for blk in vm_init.encoder.layers[: self.shallow_layers]:
                for mod in blk.modules():
                    if isinstance(mod, nn.LayerNorm):
                        if mod.weight is not None:
                            mod.weight.requires_grad = True
                        if mod.bias is not None:
                            mod.bias.requires_grad = True
                    elif isinstance(mod, nn.Linear) and mod.bias is not None:
                        mod.bias.requires_grad = True

        # Inject LoRA (shared or branch-specific) into self_attn.{q,k,v,out}_proj of last N layers
        if lora_last_n > 0:
            layers = self.backbone.vision_model.encoder.layers
            for blk in layers[-lora_last_n:]:
                attn = blk.self_attn
                for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    if hasattr(attn, proj_name):
                        base_lin = getattr(attn, proj_name)
                        if self.branch_lora:
                            setattr(attn, proj_name, MultiBranchLoRALinear(
                                base_lin, branches=("series", "vol", "detail"),
                                rank=self.branch_lora_rank, alpha=2.0 * self.branch_lora_rank, dropout=lora_dropout,
                            ))
                        else:
                            setattr(attn, proj_name, LoRALinear(base_lin, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout))

        # Branch 1: zero-init residual adapter on native SigLIP 2 pooler_output (preserves VLM alignment at ep 0!)
        self.series_adapter = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, series_dim),
        )
        nn.init.zeros_(self.series_adapter[-1].weight)
        nn.init.zeros_(self.series_adapter[-1].bias)

        # Branch 2: z_vol (256-d = 224-d residual 2D AR-RoPE + StripPool + 32-d Fourier-AR)
        self.vol_head = ARRoPEStripPoolHead(
            hidden_dim=self.hidden_dim,
            out_dim=vol_dim,
            rope_dim=vol_dim - 32,
            ar_dim=32,
            meta_dim=4,
            ar_alpha=ar_alpha,
            use_ar_meta=use_ar_meta,
            use_contour_stem=self.use_contour_stem,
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

    def extract_tokens(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: torch.Tensor | None = None,
        mask_token: torch.Tensor | None = None,
    ):
        """Split-forward: frozen prefix under no_grad(), LoRA suffix with grad checkpointing.
        Returns (pooler_output (B, 768), patch_tokens (B, 576, 768)).
        """
        vm = self.backbone.vision_model
        emb = vm.embeddings
        layers = vm.encoder.layers
        n_lora = self.lora_last_n
        split_idx = len(layers) - n_lora if n_lora > 0 else len(layers)

        use_ckpt = self.training and torch.is_grad_enabled()
        if self.unlock_shallow_ln_bias and torch.is_grad_enabled():
            # Full-depth autograd with gradient checkpointing so shallow LN/Bias receive gradients safely.
            target_dtype = emb.patch_embedding.weight.dtype
            pv = pixel_values.to(dtype=target_dtype)
            patch_embeds = emb.patch_embedding(pv).flatten(2).transpose(1, 2)
            if bool_masked_pos is not None:
                if mask_token is None:
                    mt = torch.zeros(1, 1, patch_embeds.shape[-1], device=patch_embeds.device, dtype=patch_embeds.dtype)
                else:
                    mt = mask_token.to(device=patch_embeds.device, dtype=patch_embeds.dtype)
                patch_embeds = torch.where(bool_masked_pos.unsqueeze(-1), mt, patch_embeds)
            hidden = patch_embeds + emb.position_embedding(emb.position_ids)
            for layer_module in layers:
                if use_ckpt:
                    def _run_blk(h_in, mod=layer_module):
                        return mod(h_in, attention_mask=None)
                    hidden = torch.utils.checkpoint.checkpoint(_run_blk, hidden, use_reentrant=False)
                else:
                    hidden = layer_module(hidden, attention_mask=None)
        else:
            with torch.no_grad():
                target_dtype = emb.patch_embedding.weight.dtype
                pv = pixel_values.to(dtype=target_dtype)
                patch_embeds = emb.patch_embedding(pv).flatten(2).transpose(1, 2)  # (B, 576, 768)
                if bool_masked_pos is not None:
                    if mask_token is None:
                        mt = torch.zeros(1, 1, patch_embeds.shape[-1], device=patch_embeds.device, dtype=patch_embeds.dtype)
                    else:
                        mt = mask_token.to(device=patch_embeds.device, dtype=patch_embeds.dtype)
                    patch_embeds = torch.where(bool_masked_pos.unsqueeze(-1), mt, patch_embeds)
                hidden = patch_embeds + emb.position_embedding(emb.position_ids)
                for layer_module in layers[:split_idx]:
                    hidden = layer_module(hidden, attention_mask=None)

            if n_lora > 0:
                hidden = hidden.detach()
                for layer_module in layers[split_idx:]:
                    if use_ckpt:
                        def _run_blk(h_in, mod=layer_module):
                            return mod(h_in, attention_mask=None)
                        hidden = torch.utils.checkpoint.checkpoint(_run_blk, hidden, use_reentrant=False)
                    else:
                        hidden = layer_module(hidden, attention_mask=None)

        patch_toks = vm.post_layernorm(hidden)
        pooler = vm.head(patch_toks) if vm.use_head else patch_toks.mean(dim=1)
        return pooler, patch_toks

    def encode_series(self, x_resize: torch.Tensor) -> torch.Tensor:
        pooler, _ = self.extract_tokens(x_resize)
        p_f = pooler.float()
        return F.normalize(p_f + self.series_adapter(p_f), dim=-1)

    @contextlib.contextmanager
    def use_branch(self, branch: str):
        """Select active adapter subspace for all MultiBranchLoRALinear layers."""
        mods = [m for m in self.backbone.modules() if isinstance(m, MultiBranchLoRALinear)]
        prev = [m.active_branch for m in mods]
        try:
            for m in mods:
                m.active_branch = branch
            yield
        finally:
            for m, p in zip(mods, prev):
                m.active_branch = p

    @contextlib.contextmanager
    def disable_lora(self):
        """Temporarily bypass all LoRA / MultiBranchLoRA adapters for zero-VRAM native anchor replay."""
        lora_mods = [m for m in self.backbone.modules() if isinstance(m, (LoRALinear, MultiBranchLoRALinear))]
        prev = [m.bypass for m in lora_mods]
        try:
            for m in lora_mods:
                m.bypass = True
            yield
        finally:
            for m, p in zip(lora_mods, prev):
                m.bypass = p

    def _extract_prefix(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: torch.Tensor | None = None,
        mask_token: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vm = self.backbone.vision_model
        emb = vm.embeddings
        layers = vm.encoder.layers
        split_idx = len(layers) - self.lora_last_n if self.lora_last_n > 0 else len(layers)
        with torch.no_grad():
            target_dtype = emb.patch_embedding.weight.dtype
            pv = pixel_values.to(dtype=target_dtype)
            patch_embeds = emb.patch_embedding(pv).flatten(2).transpose(1, 2)
            if bool_masked_pos is not None:
                if mask_token is None:
                    mt = torch.zeros(1, 1, patch_embeds.shape[-1], device=patch_embeds.device, dtype=patch_embeds.dtype)
                else:
                    mt = mask_token.to(device=patch_embeds.device, dtype=patch_embeds.dtype)
                patch_embeds = torch.where(bool_masked_pos.unsqueeze(-1), mt, patch_embeds)
            hidden = patch_embeds + emb.position_embedding(emb.position_ids)
            for layer_module in layers[:split_idx]:
                hidden = layer_module(hidden, attention_mask=None)
        return hidden

    def _run_suffix(self, hidden: torch.Tensor, branch: str = "series"):
        vm = self.backbone.vision_model
        layers = vm.encoder.layers
        n_lora = self.lora_last_n
        split_idx = len(layers) - n_lora if n_lora > 0 else len(layers)
        use_ckpt = self.training and torch.is_grad_enabled()
        h = hidden
        if n_lora > 0:
            h = h.detach()
            with self.use_branch(branch):
                for layer_module in layers[split_idx:]:
                    if use_ckpt:
                        def _run_blk(h_in, mod=layer_module):
                            return mod(h_in, attention_mask=None)
                        h = torch.utils.checkpoint.checkpoint(_run_blk, h, use_reentrant=False)
                    else:
                        h = layer_module(h, attention_mask=None)
        patch_toks = vm.post_layernorm(h)
        pooler = vm.head(patch_toks) if vm.use_head else patch_toks.mean(dim=1)
        return pooler, patch_toks

    def extract_tokens(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: torch.Tensor | None = None,
        mask_token: torch.Tensor | None = None,
        branch: str = "series",
    ):
        """Split-forward: frozen prefix under no_grad(), LoRA suffix with grad checkpointing.
        When branch_lora=True, suffix routes strictly through the requested branch adapter.
        """
        vm = self.backbone.vision_model
        emb = vm.embeddings
        layers = vm.encoder.layers
        use_ckpt = self.training and torch.is_grad_enabled()
        if self.unlock_shallow_ln_bias and torch.is_grad_enabled():
            target_dtype = emb.patch_embedding.weight.dtype
            pv = pixel_values.to(dtype=target_dtype)
            patch_embeds = emb.patch_embedding(pv).flatten(2).transpose(1, 2)
            if bool_masked_pos is not None:
                mt = torch.zeros(1, 1, patch_embeds.shape[-1], device=patch_embeds.device, dtype=patch_embeds.dtype) if mask_token is None else mask_token.to(device=patch_embeds.device, dtype=patch_embeds.dtype)
                patch_embeds = torch.where(bool_masked_pos.unsqueeze(-1), mt, patch_embeds)
            hidden = patch_embeds + emb.position_embedding(emb.position_ids)
            with self.use_branch(branch):
                for layer_module in layers:
                    if use_ckpt:
                        def _run_blk(h_in, mod=layer_module):
                            return mod(h_in, attention_mask=None)
                        hidden = torch.utils.checkpoint.checkpoint(_run_blk, hidden, use_reentrant=False)
                    else:
                        hidden = layer_module(hidden, attention_mask=None)
            patch_toks = vm.post_layernorm(hidden)
            pooler = vm.head(patch_toks) if vm.use_head else patch_toks.mean(dim=1)
            return pooler, patch_toks

        hidden = self._extract_prefix(pixel_values, bool_masked_pos=bool_masked_pos, mask_token=mask_token)
        return self._run_suffix(hidden, branch=branch)

    def encode_series(self, x_resize: torch.Tensor) -> torch.Tensor:
        pooler, _ = self.extract_tokens(x_resize, branch="series")
        p_f = pooler.float()
        return F.normalize(p_f + self.series_adapter(p_f), dim=-1)

    def encode_vol_only(
        self,
        x_vol: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        vol_geo_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, pt_vol = self.extract_tokens(x_vol, branch="vol")
        g_in = int(round(math.sqrt(pt_vol.shape[1])))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        vgm = self._build_gpu_geo_map(x_vol, patch_mask) if (self.use_contour_stem and vol_geo_map is None) else vol_geo_map
        return self.vol_head(pt_vol, pm, geo_meta, vol_geo_map=vgm)

    @staticmethod
    def _build_gpu_geo_map(x_vol: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        """GPU fallback 2-ch (silhouette envelope + Sobel edge) when caller omits vol_geo_map."""
        B, _, H, W = x_vol.shape
        sil = F.interpolate(patch_mask.unsqueeze(1).float(), size=(H, W), mode="nearest")
        gray = x_vol.float().mean(dim=1, keepdim=True)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x_vol.device).view(1, 1, 3, 3)
        ky = kx.transpose(-1, -2)
        gx = F.conv2d(gray, kx, padding=1)
        gy = F.conv2d(gray, ky, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8) * sil
        denom = mag.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        edge = (mag / denom).clamp(0.0, 1.0)
        return torch.cat([sil, edge], dim=1)

    def encode_vol_and_detail(
        self,
        x_letterbox: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        return_raw_patches: bool = False,
        return_vol_grid: bool = False,
        vol_geo_map: torch.Tensor | None = None,
    ):
        if self.branch_lora:
            # Share frozen prefix layers 0..split_idx-1 ONCE, then fork suffix into 'vol' and 'detail'!
            h_pref = self._extract_prefix(x_letterbox)
            _, pt_vol = self._run_suffix(h_pref, branch="vol")
            _, pt_det = self._run_suffix(h_pref, branch="detail")
        else:
            _, pt_vol = self.extract_tokens(x_letterbox, branch="vol")
            pt_det = pt_vol
        g_in = int(round(math.sqrt(pt_vol.shape[1])))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        vgm = vol_geo_map
        if self.use_contour_stem and vgm is None:
            vgm = self._build_gpu_geo_map(x_letterbox, patch_mask)
        if return_vol_grid:
            z_vol, vol_grid = self.vol_head(pt_vol, pm, geo_meta, return_grid_tokens=True, vol_geo_map=vgm)
        else:
            z_vol = self.vol_head(pt_vol, pm, geo_meta, vol_geo_map=vgm)
            vol_grid = None
        z_det, det_mask = self.detail_head(pt_det, pm)
        if return_raw_patches and return_vol_grid:
            return z_vol, z_det, det_mask, pt_det, vol_grid
        if return_raw_patches:
            return z_vol, z_det, det_mask, pt_det
        if return_vol_grid:
            return z_vol, z_det, det_mask, vol_grid
        return z_vol, z_det, det_mask

    def forward(
        self,
        x_resize: torch.Tensor,
        x_vol: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
        x_detail: torch.Tensor | None = None,
        return_raw_patches: bool = False,
        return_vol_grid: bool = False,
        vol_geo_map: torch.Tensor | None = None,
    ):
        z_series = self.encode_series(x_resize)
        if x_detail is None:
            out_vd = self.encode_vol_and_detail(
                x_vol, patch_mask, geo_meta,
                return_raw_patches=return_raw_patches,
                return_vol_grid=return_vol_grid,
                vol_geo_map=vol_geo_map,
            )
            if return_raw_patches and return_vol_grid:
                z_vol, z_det, det_mask, raw_pt, vol_grid = out_vd
                return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask, "raw_patches": raw_pt, "vol_grid_tokens": vol_grid}
            if return_raw_patches:
                z_vol, z_det, det_mask, raw_pt = out_vd
                return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask, "raw_patches": raw_pt}
            if return_vol_grid:
                z_vol, z_det, det_mask, vol_grid = out_vd
                return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask, "vol_grid_tokens": vol_grid}
            z_vol, z_det, det_mask = out_vd
            return {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask}

        _, pt_vol = self.extract_tokens(x_vol, branch="vol")
        g_in = int(round(math.sqrt(pt_vol.shape[1])))
        pm = (
            F.interpolate(patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest").squeeze(1)
            if (patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in)
            else patch_mask.float()
        )
        vgm = vol_geo_map
        if self.use_contour_stem and vgm is None:
            vgm = self._build_gpu_geo_map(x_vol, patch_mask)
        if return_vol_grid:
            z_vol, vol_grid = self.vol_head(pt_vol, pm, geo_meta, return_grid_tokens=True, vol_geo_map=vgm)
        else:
            z_vol = self.vol_head(pt_vol, pm, geo_meta, vol_geo_map=vgm)
            vol_grid = None
        _, pt_det = self.extract_tokens(x_detail, branch="detail")
        z_det, det_mask = self.detail_head(pt_det, pm)
        res = {"z_series": z_series, "z_vol": z_vol, "z_detail": z_det, "det_mask": det_mask}
        if return_raw_patches:
            res["raw_patches"] = pt_det
        if return_vol_grid:
            res["vol_grid_tokens"] = vol_grid
        return res
