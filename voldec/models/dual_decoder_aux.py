"""Training-ONLY Dual-Decoder Auxiliary Supervision for VolDec-V4 (0 Synthetic RGB!).

CRITICAL DEPLOYMENT GUARANTEE:
  - FrozenMultiStepShelfTeacher runs strictly under eval() + no_grad().
  - NEVER calls ae.decode() and NEVER generates, saves, or reads any synthetic RGB image!
  - BOTH Decoder 1 (LatentShelfDomainDecoder) and Decoder 2 (LocCaDetailDecoder) are
    100% unloaded at inference time -> ZERO extra latency, ZERO leaked checkpoint keys.

ANTI-CONFLICT / ANTI-POISONING ROUTING:
  - Decoder 1 (Latent Shelf Domain-Shift + Geometry):
      * Reads ONLY z_vol's 24x24 vol_grid_tokens (isolated from detail_head!).
      * Sample routing weights: type_ar=1.5, easy=1.0, flavor=0.5, type_microtext=0.0 (HARD ZERO!).
      * Uses multi-step latent DDIM (4-step [525,375,230,90] for white-bg catalog,
        2-step [230,90] for real photos) with shelf lighting prompts -> converges both
        domains at t=90 inside BK-SDM up_blocks[1] (640) + up_blocks[2] (320).
  - Decoder 2 (LocCa-style MicroText & Flavor Localization):
      * Reads ONLY crisp raw_patches (576x1024) + z_detail (64x128) (isolated from vol_head!).
      * Predicts digit-split spec micro-text + twin-differentiating flavor keywords via
        autoregressive cross-attention CE + local attribute query SigLIP 2 alignment.
      * Sample routing weights: type_microtext=1.5, flavor=1.3, type_ar=1.0, easy=0.8.
"""

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from voldec.models.jepa_aux import _build_2d_sincos_pos
from voldec.models.siglip2_aux import SigLIP2TextAuxiliary, _SPEC_RE

DIFFUSION_SCRIPTS_DIR = "/datadrive/haoyu/VolDec/third_party/train-product-diffusion/scripts"

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_UNIT_MAP = {
    "fl oz": "floz",
    "floz": "floz",
    "oz": "oz",
    "ml": "ml",
    "l": "l",
    "ct": "ct",
    "count": "ct",
    "pk": "pk",
    "pack": "pk",
    "g": "g",
    "kg": "kg",
    "lb": "lb",
}
_SPECIAL_TOKS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SPEC>", "<ATTR>"]
_BASE_SPEC_TOKS = [str(d) for d in range(10)] + [".", "floz", "oz", "ml", "l", "ct", "pk", "g", "kg", "lb", "loads"]
_STOPWORDS = {
    "the", "and", "for", "with", "from", "all", "new", "in", "of", "to", "a", "an", "by", "on", "or",
    "plastic", "bottle", "paper", "box", "bag", "jar", "can", "tube", "pack", "traditional", "care",
    "protection", "assembly", "hose", "general", "purpose", "dispenser", "spray", "pump", "size",
}


class FrozenMultiStepShelfTeacher(nn.Module):
    """Frozen BK-SDM multi-step latent DDIM teacher aligned at shelf-domain step t=90.

    - White-bg catalog (is_catalog=True):  4-step DDIM [525, 375, 230, 90] w/ geometry anchor
    - Real shelf crop  (is_catalog=False): 2-step DDIM [230, 90] w/ geometry anchor
    Extracts up_blocks[1] (640) + up_blocks[2] (320) -> (B, 576, 960). ZERO ae.decode()!
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "/datadrive/haoyu/VolDec/results/1k/diffusion_full1k_384/fit/refiner_384.pt",
        weights_dir: str | Path = "/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights",
        grid: int = 24,
        input_size: int = 384,
        micro_batch: int = 12,
        catalog_times: tuple[int, ...] = (525, 375, 230, 90),
        real_times: tuple[int, ...] = (230, 90),
    ):
        super().__init__()
        if DIFFUSION_SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, DIFFUSION_SCRIPTS_DIR)
        from product_model import ConditionalDiffusion  # noqa: E402

        state = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        net = ConditionalDiffusion(state["config"], root=Path(weights_dir), context=state["adapter"]["context"])
        net.load_adapter(state["adapter"])
        net.eval()
        for p in net.parameters():
            p.requires_grad = False
        self.net = net
        self.grid = int(grid)
        self.input_size = int(input_size)
        self.micro_batch = int(micro_batch)
        self.catalog_times = tuple(int(t) for t in catalog_times)
        self.real_times = tuple(int(t) for t in real_times)
        self.teacher_dim = 640 + 320  # 960
        self.num_contexts = int(len(self.net.context))

        self._feats: dict[str, torch.Tensor] = {}
        self._hooks = [
            self.net.unet.up_blocks[1].register_forward_hook(self._make_hook("up1")),
            self.net.unet.up_blocks[2].register_forward_hook(self._make_hook("up2")),
        ]

    def _make_hook(self, key: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            self._feats[key] = t.detach()
        return _hook

    def train(self, mode: bool = True):
        super().train(False)
        self.net.eval()
        return self

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _run_ddim_chunk(
        self,
        lat: torch.Tensor,
        guide: torch.Tensor,
        ctx_ids: torch.Tensor,
        times: tuple[int, ...],
    ) -> torch.Tensor:
        device = lat.device
        B = lat.shape[0]
        a0 = self.net.alpha[times[0]].to(device=device, dtype=torch.float32)
        z = a0.sqrt() * lat + (1.0 - a0).sqrt() * torch.randn_like(lat)
        anchor = 0.035 + 0.27 * guide
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

        for step_idx, (t_val, next_t) in enumerate(zip(times, times[1:] + (0,))):
            a = self.net.alpha[t_val].to(device=device, dtype=torch.float32)
            b = self.net.alpha[next_t].to(device=device, dtype=torch.float32)
            ts = torch.full((B,), t_val, device=device, dtype=torch.long)
            self._feats.clear()
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eps = self.net.epsilon(z, ts, lat, guide, ctx_ids)
            else:
                with torch.amp.autocast("cuda", enabled=False):
                    eps = self.net.epsilon(z, ts, lat, guide, ctx_ids)
            eps = eps.float()
            if step_idx == len(times) - 1:
                # Capture features from the final shelf-aligned step (t=90) — NO ae.decode()!
                f1 = self._feats.pop("up1").float()
                f2 = self._feats.pop("up2").float()
                if f1.shape[-2] != self.grid or f1.shape[-1] != self.grid:
                    f1 = F.adaptive_avg_pool2d(f1, (self.grid, self.grid))
                if f2.shape[-2] != self.grid or f2.shape[-1] != self.grid:
                    f2 = F.adaptive_avg_pool2d(f2, (self.grid, self.grid))
                feat = torch.cat([F.normalize(f1, dim=1), F.normalize(f2, dim=1)], dim=1)
                return feat.flatten(2).transpose(1, 2).contiguous()
            x0 = (z - (1.0 - a).sqrt() * eps) / a.sqrt()
            x0 = torch.lerp(x0, lat, anchor)
            z = b.sqrt() * x0 + (1.0 - b).sqrt() * eps
        raise RuntimeError("DDIM loop exited unexpectedly")

    def _run_ddim_group(
        self,
        lat: torch.Tensor,
        guide: torch.Tensor,
        ctx_ids: torch.Tensor,
        times: tuple[int, ...],
    ) -> torch.Tensor:
        # Micro-batch chunking keeps 384x384 (48x48 latent) VRAM low; GroupNorm only -> exact invariance.
        B = lat.shape[0]
        if B <= self.micro_batch:
            return self._run_ddim_chunk(lat, guide, ctx_ids, times)
        parts = []
        for s in range(0, B, self.micro_batch):
            e = min(B, s + self.micro_batch)
            parts.append(self._run_ddim_chunk(lat[s:e], guide[s:e], ctx_ids[s:e], times))
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def forward(
        self,
        x_norm: torch.Tensor,
        is_catalog: torch.Tensor,
        norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ):
        """Returns (teacher_tokens (B, grid*grid, 960), ctx_ids (B,))."""
        device = x_norm.device
        B = x_norm.shape[0]
        mean = torch.tensor(norm_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(norm_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        rgb01 = (x_norm.float() * std + mean).clamp(0.0, 1.0)
        x_in = rgb01 * 2.0 - 1.0
        if x_in.shape[-2] != self.input_size or x_in.shape[-1] != self.input_size:
            x_in = F.interpolate(x_in, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        with torch.amp.autocast("cuda", enabled=False):
            ae_dtype = next(self.net.ae.parameters()).dtype
            lat_parts, guide_parts = [], []
            for s in range(0, B, self.micro_batch):
                xc = x_in[s : s + self.micro_batch]
                lat_parts.append(self.net.ae.encode(xc.to(dtype=ae_dtype)).latents.float())
                guide_parts.append(F.avg_pool2d(self.net.edges(xc.float()), 8))
            lat = torch.cat(lat_parts, dim=0)
            guide = torch.cat(guide_parts, dim=0)

        ctx_ids = torch.randint(0, self.num_contexts, (B,), device=device, dtype=torch.long)
        is_cat = is_catalog.to(device=device, dtype=torch.bool)
        out = torch.empty(B, self.grid * self.grid, self.teacher_dim, device=device, dtype=torch.float32)

        if bool(is_cat.any()):
            idx_c = torch.where(is_cat)[0]
            out[idx_c] = self._run_ddim_group(lat[idx_c], guide[idx_c], ctx_ids[idx_c], self.catalog_times)
        if bool((~is_cat).any()):
            idx_r = torch.where(~is_cat)[0]
            out[idx_r] = self._run_ddim_group(lat[idx_r], guide[idx_r], ctx_ids[idx_r], self.real_times)
        return out, ctx_ids

    def _run_appearance_chunk(
        self,
        lat: torch.Tensor,
        guide: torch.Tensor,
        ctx_ids: torch.Tensor,
        times: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run multi-step DDIM to t=90 and return (global_feat (mb, 960), style_feat (mb, 1920))."""
        device = lat.device
        B = lat.shape[0]
        a0 = self.net.alpha[times[0]].to(device=device, dtype=torch.float32)
        z = a0.sqrt() * lat + (1.0 - a0).sqrt() * torch.randn_like(lat)
        anchor = 0.035 + 0.27 * guide
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

        for step_idx, (t_val, next_t) in enumerate(zip(times, times[1:] + (0,))):
            a = self.net.alpha[t_val].to(device=device, dtype=torch.float32)
            b = self.net.alpha[next_t].to(device=device, dtype=torch.float32)
            ts = torch.full((B,), t_val, device=device, dtype=torch.long)
            self._feats.clear()
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eps = self.net.epsilon(z, ts, lat, guide, ctx_ids)
            else:
                with torch.amp.autocast("cuda", enabled=False):
                    eps = self.net.epsilon(z, ts, lat, guide, ctx_ids)
            eps = eps.float()
            if step_idx == len(times) - 1:
                f1 = self._feats.pop("up1").float()  # (mb, 640, 48, 48)
                f2 = self._feats.pop("up2").float()  # (mb, 320, 48, 48)
                g1 = F.normalize(f1, dim=1).mean(dim=(2, 3))
                g2 = F.normalize(f2, dim=1).mean(dim=(2, 3))
                g_feat = F.normalize(torch.cat([g1, g2], dim=1), dim=-1)  # (mb, 960)
                mu = torch.cat([f1.mean(dim=(2, 3)), f2.mean(dim=(2, 3))], dim=1)
                sd = torch.cat([f1.std(dim=(2, 3), unbiased=False), f2.std(dim=(2, 3), unbiased=False)], dim=1)
                s_feat = torch.cat([F.normalize(mu, dim=-1), F.normalize(sd, dim=-1)], dim=1)  # (mb, 1920)
                return g_feat, s_feat
            x0 = (z - (1.0 - a).sqrt() * eps) / a.sqrt()
            x0 = torch.lerp(x0, lat, anchor)
            z = b.sqrt() * x0 + (1.0 - b).sqrt() * eps
        raise RuntimeError("Appearance DDIM loop exited unexpectedly")

    def _run_appearance_group(self, lat, guide, ctx_ids, times):
        B = lat.shape[0]
        if B <= self.micro_batch:
            return self._run_appearance_chunk(lat, guide, ctx_ids, times)
        gs, ss = [], []
        for s in range(0, B, self.micro_batch):
            e = min(B, s + self.micro_batch)
            g, st = self._run_appearance_chunk(lat[s:e], guide[s:e], ctx_ids[s:e], times)
            gs.append(g)
            ss.append(st)
        return torch.cat(gs, dim=0), torch.cat(ss, dim=0)

    def _encode_lat_guide(self, x_norm, norm_mean, norm_std):
        device = x_norm.device
        B = x_norm.shape[0]
        mean = torch.tensor(norm_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(norm_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        rgb01 = (x_norm.float() * std + mean).clamp(0.0, 1.0)
        x_in = rgb01 * 2.0 - 1.0
        if x_in.shape[-2] != self.input_size or x_in.shape[-1] != self.input_size:
            x_in = F.interpolate(x_in, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", enabled=False):
            ae_dtype = next(self.net.ae.parameters()).dtype
            lat_parts, guide_parts = [], []
            for s in range(0, B, self.micro_batch):
                xc = x_in[s : s + self.micro_batch]
                lat_parts.append(self.net.ae.encode(xc.to(dtype=ae_dtype)).latents.float())
                guide_parts.append(F.avg_pool2d(self.net.edges(xc.float()), 8))
            lat = torch.cat(lat_parts, dim=0)
            guide = torch.cat(guide_parts, dim=0)
        return lat, guide

    @torch.no_grad()
    def extract_appearance_stats(
        self,
        x_norm: torch.Tensor,
        is_catalog: torch.Tensor,
        norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ):
        """4-step (catalog) / 2-step (real) DDIM at t=90 -> (global_feat (B, 960), style_feat (B, 1920), ctx_ids (B,))."""
        device = x_norm.device
        B = x_norm.shape[0]
        lat, guide = self._encode_lat_guide(x_norm, norm_mean, norm_std)
        ctx_ids = torch.randint(0, self.num_contexts, (B,), device=device, dtype=torch.long)
        is_cat = is_catalog.to(device=device, dtype=torch.bool)
        g_out = torch.empty(B, self.teacher_dim, device=device, dtype=torch.float32)
        s_out = torch.empty(B, self.teacher_dim * 2, device=device, dtype=torch.float32)
        if bool(is_cat.any()):
            idx_c = torch.where(is_cat)[0]
            gc, sc = self._run_appearance_group(lat[idx_c], guide[idx_c], ctx_ids[idx_c], self.catalog_times)
            g_out[idx_c], s_out[idx_c] = gc, sc
        if bool((~is_cat).any()):
            idx_r = torch.where(~is_cat)[0]
            gr, sr = self._run_appearance_group(lat[idx_r], guide[idx_r], ctx_ids[idx_r], self.real_times)
            g_out[idx_r], s_out[idx_r] = gr, sr
        return g_out, s_out, ctx_ids

    @torch.no_grad()
    def extract_single_step_grid(
        self,
        x_norm: torch.Tensor,
        norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        timesteps: tuple[int, ...] = (150, 230, 300),
    ) -> torch.Tensor:
        """Single-step native D-JEPA grid extraction (shared U-Net, ZERO duplicate VRAM, NO ae.decode())."""
        device = x_norm.device
        B = x_norm.shape[0]
        lat, guide = self._encode_lat_guide(x_norm, norm_mean, norm_std)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        ts_choices = torch.tensor(timesteps, device=device, dtype=torch.long)
        chunks = []
        for s in range(0, B, self.micro_batch):
            e = min(B, s + self.micro_batch)
            lc, gc = lat[s:e], guide[s:e]
            mb = lc.shape[0]
            t = ts_choices[torch.randint(0, len(ts_choices), (mb,), device=device)]
            a = self.net.alpha[t].to(device=device, dtype=torch.float32).view(mb, 1, 1, 1)
            noisy = a.sqrt() * lc + (1.0 - a).sqrt() * torch.randn_like(lc)
            ctx_ids = torch.randint(0, self.num_contexts, (mb,), device=device, dtype=torch.long)
            self._feats.clear()
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = self.net.epsilon(noisy, t, lc, gc, ctx_ids)
            else:
                with torch.amp.autocast("cuda", enabled=False):
                    _ = self.net.epsilon(noisy, t, lc, gc, ctx_ids)
            f1 = self._feats.pop("up1").float()
            f2 = self._feats.pop("up2").float()
            if f1.shape[-2] != self.grid or f1.shape[-1] != self.grid:
                f1 = F.adaptive_avg_pool2d(f1, (self.grid, self.grid))
            if f2.shape[-2] != self.grid or f2.shape[-1] != self.grid:
                f2 = F.adaptive_avg_pool2d(f2, (self.grid, self.grid))
            feat = torch.cat([F.normalize(f1, dim=1), F.normalize(f2, dim=1)], dim=1)
            chunks.append(feat.flatten(2).transpose(1, 2).contiguous())
        return torch.cat(chunks, dim=0)


class AppearanceDomainDecoder(nn.Module):
    """Training-ONLY 4-step/2-step shelf appearance & style-stat domain-shift decoder for z_series.

    Reads ONLY z_series (B, 1024) -> strictly isolated from vol_head and detail_head!
    Sample routing weights: flavor=1.2, easy=1.0, type_ar=0.8, type_microtext=0.6.
    """

    DEFAULT_ROUTE_WEIGHTS = {
        "flavor": 1.2,
        "easy": 1.0,
        "type_ar": 0.8,
        "type_microtext": 0.6,
    }

    def __init__(
        self,
        route_to_idx: dict[str, int],
        series_dim: int = 1024,
        teacher_dim: int = 960,
        hidden_dim: int = 512,
        num_contexts: int = 4,
        route_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.series_dim = int(series_dim)
        self.teacher_dim = int(teacher_dim)
        self.in_scale = math.sqrt(float(series_dim))  # restore unit-variance scale for L2-normed z_series before LN/MLP
        rw_map = dict(self.DEFAULT_ROUTE_WEIGHTS)
        if route_weights:
            rw_map.update(route_weights)
        w_vec = torch.zeros(len(route_to_idx), dtype=torch.float32)
        for name, idx in route_to_idx.items():
            w_vec[idx] = float(rw_map.get(name, 1.0))
        self.register_buffer("route_weight_table", w_vec, persistent=False)

        self.shelf_cond_embed = nn.Embedding(num_contexts, series_dim)
        self.domain_embed = nn.Embedding(2, series_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(series_dim),
            nn.Linear(series_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.LayerNorm(hidden_dim),
        )
        self.global_head = nn.Linear(hidden_dim, teacher_dim)
        self.style_head = nn.Linear(hidden_dim, teacher_dim * 2)

    @staticmethod
    def _cos_smoothl1(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        p = F.normalize(pred.float(), dim=-1)
        t = F.normalize(tgt.detach().float(), dim=-1)
        cos_l = 1.0 - (p * t).sum(dim=-1)
        l1_l = F.smooth_l1_loss(p, t, beta=0.5, reduction="none").mean(dim=-1)
        return cos_l + 0.5 * l1_l

    def forward(
        self,
        z_series: torch.Tensor,
        global_target: torch.Tensor,
        style_target: torch.Tensor,
        ctx_ids: torch.Tensor,
        is_catalog: torch.Tensor,
        route_labels: torch.Tensor,
    ):
        device = z_series.device
        cond = (
            self.shelf_cond_embed(ctx_ids.to(device=device)).to(dtype=z_series.dtype)
            + self.domain_embed(is_catalog.to(device=device, dtype=torch.long)).to(dtype=z_series.dtype)
        )
        # Scale L2-normed z_series back to unit variance so gradients into backbone LoRA match L_main magnitude
        h = self.mlp(z_series * self.in_scale + cond)
        pred_g = self.global_head(h)
        pred_s = self.style_head(h)
        td = self.teacher_dim

        l_g = self._cos_smoothl1(pred_g, global_target)
        l_mu = self._cos_smoothl1(pred_s[:, :td], style_target[:, :td])
        l_sd = self._cos_smoothl1(pred_s[:, td:], style_target[:, td:])
        l_st = 0.5 * (l_mu + l_sd)

        sw = self.route_weight_table.to(device=device)[route_labels]
        denom = sw.sum().clamp(min=1e-6)
        loss_g = (l_g * sw).sum() / denom
        loss_s = (l_st * sw).sum() / denom
        loss = 0.5 * loss_g + 0.5 * loss_s
        return loss, {"app_global": float(loss_g.detach().item()), "app_style": float(loss_s.detach().item())}


class LatentShelfDomainDecoder(nn.Module):
    """Decoder 1: Predicts multi-step shelf-domain U-Net latent features from z_vol grid tokens.

    Anti-poisoning hard routing: type_microtext = 0.0 (zero gradient guaranteed!).
    """

    DEFAULT_ROUTE_WEIGHTS = {
        "type_ar": 1.5,
        "easy": 1.0,
        "flavor": 0.5,
        "type_microtext": 0.0,
    }

    def __init__(
        self,
        route_to_idx: dict[str, int],
        in_dim: int = 256,
        teacher_dim: int = 960,
        grid: int = 24,
        num_contexts: int = 4,
        mask_ratio: float = 0.25,
        depth: int = 2,
        nhead: int = 4,
        route_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.grid = int(grid)
        self.teacher_dim = int(teacher_dim)
        self.mask_ratio = float(mask_ratio)

        rw_map = dict(self.DEFAULT_ROUTE_WEIGHTS)
        if route_weights:
            rw_map.update(route_weights)
        w_vec = torch.zeros(len(route_to_idx), dtype=torch.float32)
        for name, idx in route_to_idx.items():
            w_vec[idx] = float(rw_map.get(name, 0.0))
        self.register_buffer("route_weight_table", w_vec, persistent=False)

        self.in_norm = nn.LayerNorm(in_dim)
        self.shelf_cond_embed = nn.Embedding(num_contexts, in_dim)
        self.domain_embed = nn.Embedding(2, in_dim)  # 0=real crop, 1=white-bg catalog
        self.mask_token = nn.Parameter(torch.zeros(1, 1, in_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer("pos_2d", _build_2d_sincos_pos(grid, in_dim, torch.device("cpu")), persistent=False)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=in_dim,
            nhead=nhead,
            dim_feedforward=in_dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, teacher_dim),
        )

    def _sample_random_fg_mask(self, patch_mask: torch.Tensor) -> torch.Tensor:
        B, G, _ = patch_mask.shape
        N = G * G
        valid = patch_mask.reshape(B, N) > 0.5
        if self.mask_ratio <= 0.0:
            return torch.zeros(B, N, dtype=torch.bool, device=patch_mask.device)
        rand = torch.rand(B, N, device=patch_mask.device)
        return (rand < self.mask_ratio) & valid

    def forward(
        self,
        vol_grid_tokens: torch.Tensor,
        teacher_tokens: torch.Tensor,
        ctx_ids: torch.Tensor,
        is_catalog: torch.Tensor,
        patch_mask: torch.Tensor,
        route_labels: torch.Tensor,
    ):
        B, N, D = vol_grid_tokens.shape
        device = vol_grid_tokens.device
        sw = self.route_weight_table.to(device=device)[route_labels]
        active = sw > 0.0
        if not bool(active.any()):
            return vol_grid_tokens.sum() * 0.0, {"dec1_loss": 0.0, "dec1_active": 0.0}

        valid_flat = patch_mask.reshape(B, N) > 0.5
        mask_pos = self._sample_random_fg_mask(patch_mask)
        h = self.in_norm(vol_grid_tokens)
        mt = self.mask_token.to(dtype=h.dtype).expand(B, N, D)
        h = torch.where(mask_pos.unsqueeze(-1), mt, h)
        pos = self.pos_2d.to(device=device, dtype=h.dtype)
        cond = (
            self.shelf_cond_embed(ctx_ids.to(device=device)).unsqueeze(1).to(dtype=h.dtype)
            + self.domain_embed(is_catalog.to(device=device, dtype=torch.long)).unsqueeze(1).to(dtype=h.dtype)
        )
        pred = self.out_proj(self.decoder(h + pos + cond))

        p = F.normalize(pred.float(), dim=-1)
        t = F.normalize(teacher_tokens.detach().float(), dim=-1)
        cos_l = 1.0 - (p * t).sum(dim=-1)
        l1_l = F.smooth_l1_loss(p, t, beta=0.5, reduction="none").mean(dim=-1)
        tok_l = cos_l + 0.5 * l1_l  # (B, N)

        vf = valid_flat.float()
        per_sample = (tok_l * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        loss = (per_sample * sw).sum() / sw.sum().clamp(min=1e-6)
        return loss, {"dec1_loss": float(loss.detach().item()), "dec1_active": float(active.float().mean().item())}


def _split_spec_tokens(sku_name: str) -> list[str]:
    """Extract digit-split volume/count micro-text tokens (e.g., '50 CT' -> ['5','0','ct'])."""
    toks = []
    seen = set()
    for m in _SPEC_RE.finditer((sku_name or "").lower()):
        raw = m.group(0).strip()
        num_m = re.match(r"(\d+(?:\.\d+)?)\s*(.+)", raw)
        if not num_m:
            continue
        num_s, unit_s = num_m.group(1), re.sub(r"\s+", " ", num_m.group(2).strip())
        unit_tok = _UNIT_MAP.get(unit_s, unit_s.replace(" ", ""))
        key = (num_s, unit_tok)
        if key in seen:
            continue
        seen.add(key)
        toks.extend(list(num_s))
        toks.append(unit_tok)
        if len(toks) >= 8:
            break
    return toks[:8]


def build_locca_metadata(
    sorted_train_skus: list[str],
    sku_meta: dict[str, dict],
    max_seq_len: int = 16,
    max_vocab_words: int = 1400,
):
    """Build train-only digit+keyword vocabulary, target sequences, weights, and attribute phrases."""
    by_cluster = defaultdict(list)
    for sid in sorted_train_skus:
        by_cluster[sku_meta[sid]["cluster_id"]].append(sid)

    # Compute twin-cluster differentiating words (exact flavor/scent/spec differences!)
    sku_diff_words = {}
    word_freq = Counter()
    for cid, sids in by_cluster.items():
        wsets = {}
        for sid in sids:
            ws = [w for w in _WORD_RE.findall(sku_meta[sid]["sku_name"].lower()) if w not in _STOPWORDS and len(w) >= 2 and not w.isdigit()]
            wsets[sid] = set(ws)
            for w in ws:
                word_freq[w] += 1
        if len(sids) >= 2:
            common = set.intersection(*wsets.values())
            for sid in sids:
                sku_diff_words[sid] = sorted(wsets[sid] - common)
        else:
            for sid in sids:
                # For easy SKUs, keep first 3 informative words
                ws = [w for w in _WORD_RE.findall(sku_meta[sid]["sku_name"].lower()) if w not in _STOPWORDS and len(w) >= 3 and not w.isdigit()]
                sku_diff_words[sid] = ws[:3]

    vocab = list(_SPECIAL_TOKS)
    for t in _BASE_SPEC_TOKS:
        if t not in vocab:
            vocab.append(t)
    # Prioritize diff words first, then frequent words
    diff_freq = Counter(w for ws in sku_diff_words.values() for w in ws)
    for w, _ in diff_freq.most_common(max_vocab_words):
        if w not in vocab:
            vocab.append(w)
    for w, _ in word_freq.most_common(max_vocab_words):
        if len(vocab) >= len(_SPECIAL_TOKS) + len(_BASE_SPEC_TOKS) + max_vocab_words:
            break
        if w not in vocab:
            vocab.append(w)

    tok2id = {t: i for i, t in enumerate(vocab)}
    pad_id, bos_id, eos_id, unk_id = tok2id["<PAD>"], tok2id["<BOS>"], tok2id["<EOS>"], tok2id["<UNK>"]
    spec_id, attr_id = tok2id["<SPEC>"], tok2id["<ATTR>"]

    seq_ids = torch.full((len(sorted_train_skus), max_seq_len), pad_id, dtype=torch.long)
    seq_weights = torch.zeros((len(sorted_train_skus), max_seq_len), dtype=torch.float32)
    attr_prompts = []

    for i, sid in enumerate(sorted_train_skus):
        name = sku_meta[sid]["sku_name"]
        spec_toks = _split_spec_tokens(name)
        diff_ws = [w for w in sku_diff_words.get(sid, []) if not any(ch.isdigit() for ch in w)][:4]
        ids = [bos_id]
        wts = [0.0]
        if spec_toks:
            ids.append(spec_id); wts.append(1.0)
            for st in spec_toks:
                ids.append(tok2id.get(st, unk_id))
                wts.append(2.0)  # Upweight exact micro-text digits & units!
        if diff_ws:
            ids.append(attr_id); wts.append(1.0)
            for dw in diff_ws:
                ids.append(tok2id.get(dw, unk_id))
                wts.append(2.0)  # Upweight twin-differentiating flavor/variant words!
        if len(ids) >= max_seq_len:
            ids = ids[: max_seq_len - 1]
            wts = wts[: max_seq_len - 1]
        ids.append(eos_id); wts.append(0.5)
        L = len(ids)
        seq_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        seq_weights[i, :L] = torch.tensor(wts, dtype=torch.float32)

        raw_specs = " ".join(dict.fromkeys(re.sub(r"\s+", "", m.group(0).lower()) for m in _SPEC_RE.finditer(name.lower())))
        attr_text = f"microtext {raw_specs} | attribute {' '.join(diff_ws)}".strip(" |")
        attr_prompts.append(attr_text if attr_text else name.lower())

    return {
        "vocab": vocab,
        "tok2id": tok2id,
        "seq_ids": seq_ids,
        "seq_weights": seq_weights,
        "attr_prompts": attr_prompts,
        "pad_id": pad_id,
    }


class LocCaDetailDecoder(nn.Module):
    """Decoder 2: LocCa-style autoregressive micro-text/flavor keyword + local attribute decoder.

    Reads ONLY high-res raw_patches (576xD) + z_detail (64x128) -> strictly isolated from vol_head!
    Mirrored routing weights: type_microtext=1.5, flavor=1.3, type_ar=1.0, easy=0.8.
    """

    DEFAULT_ROUTE_WEIGHTS = {
        "type_microtext": 1.5,
        "flavor": 1.3,
        "type_ar": 1.0,
        "easy": 0.8,
    }

    def __init__(
        self,
        model_dir: str,
        sorted_train_skus: list[str],
        sku_meta: dict[str, dict],
        route_to_idx: dict[str, int],
        device: torch.device | str = "cpu",
        raw_dim: int = 1024,
        detail_dim: int = 128,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 2,
        max_seq_len: int = 16,
        twin_weight: float = 3.0,
        route_weights: dict[str, float] | None = None,
        use_ce: bool = True,
    ):
        super().__init__()
        self.use_ce = bool(use_ce)
        meta = build_locca_metadata(sorted_train_skus, sku_meta, max_seq_len=max_seq_len)
        self.vocab_size = len(meta["vocab"]) if self.use_ce else 0
        self.pad_id = int(meta["pad_id"])
        self.max_seq_len = int(max_seq_len)
        self.twin_weight = float(twin_weight)

        if self.use_ce:
            self.register_buffer("seq_ids", meta["seq_ids"], persistent=False)
            self.register_buffer("seq_weights", meta["seq_weights"], persistent=False)

        rw_map = dict(self.DEFAULT_ROUTE_WEIGHTS)
        if route_weights:
            rw_map.update(route_weights)
        w_vec = torch.zeros(len(route_to_idx), dtype=torch.float32)
        for name, idx in route_to_idx.items():
            w_vec[idx] = float(rw_map.get(name, 1.0))
        self.register_buffer("route_weight_table", w_vec, persistent=False)

        # Cache compact attribute text embeddings via frozen SigLIP 2 text encoder (training-only!)
        attr_embs = SigLIP2TextAuxiliary.encode_texts(meta["attr_prompts"], model_dir=str(model_dir), device=device, batch_size=128)
        self.text_dim = int(attr_embs.shape[1])
        self.register_buffer("attr_text_emb", attr_embs.cpu(), persistent=False)

        # Visual memory projections (raw_patches + z_detail)
        self.raw_proj = nn.Sequential(nn.LayerNorm(raw_dim), nn.Linear(raw_dim, d_model))
        self.det_proj = nn.Sequential(nn.LayerNorm(detail_dim), nn.Linear(detail_dim, d_model))
        self.mem_type_emb = nn.Embedding(2, d_model)  # 0=raw_patch, 1=z_detail

        # Autoregressive LocCa text decoder (skipped when use_ce=False for open-set alignment!)
        if self.use_ce:
            self.tok_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=self.pad_id)
            self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)
            dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=0.05,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.text_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
            self.lm_norm = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, self.vocab_size)

        # Local attribute localization queries (spec micro-text query + flavor keyword query)
        self.attr_queries = nn.Parameter(torch.zeros(1, 2, d_model))
        nn.init.trunc_normal_(self.attr_queries, std=0.02)
        self.attr_xattn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=0.05, batch_first=True)
        self.attr_proj = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, self.text_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))

    def _pairwise_sigmoid_align(self, vis_emb, txt_emb, y_vis, y_txt, c_vis, c_txt, sample_weights=None):
        scale = torch.exp(self.log_scale.clamp(math.log(2.0), math.log(50.0)))
        logits = scale * (vis_emb @ txt_emb.T) + self.bias
        same_sku = y_vis.unsqueeze(1) == y_txt.unsqueeze(0)
        targets = torch.where(same_sku, 1.0, -1.0)
        hard_neg = (c_vis.unsqueeze(1) == c_txt.unsqueeze(0)) & (~same_sku)
        weights = torch.where(hard_neg, self.twin_weight, 1.0)
        if sample_weights is not None:
            weights = weights * sample_weights.unsqueeze(1)
        loss_mat = F.softplus(-targets * logits) * weights
        pos_m = same_sku.float()
        neg_m = (~same_sku).float()
        pos_w = pos_m * (sample_weights.unsqueeze(1) if sample_weights is not None else 1.0)
        pos_l = (loss_mat * pos_m).sum() / pos_w.sum().clamp(min=1.0)
        neg_l = (loss_mat * neg_m).sum() / (neg_m * weights).sum().clamp(min=1.0)
        return 0.5 * (pos_l + neg_l)

    def forward(
        self,
        raw_patches: torch.Tensor,
        z_detail: torch.Tensor,
        patch_mask: torch.Tensor,
        det_mask: torch.Tensor,
        sku_labels: torch.Tensor,
        cluster_labels: torch.Tensor,
        route_labels: torch.Tensor,
    ):
        B, N_r, _ = raw_patches.shape
        device = raw_patches.device

        # Build masked local visual memory: [576 raw patches | 64 detail tokens]
        h_raw = self.raw_proj(raw_patches) + self.mem_type_emb.weight[0].view(1, 1, -1)
        h_det = self.det_proj(z_detail) + self.mem_type_emb.weight[1].view(1, 1, -1)
        memory = torch.cat([h_raw, h_det], dim=1)  # (B, 640, d_model)
        mem_valid = torch.cat([patch_mask.reshape(B, N_r) > 0.5, det_mask > 0.5], dim=1)
        # Ensure no row is 100% masked out
        all_pad = ~mem_valid.any(dim=1)
        if bool(all_pad.any()):
            mem_valid = mem_valid.clone()
            mem_valid[all_pad, 0] = True
        mem_kpm = ~mem_valid  # True = ignored by MultiheadAttention

        rw = self.route_weight_table.to(device=device)[route_labels]  # (B,)

        # 1. Optional autoregressive micro-text & flavor keyword prediction (closed-vocab CE)
        l_ce_val = 0.0
        l_ce = None
        if self.use_ce:
            seqs = self.seq_ids.to(device=device)[sku_labels]      # (B, L)
            swts = self.seq_weights.to(device=device)[sku_labels]  # (B, L)
            inp_ids = seqs[:, :-1]   # (B, L-1)
            tgt_ids = seqs[:, 1:]    # (B, L-1)
            tgt_wts = swts[:, 1:]    # (B, L-1)
            T = inp_ids.shape[1]

            tgt_emb = self.tok_emb(inp_ids) + self.pos_emb[:, :T, :].to(dtype=memory.dtype)
            causal_mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
            dec_out = self.text_decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=causal_mask,
                memory_key_padding_mask=mem_kpm,
            )
            logits = self.lm_head(self.lm_norm(dec_out)).float()  # (B, T, V)
            ce_tok = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                tgt_ids.reshape(-1),
                ignore_index=self.pad_id,
                reduction="none",
                label_smoothing=0.05,
            ).view(B, T)
            eff_w = tgt_wts * rw.unsqueeze(1)
            l_ce = (ce_tok * eff_w).sum() / eff_w.sum().clamp(min=1e-6)
            l_ce_val = float(l_ce.detach().item())

        # 2. Open-set local cross-attention attribute query alignment (SigLIP 2 attribute embeddings)
        q = self.attr_queries.to(dtype=memory.dtype).expand(B, -1, -1)
        q_out, _ = self.attr_xattn(q, memory, memory, key_padding_mask=mem_kpm, need_weights=False)
        vis_attr = F.normalize(self.attr_proj(q_out.reshape(B, -1)).float(), dim=-1)

        uniq_skus, first_idx = torch.unique(sku_labels, return_inverse=True)
        uniq_clusters = torch.zeros_like(uniq_skus)
        uniq_clusters[first_idx] = cluster_labels
        txt_attr = self.attr_text_emb[uniq_skus.cpu()].to(device=device, dtype=torch.float32)
        l_align = self._pairwise_sigmoid_align(
            vis_attr, txt_attr, sku_labels, uniq_skus, cluster_labels, uniq_clusters,
            sample_weights=(None if self.use_ce else rw),
        )

        loss = (0.5 * l_ce + 0.5 * l_align) if self.use_ce else l_align
        return loss, {"dec2_ce": l_ce_val, "dec2_align": float(l_align.detach().item()), "vocab": self.vocab_size}
