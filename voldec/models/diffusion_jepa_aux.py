"""Training-ONLY Diffusion Latent Feature Distillation (D-JEPA) for VolDec-V4.

CRITICAL DEPLOYMENT GUARANTEE:
  - Frozen BK-SDM U-Net (fine-tuned refiner.pt) runs strictly under eval() + no_grad().
  - NEVER calls ae.decode() and NEVER generates, saves, or reads any synthetic RGB image!
  - ZERO diffusion / teacher / projection keys ever enter inference best.pt checkpoints.

ANTI-POISONING ROUTING GUARD:
  Per-sample route weighting directs geometric/lighting-curvature distillation to z_vol
  (and the parallel JEPA masked-prediction head) while strictly zeroing out MicroText
  samples so fine-grained corner digits inside z_detail are NEVER smoothed or overwritten:
    - type_ar:        1.5
    - easy:           1.0
    - flavor:         0.5
    - type_microtext: 0.0  (hard zero mask!)
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

DIFFUSION_SCRIPTS_DIR = "/datadrive/haoyu/VolDec/third_party/train-product-diffusion/scripts"


class FrozenDiffusionLatentTeacher(nn.Module):
    """Extracts frozen BK-SDM U-Net up_blocks[1] (640) + up_blocks[2] (320) -> (B, G*G, 960).

    Uses input resolution 192x192 (exact native training resolution of refiner.pt).
    BK-SDM has NO mid_block (`mid_block is None`); up_blocks[1] (640, 24x24) and
    up_blocks[2] (320, 24x24) carry rich physical edge, surface curvature, and
    shelf-illumination geometry features aligned natively to the 24x24 patch grid.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "/datadrive/haoyu/VolDec/results/1k/diffusion_full1k/fit/refiner.pt",
        weights_dir: str | Path = "/datadrive/haoyu/VolDec/third_party/train-product-diffusion/assets/weights",
        grid: int = 24,
        timesteps: tuple[int, ...] = (150, 230, 300),
        input_size: int = 192,
        micro_batch: int = 16,
    ):
        super().__init__()
        if DIFFUSION_SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, DIFFUSION_SCRIPTS_DIR)
        from product_model import ConditionalDiffusion  # noqa: E402

        ckpt = Path(checkpoint_path)
        wdir = Path(weights_dir)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = ConditionalDiffusion(state["config"], root=wdir, context=state["adapter"]["context"])
        net.load_adapter(state["adapter"])
        net.eval()
        for p in net.parameters():
            p.requires_grad = False
        self.net = net
        self.grid = int(grid)
        self.input_size = int(input_size)
        self.micro_batch = int(micro_batch)
        self.timesteps = tuple(int(t) for t in timesteps)
        self.teacher_dim = 640 + 320  # up_blocks[1] (640) + up_blocks[2] (320) = 960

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
        # Always keep the diffusion teacher strictly frozen in eval mode!
        super().train(False)
        self.net.eval()
        return self

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _forward_chunk(self, x_in: torch.Tensor) -> torch.Tensor:
        device = x_in.device
        self._feats.clear()
        with torch.amp.autocast("cuda", enabled=False):
            ae_dtype = next(self.net.ae.parameters()).dtype
            lat = self.net.ae.encode(x_in.to(dtype=ae_dtype)).latents.float()
            edge = F.avg_pool2d(self.net.edges(x_in.float()), 8)
            B = lat.shape[0]
            ts_choices = torch.tensor(self.timesteps, device=device, dtype=torch.long)
            t_idx = torch.randint(0, len(ts_choices), (B,), device=device)
            t = ts_choices[t_idx]
            a = self.net.alpha[t].to(device=device, dtype=torch.float32).view(B, 1, 1, 1)
            noise = torch.randn_like(lat)
            noisy = a.sqrt() * lat + (1.0 - a).sqrt() * noise
            ctx_ids = torch.randint(0, len(self.net.context), (B,), device=device)
        # Single frozen denoising step — NO ae.decode()!
        if self.input_size >= 384 and device.type == "cuda" and torch.cuda.is_bf16_supported():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = self.net.epsilon(noisy, t, lat, edge, ctx_ids)
        else:
            with torch.amp.autocast("cuda", enabled=False):
                _ = self.net.epsilon(noisy, t, lat, edge, ctx_ids)

        f1 = self._feats.pop("up1").float()  # (B, 640, h1, w1)
        f2 = self._feats.pop("up2").float()  # (B, 320, h2, w2)
        if f1.shape[-2] != self.grid or f1.shape[-1] != self.grid:
            f1 = F.adaptive_avg_pool2d(f1, (self.grid, self.grid))
        if f2.shape[-2] != self.grid or f2.shape[-1] != self.grid:
            f2 = F.adaptive_avg_pool2d(f2, (self.grid, self.grid))
        f1 = F.normalize(f1, dim=1)
        f2 = F.normalize(f2, dim=1)
        feat = torch.cat([f1, f2], dim=1)  # (B, 960, G, G)
        return feat.flatten(2).transpose(1, 2).contiguous()  # (B, G*G, 960)

    @torch.no_grad()
    def forward(
        self,
        x_norm: torch.Tensor,
        norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ) -> torch.Tensor:
        """Extract L2-normalized U-Net geometry tokens (B, grid*grid, 960).

        Args:
            x_norm: (B, 3, H, W) normalized input tensor (same view fed to z_vol).
            norm_mean / norm_std: normalization used by the student backbone so we
                cleanly invert back to [-1, +1] expected by TAESD.
        """
        device = x_norm.device
        mean = torch.tensor(norm_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(norm_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        rgb01 = (x_norm.float() * std + mean).clamp(0.0, 1.0)
        x_in = rgb01 * 2.0 - 1.0
        if x_in.shape[-2] != self.input_size or x_in.shape[-1] != self.input_size:
            x_in = F.interpolate(x_in, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        B = x_in.shape[0]
        if self.input_size >= 384 and self.micro_batch > 0 and B > self.micro_batch:
            chunks = [self._forward_chunk(x_in[i : i + self.micro_batch]) for i in range(0, B, self.micro_batch)]
            return torch.cat(chunks, dim=0)
        return self._forward_chunk(x_in)


class DiffusionJEPADistillAux(nn.Module):
    """Lightweight trainable projection heads + anti-poisoning route-gated D-JEPA loss."""

    DEFAULT_ROUTE_WEIGHTS = {
        "type_ar": 1.5,
        "easy": 1.0,
        "flavor": 0.5,
        "type_microtext": 0.0,
    }

    def __init__(
        self,
        route_to_idx: dict[str, int],
        vol_grid_dim: int = 256,
        jepa_pred_dim: int = 384,
        teacher_dim: int = 960,
        jepa_weight: float = 0.5,
        route_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.jepa_weight = float(jepa_weight)
        self.teacher_dim = int(teacher_dim)

        rw_map = dict(self.DEFAULT_ROUTE_WEIGHTS)
        if route_weights:
            rw_map.update(route_weights)
        w_vec = torch.zeros(len(route_to_idx), dtype=torch.float32)
        for name, idx in route_to_idx.items():
            w_vec[idx] = float(rw_map.get(name, 0.0))
        self.register_buffer("route_weight_table", w_vec, persistent=False)

        self.vol_to_diff = nn.Sequential(
            nn.LayerNorm(vol_grid_dim),
            nn.Linear(vol_grid_dim, teacher_dim),
        )
        self.jepa_to_diff = nn.Sequential(
            nn.LayerNorm(jepa_pred_dim),
            nn.Linear(jepa_pred_dim, teacher_dim),
        )

    @staticmethod
    def _token_cos_smoothl1(pred_tok: torch.Tensor, tgt_tok: torch.Tensor) -> torch.Tensor:
        p = F.normalize(pred_tok.float(), dim=-1)
        t = F.normalize(tgt_tok.float(), dim=-1)
        cos_l = 1.0 - (p * t).sum(dim=-1)
        l1_l = F.smooth_l1_loss(p, t, beta=0.5, reduction="none").mean(dim=-1)
        return cos_l + 0.5 * l1_l  # (M,)

    def forward(
        self,
        vol_grid_tokens: torch.Tensor,
        teacher_tokens: torch.Tensor,
        patch_mask: torch.Tensor,
        route_labels: torch.Tensor,
        jepa_pred: torch.Tensor | None = None,
        jepa_mask: torch.Tensor | None = None,
    ):
        """Returns (total_loss, stats_dict). Zeroes out microtext samples completely."""
        B, N, _ = teacher_tokens.shape
        device = teacher_tokens.device
        sw = self.route_weight_table.to(device=device)[route_labels]  # (B,)
        active = sw > 0.0
        if not bool(active.any()):
            zero = vol_grid_tokens.sum() * 0.0
            return zero, {"diff_vol": 0.0, "diff_jepa": 0.0, "diff_active_frac": 0.0}

        valid_flat = (patch_mask.reshape(B, N) > 0.5)  # (B, N)
        t_det = teacher_tokens.detach().float()

        # 1. Direct geometric distillation into z_vol's spatial grid tokens
        v_proj = self.vol_to_diff(vol_grid_tokens)  # (B, N, teacher_dim)
        # Per-sample weighted average over valid foreground tokens (strictly excludes microtext!)
        tok_v_all = self._token_cos_smoothl1(v_proj.reshape(-1, self.teacher_dim), t_det.reshape(-1, self.teacher_dim)).view(B, N)
        vf = valid_flat.float()
        per_sample_v = (tok_v_all * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        denom_w = sw.sum().clamp(min=1e-6)
        l_vol = (per_sample_v * sw).sum() / denom_w

        # 2. Parallel masked JEPA prediction alignment (optional, when JEPA is active)
        l_jepa = v_proj.sum() * 0.0
        if jepa_pred is not None and jepa_mask is not None and self.jepa_weight > 0.0:
            j_proj = self.jepa_to_diff(jepa_pred)
            tok_j_all = self._token_cos_smoothl1(j_proj.reshape(-1, self.teacher_dim), t_det.reshape(-1, self.teacher_dim)).view(B, N)
            jf = (jepa_mask & valid_flat).float()
            has_j = (jf.sum(dim=1) > 0).float()
            sw_j = sw * has_j
            per_sample_j = (tok_j_all * jf).sum(dim=1) / jf.sum(dim=1).clamp(min=1.0)
            if float(sw_j.sum().item()) > 0.0:
                l_jepa = (per_sample_j * sw_j).sum() / sw_j.sum().clamp(min=1e-6)

        total = l_vol + self.jepa_weight * l_jepa
        stats = {
            "diff_vol": float(l_vol.detach().item()),
            "diff_jepa": float(l_jepa.detach().item()),
            "diff_active_frac": float(active.float().mean().item()),
        }
        return total, stats
