"""Training-ONLY Latent JEPA Masked Patch Predictor for VolDec-V4.

Forces the ViT LoRA layers to encode subtle local structures (micro-text digits,
volume stamps, flavor icons) in latent embedding space rather than pixel space.
Uses gradient-energy-weighted block masking (40%-50% of valid patches) and an EMA
target projection head to guarantee zero representation collapse.
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_2d_sincos_pos(grid: int, dim: int, device: torch.device) -> torch.Tensor:
    """Return fixed 2D sinusoidal positional embedding of shape (1, grid*grid, dim)."""
    assert dim % 4 == 0
    d_half = dim // 2
    omega = torch.arange(d_half // 2, device=device, dtype=torch.float32) / (d_half // 2)
    omega = 1.0 / (10000.0 ** omega)
    ys = torch.arange(grid, device=device, dtype=torch.float32)
    xs = torch.arange(grid, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ey = gy.flatten().unsqueeze(1) * omega.unsqueeze(0)
    ex = gx.flatten().unsqueeze(1) * omega.unsqueeze(0)
    pos = torch.cat([torch.sin(ey), torch.cos(ey), torch.sin(ex), torch.cos(ex)], dim=-1)
    return pos.unsqueeze(0)


@torch.no_grad()
def sample_jepa_block_mask(
    x_img: torch.Tensor,
    patch_mask: torch.Tensor,
    patch_size: int = 16,
    ratio_min: float = 0.40,
    ratio_max: float = 0.50,
    n_blocks: int = 4,
    causal_patch_mask: torch.Tensor | None = None,
    causal_max_frac: float = 0.30,
) -> torch.Tensor:
    """Sample saliency-biased rectangular block masks covering 40%-50% of VALID patches.

    Computes per-patch Sobel gradient energy (highlights micro-text digits & icons)
    plus a mild corner prior, then samples rectangular blocks centered on high-energy
    valid patches. Always strictly respects patch_mask (never wastes mask on padding).

    Args:
        x_img: (B, 3, H_px, W_px) normalized image tensor
        patch_mask: (B, G, G) float in {0, 1}
    Returns:
        bool_masked_pos: (B, G*G) bool tensor (True = masked target patch)
    """
    B, G, _ = patch_mask.shape
    device = x_img.device
    gray = x_img.mean(dim=1, keepdim=True).float()  # (B, 1, H_px, W_px)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
    energy = F.avg_pool2d(grad, kernel_size=patch_size, stride=patch_size).squeeze(1)  # (B, G, G)

    # Mild corner/edge boost where net-weight micro-text typically sits
    yy = torch.linspace(-1.0, 1.0, G, device=device)
    xx = torch.linspace(-1.0, 1.0, G, device=device)
    gy_c, gx_c = torch.meshgrid(yy, xx, indexing="ij")
    corner_prior = 1.0 + 0.35 * torch.clamp(gx_c.abs() + gy_c.abs() - 0.5, min=0.0)
    weights = (energy + 1e-3) * corner_prior.unsqueeze(0) * (patch_mask > 0.5).float()

    out = torch.zeros(B, G, G, dtype=torch.bool, device=device)
    ratio_targets = torch.empty(B, device=device).uniform_(ratio_min, ratio_max)

    for b in range(B):
        valid_b = patch_mask[b] > 0.5
        n_valid = int(valid_b.sum().item())
        if n_valid < 4:
            continue
        target_k = max(1, int(round(n_valid * float(ratio_targets[b].item()))))
        w_flat = weights[b].flatten()
        if w_flat.sum() <= 0:
            w_flat = valid_b.float().flatten()
        probs = w_flat / w_flat.sum()

        mask_b = out[b]
        if causal_patch_mask is not None:
            cm_b = (causal_patch_mask[b] > 0.5) & valid_b
            c_idx = torch.where(cm_b.flatten())[0]
            if c_idx.numel() > 0:
                c_cap = max(1, int(round(n_valid * causal_max_frac)))
                if c_idx.numel() > c_cap:
                    pick = c_idx[torch.randperm(c_idx.numel(), device=device)[:c_cap]]
                else:
                    pick = c_idx
                mask_b.view(-1)[pick] = True
        attempts = 0
        while int(mask_b.sum().item()) < target_k and attempts < n_blocks * 4:
            attempts += 1
            center = int(torch.multinomial(probs, 1).item())
            cy, cx = center // G, center % G
            area_each = max(4.0, (target_k - int(mask_b.sum().item())) / max(1, n_blocks - (attempts - 1) % n_blocks))
            ar = float(torch.empty(1).uniform_(0.6, 1.7).item())
            bh = max(2, min(G // 2 + 2, int(round(math.sqrt(area_each / ar)))))
            bw = max(2, min(G // 2 + 2, int(round(math.sqrt(area_each * ar)))))
            y0 = max(0, cy - bh // 2)
            x0 = max(0, cx - bw // 2)
            y1 = min(G, y0 + bh)
            x1 = min(G, x0 + bw)
            mask_b[y0:y1, x0:x1] |= valid_b[y0:y1, x0:x1]

        # Trim if slightly overshot above ratio_max
        max_k = int(round(n_valid * ratio_max))
        cur_idx = torch.where(mask_b.flatten())[0]
        if cur_idx.numel() > max_k and max_k >= 1:
            drop = cur_idx[torch.randperm(cur_idx.numel(), device=device)[max_k:]]
            mask_b.view(-1)[drop] = False

        # Ensure at least some context patches remain visible
        if int((valid_b & (~mask_b)).sum().item()) < 4:
            vis_keep = torch.where(valid_b.flatten())[0][:4]
            mask_b.view(-1)[vis_keep] = False
        out[b] = mask_b

    return out.reshape(B, G * G)


class LatentJEPAPredictor(nn.Module):
    """2-layer Transformer predictor operating strictly in latent embedding space."""

    def __init__(
        self,
        in_dim: int = 1024,
        pred_dim: int = 384,
        depth: int = 2,
        heads: int = 6,
        grid: int = 24,
        ema_decay: float = 0.996,
    ):
        super().__init__()
        self.grid = grid
        self.pred_dim = pred_dim
        self.ema_decay = float(ema_decay)

        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, pred_dim),
        )
        self.tgt_proj = copy.deepcopy(self.ctx_proj)
        for p in self.tgt_proj.parameters():
            p.requires_grad = False

        self.pred_mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.pred_mask_token, std=0.02)
        # Training-only input patch mask token for backbones without a native mask_token (e.g., SigLIP 2)
        self.input_mask_token = nn.Parameter(torch.zeros(1, 1, in_dim))
        nn.init.trunc_normal_(self.input_mask_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=heads,
            dim_feedforward=pred_dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.out_norm = nn.LayerNorm(pred_dim)
        self.register_buffer("pos_2d", _build_2d_sincos_pos(grid, pred_dim, torch.device("cpu")), persistent=False)

    @torch.no_grad()
    def update_ema(self):
        d = self.ema_decay
        for p_ema, p_on in zip(self.tgt_proj.parameters(), self.ctx_proj.parameters()):
            p_ema.data.mul_(d).add_(p_on.data, alpha=1.0 - d)

    def forward(
        self,
        ctx_patches: torch.Tensor,
        tgt_patches: torch.Tensor,
        bool_masked_pos: torch.Tensor,
        patch_mask: torch.Tensor,
        return_pred: bool = False,
    ):
        """Compute latent cosine + SmoothL1 JEPA loss on masked valid positions.

        Args:
            ctx_patches: (B, N, D) tokens extracted from masked input (with grad)
            tgt_patches: (B, N, D) tokens extracted from unmasked input (stop-grad target)
            bool_masked_pos: (B, N) bool (True = target masked patch)
            patch_mask: (B, G, G) float valid image patches
            return_pred: if True, returns (loss, pred) where pred is (B, N, pred_dim)
        """
        B, N, _ = ctx_patches.shape
        pos = self.pos_2d.to(ctx_patches.device, dtype=ctx_patches.dtype)
        valid_flat = patch_mask.reshape(B, N) > 0.5
        eval_mask = bool_masked_pos & valid_flat
        if eval_mask.sum() == 0:
            zero = ctx_patches.sum() * 0.0
            if return_pred:
                return zero, torch.zeros(B, N, self.pred_dim, device=ctx_patches.device, dtype=ctx_patches.dtype)
            return zero

        h_ctx = self.ctx_proj(ctx_patches)
        mask_tok = self.pred_mask_token.to(h_ctx.dtype).expand(B, N, -1)
        h_in = torch.where(bool_masked_pos.unsqueeze(-1), mask_tok, h_ctx) + pos
        pred = self.out_norm(self.predictor(h_in))

        with torch.no_grad():
            tgt = self.tgt_proj(tgt_patches.detach())

        p_sel = F.normalize(pred[eval_mask].float(), dim=-1)
        t_sel = F.normalize(tgt[eval_mask].float(), dim=-1)
        loss_cos = (1.0 - (p_sel * t_sel).sum(dim=-1)).mean()
        loss_l1 = F.smooth_l1_loss(p_sel, t_sel, beta=0.5)
        loss = loss_cos + 0.5 * loss_l1
        if return_pred:
            return loss, pred
        return loss
