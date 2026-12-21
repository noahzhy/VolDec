"""VolDec: Physically Decoupled Three-Branch Architecture & Anti-Poisoning Losses.

Branches:
1. z_series (256-d): Standard square Resize -> Cluster/Super-Class appearance embedding.
2. z_vol (256-d): Strict Letterbox aspect-ratio-preserving input -> AR-aware FiLM
   modulation (from [log(W/H), W/(W+H), H/(W+H), area_ratio]) + Horizontal/Vertical
   Strip Pooling (masked to exclude padding tokens).
3. z_detail (N_p x 128-d): High-res Letterbox patch tokens for ColBERT-style MaxSim
   late interaction targeting micro-text (net weight, count, flavor words).

Regularization & Anti-Poisoning:
- L_decorr = ||Cov(z_series, z_vol)||_F^2
- z_vol contrastive loss masks out same-cluster Type-MicroText & Flavor sibling pairs
  so z_vol is NEVER poisoned by indistinguishable-shape text/flavor differences.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class ARStripPoolHead(nn.Module):
    """AR-aware geometric conditioning + Horizontal/Vertical Strip Pooling head."""

    def __init__(self, hidden_dim: int, out_dim: int = 256, meta_dim: int = 4, use_ar_meta: bool = True):
        super().__init__()
        self.use_ar_meta = use_ar_meta
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, hidden_dim * 2),
        )
        # Strip pooling produces: masked global avg + horiz strip mean/max + vert strip mean/max
        # Plus geometry metadata directly appended
        in_dim = hidden_dim * 3 + (meta_dim if use_ar_meta else 0)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, out_dim),
        )
        # Residual learnable scale for geometry vector
        self.geo_proj = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, patch_tokens: torch.Tensor, patch_mask: torch.Tensor, geo_meta: torch.Tensor):
        """Args:
            patch_tokens: (B, H*W, D)
            patch_mask: (B, H, W) float in {0, 1}
            geo_meta: (B, 4) [log(W/H), W/(W+H), H/(W+H), area_ratio]
        """
        B, N, D = patch_tokens.shape
        H, W = patch_mask.shape[1], patch_mask.shape[2]
        assert H * W == N, f"Token mismatch: {N} vs {H}x{W}"

        if self.use_ar_meta:
            film = self.meta_mlp(geo_meta)  # (B, 2D)
            gamma, beta = film.chunk(2, dim=-1)
            tokens = patch_tokens * (1.0 + 0.1 * torch.tanh(gamma.unsqueeze(1))) + 0.1 * beta.unsqueeze(1)
        else:
            tokens = patch_tokens

        x = tokens.view(B, H, W, D)
        m = patch_mask.unsqueeze(-1)  # (B, H, W, 1)

        # Masked global average
        global_feat = (x * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)

        # Horizontal strip pooling (collapse W -> strip along H, then mean+std across strips captures aspect profile)
        w_cnt = m.sum(dim=2).clamp(min=1.0)  # (B, H, 1)
        h_valid = (m.sum(dim=2) > 0).float()  # (B, H, 1)
        h_strips = (x * m).sum(dim=2) / w_cnt  # (B, H, D)
        h_mean = (h_strips * h_valid).sum(dim=1) / h_valid.sum(dim=1).clamp(min=1.0)

        # Vertical strip pooling (collapse H -> strip along W)
        h_cnt = m.sum(dim=1).clamp(min=1.0)  # (B, W, 1)
        w_valid = (m.sum(dim=1) > 0).float()  # (B, W, 1)
        v_strips = (x * m).sum(dim=1) / h_cnt  # (B, W, D)
        v_mean = (v_strips * w_valid).sum(dim=1) / w_valid.sum(dim=1).clamp(min=1.0)

        parts = [global_feat, h_mean, v_mean]
        if self.use_ar_meta:
            parts.append(geo_meta)
        feat = torch.cat(parts, dim=-1)
        out = self.proj(feat)
        if self.use_ar_meta:
            out = out + 0.35 * self.geo_proj(geo_meta)
        return F.normalize(out, dim=-1)


class VolDecNet(nn.Module):
    def __init__(
        self,
        backbone_name: str = "zhanganyi88/Cat2Real-DINOv3-384",
        unfreeze_last_n: int = 2,
        series_dim: int = 256,
        vol_dim: int = 256,
        detail_dim: int = 128,
        use_ar_meta: bool = True,
        single_vector_only: bool = False,
        detail_grid: int = 12,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.single_vector_only = single_vector_only
        self.detail_grid = detail_grid

        self.backbone = AutoModel.from_pretrained(backbone_name)
        cfg = self.backbone.config
        self.hidden_dim = cfg.hidden_size
        self.num_register_tokens = getattr(cfg, "num_register_tokens", 0)
        self.patch_size = getattr(cfg, "patch_size", 16)

        # Freeze backbone except last N transformer blocks + final layernorm
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last_n > 0:
            layers = self._get_layers()
            for blk in layers[-unfreeze_last_n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for attr in ["layernorm", "norm"]:
                if hasattr(self.backbone, attr):
                    for p in getattr(self.backbone, attr).parameters():
                        p.requires_grad = True

        # Branch 1: z_series (appearance / cluster-level)
        self.series_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, series_dim),
        )

        # Branch 2: z_vol (geometry / aspect-ratio / strip pooling)
        self.vol_head = ARStripPoolHead(
            self.hidden_dim, out_dim=vol_dim, meta_dim=4, use_ar_meta=use_ar_meta
        )

        # Branch 3: z_detail (ColBERT-style patch tokens for micro-text/flavor)
        self.detail_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, detail_dim),
        )

    def _get_layers(self):
        if hasattr(self.backbone, "layer"):
            return self.backbone.layer
        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            return self.backbone.encoder.layer
        if hasattr(self.backbone, "blocks"):
            return self.backbone.blocks
        raise RuntimeError(f"Cannot locate transformer layers in {type(self.backbone)}")

    def extract_tokens(self, pixel_values: torch.Tensor):
        out = self.backbone(pixel_values=pixel_values)
        seq = out.last_hidden_state  # (B, 1 + R + N_p, D)
        cls_tok = seq[:, 0, :]
        start_p = 1 + self.num_register_tokens
        patch_toks = seq[:, start_p:, :]
        return cls_tok, patch_toks

    def encode_series(self, x_resize: torch.Tensor) -> torch.Tensor:
        cls_tok, _ = self.extract_tokens(x_resize)
        return F.normalize(self.series_head(cls_tok), dim=-1)

    def encode_vol_and_detail(
        self,
        x_letterbox: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
    ):
        cls_tok, patch_toks = self.extract_tokens(x_letterbox)
        B, N, D = patch_toks.shape
        g_in = int(round(math.sqrt(N)))
        if patch_mask.shape[1] != g_in or patch_mask.shape[2] != g_in:
            pm = F.interpolate(
                patch_mask.unsqueeze(1).float(), size=(g_in, g_in), mode="nearest"
            ).squeeze(1)
        else:
            pm = patch_mask.float()

        z_vol = self.vol_head(patch_toks, pm, geo_meta)

        # Pool patch tokens to compact detail_grid x detail_grid for fast MaxSim
        pt_2d = patch_toks.transpose(1, 2).reshape(B, D, g_in, g_in)
        dg = self.detail_grid
        if g_in != dg:
            pt_pool = F.adaptive_avg_pool2d(pt_2d, (dg, dg))
            pm_pool = (F.adaptive_avg_pool2d(pm.unsqueeze(1), (dg, dg)).squeeze(1) > 0.25).float()
        else:
            pt_pool = pt_2d
            pm_pool = pm
        z_det = self.detail_proj(pt_pool.flatten(2).transpose(1, 2))  # (B, dg*dg, detail_dim)
        z_det = F.normalize(z_det, dim=-1)
        det_mask = pm_pool.flatten(1)  # (B, dg*dg)
        return z_vol, z_det, det_mask

    def forward(
        self,
        x_resize: torch.Tensor,
        x_letterbox: torch.Tensor,
        patch_mask: torch.Tensor,
        geo_meta: torch.Tensor,
    ):
        z_series = self.encode_series(x_resize)
        if self.single_vector_only:
            return {"z_series": z_series}
        z_vol, z_detail, det_mask = self.encode_vol_and_detail(x_letterbox, patch_mask, geo_meta)
        return {
            "z_series": z_series,
            "z_vol": z_vol,
            "z_detail": z_detail,
            "det_mask": det_mask,
        }


def maxsim_score_matrix(
    q_det: torch.Tensor,
    q_mask: torch.Tensor,
    g_det: torch.Tensor,
    g_mask: torch.Tensor,
) -> torch.Tensor:
    """Differentiable ColBERT-style MaxSim similarity between queries and gallery.
    Args:
        q_det: (Nq, P, D) L2-normalized
        q_mask: (Nq, P) float in {0,1}
        g_det: (Ng, P, D) L2-normalized
        g_mask: (Ng, P) float in {0,1}
    Returns: (Nq, Ng) similarity matrix in [-1, 1]
    """
    # (Nq, Ng, Pq, Pg) via einsum
    sim = torch.einsum("qpd,gkd->qgpk", q_det, g_det)
    # Mask out invalid gallery pad tokens
    g_invalid = (g_mask <= 0.5).unsqueeze(0).unsqueeze(2)  # (1, Ng, 1, Pg)
    sim = sim.masked_fill(g_invalid, -1e4)
    max_over_g = sim.max(dim=-1).values  # (Nq, Ng, Pq)
    qm = q_mask.unsqueeze(1)  # (Nq, 1, Pq)
    denom = qm.sum(dim=-1).clamp(min=1.0)
    return (max_over_g * qm).sum(dim=-1) / denom


def supcon_loss(
    emb: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.08,
    ignore_pair_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Supervised Contrastive Loss with optional ignore_pair_mask (B, B) boolean.
    Pairs where ignore_pair_mask[i, j] == True are excluded from the denominator
    (used for Anti-Poisoning Routing so Type-MicroText/Flavor siblings do NOT push apart in z_vol!).
    """
    B = emb.size(0)
    device = emb.device
    sim = torch.matmul(emb, emb.T) / temperature
    eye = torch.eye(B, dtype=torch.bool, device=device)

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    valid_neg_mask = ~eye
    if ignore_pair_mask is not None:
        valid_neg_mask = valid_neg_mask & (~ignore_pair_mask)
    denom_mask = valid_neg_mask | pos_mask

    # Anchors that have at least 1 positive and at least 1 negative
    has_pos = pos_mask.sum(dim=1) > 0
    has_neg = (denom_mask & (~pos_mask)).sum(dim=1) > 0
    valid_anchors = has_pos & has_neg
    if valid_anchors.sum() == 0:
        return emb.sum() * 0.0

    # Log-softmax over valid denominator pairs
    sim_masked = sim.masked_fill(~denom_mask, -1e9)
    sim_max = sim_masked.max(dim=1, keepdim=True).values.detach()
    log_prob = (sim - sim_max) - torch.log(
        (torch.exp(sim - sim_max) * denom_mask.float()).sum(dim=1, keepdim=True).clamp(min=1e-9)
    )
    mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1).float()
    return -mean_log_prob_pos[valid_anchors].mean()


def decorrelation_loss(z_series: torch.Tensor, z_vol: torch.Tensor) -> torch.Tensor:
    """Cross-covariance Frobenius norm squared: ||Cov(z_series, z_vol)||_F^2."""
    B = z_series.size(0)
    if B < 2:
        return z_series.sum() * 0.0
    a = z_series - z_series.mean(dim=0, keepdim=True)
    b = z_vol - z_vol.mean(dim=0, keepdim=True)
    cov = torch.matmul(a.T, b) / float(B - 1)
    return (cov * cov).sum()


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Centered Linear CKA similarity in [0, 1] between (N, D1) and (N, D2)."""
    n = x.size(0)
    if n < 2:
        return x.sum() * 0.0
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    yc = y.float() - y.float().mean(dim=0, keepdim=True)
    hsic_xy = torch.matmul(xc.T, yc).pow(2).sum()
    hsic_xx = torch.matmul(xc.T, xc).pow(2).sum()
    hsic_yy = torch.matmul(yc.T, yc).pow(2).sum()
    return hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + 1e-8)


def patch_detail_infonce(sim_mat: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """SupCon-style InfoNCE on the pairwise MaxSim matrix (B, B)."""
    B = sim_mat.size(0)
    device = sim_mat.device
    eye = torch.eye(B, dtype=torch.bool, device=device)
    logits = sim_mat / temperature
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    denom_mask = ~eye
    has_pos = pos_mask.sum(dim=1) > 0
    if has_pos.sum() == 0:
        return sim_mat.sum() * 0.0
    logits_m = logits.masked_fill(~denom_mask, -1e9)
    lmax = logits_m.max(dim=1, keepdim=True).values.detach()
    log_prob = (logits - lmax) - torch.log(
        (torch.exp(logits - lmax) * denom_mask.float()).sum(dim=1, keepdim=True).clamp(min=1e-9)
    )
    loss_i = -(log_prob * pos_mask.float()).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1).float()
    return loss_i[has_pos].mean()
