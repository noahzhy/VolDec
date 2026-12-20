"""Training-ONLY SigLIP 2 Text Auxiliary Supervision for VolDec-V4.

CRITICAL DEPLOYMENT GUARANTEE:
  This module is mounted ONLY during training and is COMPLETELY unloaded / absent
  from VolDecNetV4 checkpoints at inference time -> ZERO text latency at deployment!

Computes Pairwise Sigmoid Loss (SigLIP-style) between visual fine/series embeddings
and cached frozen SigLIP 2 text embeddings of SKU metadata prompts (including exact
volume/count specs like '32 ct', '18 fl oz', '350ml' and flavor words).
Negative pairs sharing the same twin cluster receive hard-twin upweighting (3.0x).
"""

import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Siglip2TextModel, SiglipTextModel

_SPEC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:fl\s*oz|oz|ml|l|ct|count|pk|pack|g|kg|lb)\b",
    flags=re.IGNORECASE,
)


def build_sku_text_prompt(sku_name: str) -> str:
    """Lowercase SKU title and prepend extracted exact volume/count spec tokens."""
    clean = re.sub(r"\s+", " ", (sku_name or "").strip().lower())
    specs = [re.sub(r"\s+", "", m.group(0).lower()) for m in _SPEC_RE.finditer(clean)]
    # Deduplicate while preserving order
    uniq_specs = list(dict.fromkeys(specs))
    if uniq_specs:
        return f"spec {' '.join(uniq_specs)} | {clean}"
    return clean


class SigLIP2TextAuxiliary(nn.Module):
    """Cached SigLIP 2 text embeddings + trainable pairwise sigmoid projection heads."""

    def __init__(
        self,
        model_dir: str,
        sku_prompts: list[str],
        device: torch.device | str = "cpu",
        series_dim: int = 768,
        vol_dim: int = 256,
        detail_dim: int = 128,
        twin_weight: float = 3.0,
        text_dim: int = 768,
        batch_size: int = 128,
        direct_series_align: bool = False,
    ):
        super().__init__()
        self.model_dir = str(model_dir)
        self.twin_weight = float(twin_weight)
        self.text_dim = text_dim
        self.direct_series_align = bool(direct_series_align)

        # Encode all SKU prompts once with frozen SigLIP 2 text encoder, then free VRAM!
        text_embs = self.encode_texts(sku_prompts, model_dir=self.model_dir, device=device, batch_size=batch_size)
        self.text_dim = text_embs.shape[1]
        self.register_buffer("sku_text_emb", text_embs.cpu(), persistent=True)

        # Trainable training-only projection heads
        self.fine_proj = nn.Sequential(
            nn.LayerNorm(vol_dim + detail_dim),
            nn.Linear(vol_dim + detail_dim, 512),
            nn.GELU(),
            nn.Linear(512, self.text_dim),
        )
        self.series_proj = nn.Sequential(
            nn.LayerNorm(series_dim),
            nn.Linear(series_dim, self.text_dim),
        )
        if self.direct_series_align and series_dim == self.text_dim:
            nn.init.zeros_(self.series_proj[-1].weight)
            nn.init.zeros_(self.series_proj[-1].bias)
        # Learnable SigLIP temperature & bias
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))

    @staticmethod
    @torch.inference_mode()
    def encode_texts(
        texts: list[str],
        model_dir: str,
        device: torch.device | str = "cpu",
        batch_size: int = 128,
        max_length: int = 64,
    ) -> torch.Tensor:
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        try:
            tm = SiglipTextModel.from_pretrained(str(model_dir), local_files_only=True)
        except Exception:
            tm = Siglip2TextModel.from_pretrained(str(model_dir), local_files_only=True)
        tm = tm.to(device).eval()
        outs = []
        for i in range(0, len(texts), batch_size):
            chunk = [t.lower() for t in texts[i : i + batch_size]]
            inp = tok(chunk, padding="max_length", max_length=max_length, truncation=True, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            emb = tm(**inp).pooler_output.float()
            emb = F.normalize(emb, dim=-1)
            outs.append(emb.cpu())
        del tm, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return torch.cat(outs, dim=0)

    def _pairwise_sigmoid_loss(
        self,
        vis_emb: torch.Tensor,
        txt_emb: torch.Tensor,
        y_vis: torch.Tensor,
        y_txt: torch.Tensor,
        c_vis: torch.Tensor,
        c_txt: torch.Tensor,
    ) -> torch.Tensor:
        """Exact SigLIP pairwise sigmoid loss with hard-twin negative upweighting."""
        scale = torch.exp(self.log_scale.clamp(math.log(2.0), math.log(50.0)))
        logits = scale * (vis_emb @ txt_emb.T) + self.bias  # (B, U)
        same_sku = y_vis.unsqueeze(1) == y_txt.unsqueeze(0)
        targets = torch.where(same_sku, 1.0, -1.0)
        same_cluster = c_vis.unsqueeze(1) == c_txt.unsqueeze(0)
        hard_neg = same_cluster & (~same_sku)
        weights = torch.where(hard_neg, self.twin_weight, 1.0)
        # Positive-negative balanced normalization so positives aren't drowned by ~30 negatives
        loss_mat = F.softplus(-targets * logits) * weights
        pos_mask = same_sku.float()
        neg_mask = (~same_sku).float()
        pos_loss = (loss_mat * pos_mask).sum() / pos_mask.sum().clamp(min=1.0)
        neg_loss = (loss_mat * neg_mask * weights).sum() / (neg_mask * weights).sum().clamp(min=1.0)
        return 0.5 * (pos_loss + neg_loss)

    def forward(
        self,
        z_series: torch.Tensor,
        z_vol: torch.Tensor,
        z_detail: torch.Tensor,
        det_mask: torch.Tensor,
        sku_labels: torch.Tensor,
        cluster_labels: torch.Tensor,
    ) -> torch.Tensor:
        device = z_series.device
        # Masked mean pooling over valid 8x8 detail patch tokens
        m = det_mask.unsqueeze(-1).float()
        d_mean = (z_detail.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        v_fine = F.normalize(self.fine_proj(torch.cat([z_vol.float(), d_mean], dim=-1)).float(), dim=-1)
        if self.direct_series_align and z_series.shape[-1] == self.text_dim:
            v_ser = F.normalize(z_series.float() + self.series_proj(z_series.float()).float(), dim=-1)
        else:
            v_ser = F.normalize(self.series_proj(z_series.float()).float(), dim=-1)

        # Unique SKUs inside mini-batch
        uniq_skus, first_idx = torch.unique(sku_labels, return_inverse=True)
        # Map each unique SKU to its cluster label
        uniq_clusters = torch.zeros_like(uniq_skus)
        uniq_clusters[first_idx] = cluster_labels
        txt_emb = self.sku_text_emb[uniq_skus.cpu()].to(device, dtype=torch.float32)

        l_fine = self._pairwise_sigmoid_loss(v_fine, txt_emb, sku_labels, uniq_skus, cluster_labels, uniq_clusters)
        l_ser = self._pairwise_sigmoid_loss(v_ser, txt_emb, sku_labels, uniq_skus, cluster_labels, uniq_clusters)
        return l_fine + 0.3 * l_ser
