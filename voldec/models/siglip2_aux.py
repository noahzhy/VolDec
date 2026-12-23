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

_SPEC_RE_BILINGUAL = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:fl\s*oz|oz|ml|l|ct|count|pk|pack|g|kg|lb)(?![a-zA-Z]))"
    r"|(?:\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+(?:\.\d+)?\s*)?(?:毫升|升|千克|克|斤|公斤|瓶|罐|听|支|片|粒|袋|包|盒|桶|件|组|联|提|只|根|枚|卷|张|抽|条|杯))"
    r"|(?:\d+\s*[×x*]\s*\d+(?:\.\d+)?\s*(?:ml|g|l|oz|毫升|克|升)?)",
    flags=re.IGNORECASE,
)

_BILINGUAL_TOK_RE = re.compile(r"[a-z]+|[\u4e00-\u9fff]")


def build_dual_granularity_prompts_bilingual(sorted_skus: list[str], sku_meta: dict) -> tuple[list[str], list[str]]:
    """Build bilingual (EN + CJK) (macro_prompts, diff_prompts) per SKU.

    Separates shared cluster brand/series tokens (English words & CJK characters)
    from SKU-unique flavor/variant tokens and exact numeric/unit specs.
    """
    from collections import defaultdict
    by_cl = defaultdict(list)
    for sid in sorted_skus:
        by_cl[sku_meta[sid]["cluster_id"]].append(sid)

    cl_common = {}
    for cid, sids in by_cl.items():
        tok_sets = []
        for sid in sids:
            clean = re.sub(r"\s+", " ", (sku_meta[sid].get("sku_name") or "").strip().lower())
            no_sp = _SPEC_RE_BILINGUAL.sub(" ", clean)
            toks = set(_BILINGUAL_TOK_RE.findall(no_sp))
            tok_sets.append(toks)
        if len(tok_sets) >= 2:
            cl_common[cid] = set.intersection(*tok_sets)
        else:
            cl_common[cid] = set()

    macro_prompts, diff_prompts = [], []
    for sid in sorted_skus:
        cid = sku_meta[sid]["cluster_id"]
        raw = re.sub(r"\s+", " ", (sku_meta[sid].get("sku_name") or "").strip().lower())
        specs = list(dict.fromkeys(re.sub(r"\s+", "", m.group(0).lower()) for m in _SPEC_RE_BILINGUAL.finditer(raw)))
        no_spec = re.sub(r"\s+", " ", _SPEC_RE_BILINGUAL.sub(" ", raw)).strip()
        common = cl_common.get(cid, set())

        all_toks = _BILINGUAL_TOK_RE.findall(no_spec)
        if common:
            common_toks = [t for t in all_toks if t in common]
            other_toks = [t for t in all_toks if t not in common]
            # Preserve readable CJK adjacency without extra spaces between CJK chars
            macro_txt = _join_bilingual(common_toks + other_toks[:6])
            diff_toks = list(dict.fromkeys(other_toks))
            diff_txt_body = _join_bilingual(diff_toks[:16])
        else:
            macro_txt = no_spec or raw
            diff_txt_body = _join_bilingual(list(dict.fromkeys(all_toks))[:16])

        macro_prompts.append(macro_txt or raw)
        if specs and diff_txt_body:
            diff_prompts.append(f"spec {' '.join(specs)} | {diff_txt_body}")
        elif specs:
            diff_prompts.append(f"spec {' '.join(specs)}")
        elif diff_txt_body:
            diff_prompts.append(diff_txt_body)
        else:
            diff_prompts.append(build_sku_text_prompt(raw))
    return macro_prompts, diff_prompts


def _join_bilingual(tokens: list[str]) -> str:
    if not tokens:
        return ""
    parts = [tokens[0]]
    for tok in tokens[1:]:
        prev = parts[-1]
        both_cjk = (len(tok) == 1 and "\u4e00" <= tok <= "\u9fff") and (len(prev) >= 1 and "\u4e00" <= prev[-1] <= "\u9fff")
        if both_cjk:
            parts[-1] = prev + tok
        else:
            parts.append(tok)
    return " ".join(parts)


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


def build_dual_granularity_prompts(sorted_train_skus: list[str], sku_meta: dict) -> tuple[list[str], list[str]]:
    """Build (macro_prompts, diff_prompts) per SKU for Dual-Granularity JEPA-CLIP alignment.

    - macro_prompts: brand/series text with numeric specs stripped, common cluster words emphasized.
    - diff_prompts : differential spec/flavor phrase unique vs twin-cluster intersection.
    """
    from collections import defaultdict
    by_cl = defaultdict(list)
    for sid in sorted_train_skus:
        by_cl[sku_meta[sid]["cluster_id"]].append(sid)

    cl_common = {}
    for cid, sids in by_cl.items():
        tok_sets = []
        for sid in sids:
            clean = re.sub(r"\s+", " ", (sku_meta[sid]["sku_name"] or "").strip().lower())
            toks = set(re.findall(r"[a-z]+", _SPEC_RE.sub(" ", clean)))
            tok_sets.append(toks)
        if len(tok_sets) >= 2:
            cl_common[cid] = set.intersection(*tok_sets)
        else:
            cl_common[cid] = set()

    macro_prompts, diff_prompts = [], []
    for sid in sorted_train_skus:
        cid = sku_meta[sid]["cluster_id"]
        raw = re.sub(r"\s+", " ", (sku_meta[sid]["sku_name"] or "").strip().lower())
        specs = list(dict.fromkeys(re.sub(r"\s+", "", m.group(0).lower()) for m in _SPEC_RE.finditer(raw)))
        no_spec = re.sub(r"\s+", " ", _SPEC_RE.sub(" ", raw)).strip()
        common = cl_common.get(cid, set())

        # Macro prompt: strip numeric specs, put shared series tokens first
        ordered_words = [w for w in no_spec.split() if w.strip()]
        if common:
            macro_txt = " ".join([w for w in ordered_words if w in common] + [w for w in ordered_words if w not in common][:4])
        else:
            macro_txt = no_spec
        macro_prompts.append(macro_txt or raw)

        # Differential prompt: exact specs + tokens NOT shared across entire twin cluster
        diff_words = [w for w in re.findall(r"[a-z]+", no_spec) if w not in common]
        diff_words = list(dict.fromkeys(diff_words))
        if specs and diff_words:
            diff_prompts.append(f"spec {' '.join(specs)} | {' '.join(diff_words[:10])}")
        elif specs:
            diff_prompts.append(f"spec {' '.join(specs)}")
        elif diff_words:
            diff_prompts.append(" ".join(diff_words[:12]))
        else:
            diff_prompts.append(build_sku_text_prompt(raw))
    return macro_prompts, diff_prompts


class DualGranularitySigLIP2Aux(nn.Module):
    """Training-ONLY Dual-Granularity Text Auxiliary with HARD z_vol Isolation.

    - Macro branch : aligns z_series <-> macro_text_emb (cluster-level Pairwise Sigmoid).
    - Detail branch: 1-head attention pool + masked avg over z_detail <-> diff_text_emb
                     (SKU-level Pairwise Sigmoid with high twin hard-negative weight=4.0).
    - ZERO text gradient into vol_head or 'vol' LoRA (does NOT even accept z_vol!).
    """

    def __init__(
        self,
        model_dir: str | None = None,
        macro_prompts: list[str] | None = None,
        diff_prompts: list[str] | None = None,
        device: torch.device | str = "cpu",
        series_dim: int = 1024,
        detail_dim: int = 128,
        twin_weight: float = 4.0,
        batch_size: int = 128,
        precomputed_macro_emb: torch.Tensor | None = None,
        precomputed_diff_emb: torch.Tensor | None = None,
    ):
        super().__init__()
        self.twin_weight = float(twin_weight)
        if precomputed_macro_emb is not None and precomputed_diff_emb is not None:
            macro_emb = precomputed_macro_emb.detach().cpu()
            diff_emb = precomputed_diff_emb.detach().cpu()
        else:
            assert model_dir is not None and macro_prompts is not None and diff_prompts is not None
            macro_emb = SigLIP2TextAuxiliary.encode_texts(macro_prompts, model_dir=str(model_dir), device=device, batch_size=batch_size)
            diff_emb = SigLIP2TextAuxiliary.encode_texts(diff_prompts, model_dir=str(model_dir), device=device, batch_size=batch_size)
        self.text_dim = int(macro_emb.shape[1])
        self.register_buffer("macro_text_emb", macro_emb, persistent=True)
        self.register_buffer("diff_text_emb", diff_emb, persistent=True)

        self.series_proj = nn.Sequential(
            nn.LayerNorm(series_dim),
            nn.Linear(series_dim, self.text_dim),
        )
        if series_dim == self.text_dim:
            nn.init.zeros_(self.series_proj[-1].weight)
            nn.init.zeros_(self.series_proj[-1].bias)

        self.det_attn = nn.Linear(detail_dim, 1)
        self.detail_proj = nn.Sequential(
            nn.LayerNorm(detail_dim * 2),
            nn.Linear(detail_dim * 2, 512),
            nn.GELU(),
            nn.Linear(512, self.text_dim),
        )
        self.log_scale_s = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.bias_s = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.log_scale_d = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.bias_d = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))

    def _sigmoid_loss(self, vis, txt, pos_mask, hard_neg_mask, log_scale, bias, neg_w):
        scale = torch.exp(log_scale.clamp(math.log(2.0), math.log(50.0)))
        logits = scale * (vis @ txt.T) + bias
        targets = torch.where(pos_mask, 1.0, -1.0)
        weights = torch.where(hard_neg_mask, neg_w, 1.0)
        loss_mat = F.softplus(-targets * logits) * weights
        pf = pos_mask.float()
        nf = (~pos_mask).float()
        pos_l = (loss_mat * pf).sum() / pf.sum().clamp(min=1.0)
        neg_l = (loss_mat * nf * weights).sum() / (nf * weights).sum().clamp(min=1.0)
        return 0.5 * (pos_l + neg_l)

    def forward(
        self,
        z_series: torch.Tensor,
        z_detail: torch.Tensor,
        det_mask: torch.Tensor,
        sku_labels: torch.Tensor,
        cluster_labels: torch.Tensor,
        return_parts: bool = False,
    ):
        device = z_series.device
        uniq_skus, first_idx = torch.unique(sku_labels, return_inverse=True)
        uniq_clusters = torch.zeros_like(uniq_skus)
        uniq_clusters[first_idx] = cluster_labels
        u_idx = uniq_skus.to(self.macro_text_emb.device)

        # Macro: z_series <-> macro_text_emb (cluster-level positives)
        m_txt = self.macro_text_emb[u_idx].to(device, dtype=torch.float32)
        if z_series.shape[-1] == self.text_dim:
            v_ser = F.normalize(z_series.float() + self.series_proj(z_series.float()).float(), dim=-1)
        else:
            v_ser = F.normalize(self.series_proj(z_series.float()).float(), dim=-1)
        same_cl = cluster_labels.unsqueeze(1) == uniq_clusters.unsqueeze(0)
        l_macro = self._sigmoid_loss(v_ser, m_txt, same_cl, torch.zeros_like(same_cl), self.log_scale_s, self.bias_s, 1.0)

        # Detail: 1-head saliency attention pool + masked avg -> diff_text_emb (SKU-level, hard twins=4.0x)
        d_txt = self.diff_text_emb[u_idx].to(device, dtype=torch.float32)
        zd_f = z_detail.float()
        dm_f = det_mask.float()
        d_avg = (zd_f * dm_f.unsqueeze(-1)).sum(dim=1) / dm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        attn_logits = self.det_attn(zd_f).squeeze(-1).masked_fill(dm_f <= 0.5, -1e4)
        attn_w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        d_att = (zd_f * attn_w).sum(dim=1)
        v_det = F.normalize(self.detail_proj(torch.cat([d_avg, d_att], dim=-1)).float(), dim=-1)

        same_sku = sku_labels.unsqueeze(1) == uniq_skus.unsqueeze(0)
        hard_neg = same_cl & (~same_sku)
        l_diff = self._sigmoid_loss(v_det, d_txt, same_sku, hard_neg, self.log_scale_d, self.bias_d, self.twin_weight)

        if return_parts:
            return l_macro, l_diff
        return l_macro, l_diff
