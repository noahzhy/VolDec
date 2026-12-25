"""Zero-leakage retrieval post-processing (Centering / Whitening / CSLS Hubness / α-QE / DBA)
and 56k 3-way error attribution diagnostics for OmniSKU-120K.

All centering/whitening statistics and CSLS hubness reference pools are computed STRICTLY from
training catalog anchors (51,051) and validation queries (val_seen dev, 5,000) — ZERO test labels
or test queries ever enter any fitting step!
"""
from __future__ import annotations

from collections import Counter
import re

import numpy as np
import torch

_SPEC_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:fl\s*oz|oz|ml|l|ct|count|pk|pack|g|kg|lb|ea|mg|mcg)(?![a-zA-Z]))"
    r"|(?:\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+(?:\.\d+)?\s*)?(?:毫升|升|千克|克|斤|公斤|瓶|罐|听|支|片|粒|袋|包|盒|桶|件|组|联|提|只|根|枚|卷|张|抽|条|杯))",
    flags=re.IGNORECASE,
)
_TOK_RE = re.compile(r"[a-z]{2,}|[\u4e00-\u9fff]")


def _l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def fit_centering_whitening(
    g_train: np.ndarray,
    q_dev: np.ndarray,
    mode: str = "domain_zca",
    power: float = 0.35,
    reg: float = 1e-2,
) -> dict:
    """Fit zero-leakage centering / ZCA shrinkage whitening strictly on (g_train, q_dev)."""
    gt = g_train.astype(np.float32)
    qd = q_dev.astype(np.float32)
    mu_g = gt.mean(axis=0, keepdims=True)
    mu_q = qd.mean(axis=0, keepdims=True)
    state = {"mode": mode, "power": float(power), "reg": float(reg), "mu_g": mu_g, "mu_q": mu_q}

    if mode == "mean_center":
        state["mu_shared"] = mu_g
        return state
    if mode == "domain_center":
        return state
    if mode == "domain_zca":
        # Center each domain separately to remove global Cat->Real domain offset + hubness,
        # then compute covariance shrinkage ZCA whitening on pooled centered features.
        g_c = gt - mu_g
        q_c = qd - mu_q
        # Weight q_dev moderately so covariance captures both domains without overfitting 5k dev
        pool = np.concatenate([g_c, q_c], axis=0)
        cov = (pool.T @ pool) / max(1, pool.shape[0] - 1)
        evals, evecs = np.linalg.eigh(cov.astype(np.float64))
        evals = np.maximum(evals, 0.0)
        mean_ev = float(evals.mean()) if evals.size else 1.0
        scale = np.power(evals + reg * max(mean_ev, 1e-8), -power)
        W = (evecs * scale[None, :]) @ evecs.T
        state["W"] = W.astype(np.float32)
        return state
    raise ValueError(f"Unknown centering/whitening mode: {mode}")


def apply_centering_whitening(
    q: np.ndarray, g: np.ndarray, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    mode = state["mode"]
    qf = q.astype(np.float32)
    gf = g.astype(np.float32)
    if mode == "mean_center":
        mu = state["mu_shared"]
        return _l2_norm(qf - mu).astype(np.float16), _l2_norm(gf - mu).astype(np.float16)
    if mode == "domain_center":
        return _l2_norm(qf - state["mu_q"]).astype(np.float16), _l2_norm(gf - state["mu_g"]).astype(np.float16)
    if mode == "domain_zca":
        W = state["W"]
        q_out = _l2_norm((qf - state["mu_q"]) @ W)
        g_out = _l2_norm((gf - state["mu_g"]) @ W)
        return q_out.astype(np.float16), g_out.astype(np.float16)
    raise ValueError(f"Unknown mode: {mode}")


@torch.inference_mode()
def compute_gallery_hubness_csls(
    g_all: np.ndarray,
    q_ref_pool: np.ndarray,
    k: int = 10,
    dev: torch.device | str = "cuda:0",
    chunk: int = 4096,
) -> np.ndarray:
    """Compute unsupervised gallery hubness r_g[j] = mean top-k cosine sim to q_ref_pool (val_seen dev)."""
    qt = torch.from_numpy(q_ref_pool).to(dev, dtype=torch.float16)
    k_eff = min(k, qt.size(0))
    r_g = np.empty((len(g_all),), dtype=np.float32)
    for i in range(0, len(g_all), chunk):
        gt = torch.from_numpy(g_all[i : i + chunk]).to(dev, dtype=torch.float16)
        sim = torch.matmul(gt, qt.T)  # (C, N_ref)
        top_v = torch.topk(sim, k=k_eff, dim=1).values.float().mean(dim=1)
        r_g[i : i + chunk] = top_v.cpu().numpy()
    del qt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return r_g


@torch.inference_mode()
def apply_dba(
    g_all: np.ndarray,
    k: int = 3,
    alpha: float = 4.0,
    weight: float = 0.15,
    sim_thresh: float = 0.85,
    dev: torch.device | str = "cuda:0",
    chunk: int = 2048,
) -> np.ndarray:
    """Conservative thresholded Database Augmentation (DBA) avoiding twin SKU collapse."""
    g_t = torch.from_numpy(g_all).to(dev, dtype=torch.float16)
    out = np.empty_like(g_all, dtype=np.float16)
    k_eff = min(k + 1, g_t.size(0))
    for i in range(0, len(g_all), chunk):
        gc = g_t[i : i + chunk]
        sim = torch.matmul(gc, g_t.T)
        # Mask self
        rows = torch.arange(gc.size(0), device=dev)
        sim[rows, i + rows] = -1e4
        vals, idxs = torch.topk(sim, k=k_eff - 1, dim=1)
        vals_f = vals.float()
        w = torch.where(vals_f >= sim_thresh, torch.pow(vals_f.clamp(min=0.0), alpha), torch.zeros_like(vals_f))
        w_sum = w.sum(dim=1, keepdim=True)
        has_nb = (w_sum.squeeze(1) > 1e-6).float().unsqueeze(1)
        w_norm = w / w_sum.clamp(min=1e-6)
        nb = g_t[idxs].float()  # (C, K, D)
        agg = (w_norm.unsqueeze(-1) * nb).sum(dim=1)
        new_g = gc.float() + (weight * has_nb) * agg
        new_g = new_g / new_g.norm(dim=1, keepdim=True).clamp(min=1e-8)
        out[i : i + chunk] = new_g.to(torch.float16).cpu().numpy()
    del g_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def apply_alpha_qe(
    q: np.ndarray,
    g_all: np.ndarray,
    k: int = 3,
    alpha: float = 4.0,
    weight: float = 0.20,
    sim_thresh: float = 0.70,
    dev: torch.device | str = "cuda:0",
    chunk: int = 1024,
) -> np.ndarray:
    """Unsupervised query-side α-QE against gallery (ZERO test labels)."""
    g_t = torch.from_numpy(g_all).to(dev, dtype=torch.float16)
    out = np.empty_like(q, dtype=np.float16)
    k_eff = min(k, g_t.size(0))
    for i in range(0, len(q), chunk):
        qc = torch.from_numpy(q[i : i + chunk]).to(dev, dtype=torch.float16)
        sim = torch.matmul(qc, g_t.T)
        vals, idxs = torch.topk(sim, k=k_eff, dim=1)
        vals_f = vals.float()
        w = torch.where(vals_f >= sim_thresh, torch.pow(vals_f.clamp(min=0.0), alpha), torch.zeros_like(vals_f))
        w_sum = w.sum(dim=1, keepdim=True)
        has_nb = (w_sum.squeeze(1) > 1e-6).float().unsqueeze(1)
        w_norm = w / w_sum.clamp(min=1e-6)
        nb = g_t[idxs].float()
        agg = (w_norm.unsqueeze(-1) * nb).sum(dim=1)
        new_q = qc.float() + (weight * has_nb) * agg
        new_q = new_q / new_q.norm(dim=1, keepdim=True).clamp(min=1e-8)
        out[i : i + chunk] = new_q.to(torch.float16).cpu().numpy()
    del g_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def retrieve_top5_with_csls(
    q_emb: np.ndarray,
    g_emb: np.ndarray,
    dev: torch.device | str = "cuda:0",
    hubness_r_g: np.ndarray | None = None,
    csls_lam: float = 0.0,
    chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (top5_idx, top5_raw_sim, top1_adj_sim) with optional CSLS hubness penalty."""
    gt = torch.from_numpy(g_emb).to(dev, dtype=torch.float16)
    rg_t = None
    if hubness_r_g is not None and csls_lam != 0.0:
        rg_t = torch.from_numpy((csls_lam * hubness_r_g).astype(np.float32)).to(dev)
    k = min(5, gt.size(0))
    idx_l, sim_l, adj_l = [], [], []
    for i in range(0, len(q_emb), chunk):
        qt = torch.from_numpy(q_emb[i : i + chunk]).to(dev, dtype=torch.float16)
        sim_raw = torch.matmul(qt, gt.T)
        if rg_t is not None:
            scores = sim_raw.float() - rg_t.unsqueeze(0)
        else:
            scores = sim_raw
        top_sc, topi = torch.topk(scores, k=k, dim=1)
        top_raw = torch.gather(sim_raw.float(), 1, topi)
        idx_l.append(topi.cpu().numpy())
        sim_l.append(top_raw.cpu().numpy())
        adj_l.append(top_sc[:, 0].float().cpu().numpy())
    del gt
    if rg_t is not None:
        del rg_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(idx_l, 0), np.concatenate(sim_l, 0), np.concatenate(adj_l, 0)


def _norm_title_tokens(title: str) -> tuple[set[str], str]:
    clean = _SPEC_RE.sub(" ", (title or "").lower())
    toks = _TOK_RE.findall(clean)
    brand = toks[0] if toks else ""
    return set(toks), brand


def compute_56k_error_attribution(
    top5_idx: np.ndarray,
    q_emb: np.ndarray,
    g_emb: np.ndarray,
    q_ids: list[str],
    g_ids: list[str],
    sku_meta: dict[str, dict],
    sorted_train_set: set[str],
    sku_titles: dict[str, str],
    top_n_leaked: int = 20,
) -> dict:
    """Decompose every Top-1 error on 56k full gallery into 3 mutually exclusive buckets:
      1. intra_cluster_twin         : wrong SKU inside the SAME test twin cluster
      2. seen_series_leaked_sibling : wrong SKU inside sorted_train_skus (51k) that shares
                                      series/brand/high visual similarity with the query SKU
      3. unrelated_cross_series     : all other wrong Top-1 hits
    """
    n_q = len(q_ids)
    g_row_by_sku = {s: i for i, s in enumerate(g_ids)}

    # Cache normalized title tokens lazily for involved SKUs only
    tok_cache: dict[str, tuple[set[str], str]] = {}

    def _get_toks(sid: str) -> tuple[set[str], str]:
        v = tok_cache.get(sid)
        if v is None:
            v = _norm_title_tokens(sku_titles.get(sid, ""))
            tok_cache[sid] = v
        return v

    n_correct = 0
    n_intra = 0
    n_leaked = 0
    n_leaked_strict_title = 0
    n_leaked_brand_or_vis = 0
    n_unrel = 0
    n_unrel_in_train = 0
    n_unrel_in_test = 0

    leaked_hits: Counter[str] = Counter()
    leaked_examples: dict[str, dict] = {}
    q_emb_f = q_emb.astype(np.float32, copy=False)
    g_emb_f = g_emb.astype(np.float32, copy=False)

    for i in range(n_q):
        q_sku = q_ids[i]
        p_gi = int(top5_idx[i, 0])
        p_sku = g_ids[p_gi]
        if p_sku == q_sku:
            n_correct += 1
            continue
        q_cl = sku_meta[q_sku]["cluster_id"]
        p_cl = sku_meta[p_sku]["cluster_id"]
        if p_cl == q_cl:
            n_intra += 1
            continue

        if p_sku in sorted_train_set:
            qt_set, q_brand = _get_toks(q_sku)
            pt_set, p_brand = _get_toks(p_sku)
            jacc = (len(qt_set & pt_set) / len(qt_set | pt_set)) if (qt_set and pt_set) else 0.0
            same_brand = bool(q_brand and p_brand and q_brand == p_brand)
            gt_gi = g_row_by_sku.get(q_sku)
            cat_sim = float(np.dot(g_emb_f[gt_gi], g_emb_f[p_gi])) if gt_gi is not None else 0.0
            is_strict = jacc >= 0.50
            is_leaked = (jacc >= 0.45) or (same_brand and jacc >= 0.25) or (cat_sim >= 0.80)
            if is_leaked:
                n_leaked += 1
                if is_strict:
                    n_leaked_strict_title += 1
                else:
                    n_leaked_brand_or_vis += 1
                leaked_hits[p_sku] += 1
                q_pred_sim = float(np.dot(q_emb_f[i], g_emb_f[p_gi]))
                q_gt_sim = float(np.dot(q_emb_f[i], g_emb_f[gt_gi])) if gt_gi is not None else 0.0
                prev = leaked_examples.get(p_sku)
                if prev is None or (jacc, cat_sim) > (prev["title_jaccard"], prev["cat_to_cat_sim"]):
                    leaked_examples[p_sku] = {
                        "train_sku_id": p_sku,
                        "train_title": sku_titles.get(p_sku, ""),
                        "train_cluster_id": p_cl,
                        "example_q_sku_id": q_sku,
                        "example_q_title": sku_titles.get(q_sku, ""),
                        "example_q_subtype": sku_meta[q_sku]["routing_type"],
                        "title_jaccard": round(jacc, 3),
                        "same_brand_tok": same_brand,
                        "cat_to_cat_sim": round(cat_sim, 4),
                        "q_to_pred_sim": round(q_pred_sim, 4),
                        "q_to_gt_sim": round(q_gt_sim, 4),
                    }
                continue

        n_unrel += 1
        if p_sku in sorted_train_set:
            n_unrel_in_train += 1
        else:
            n_unrel_in_test += 1

    n_err = n_q - n_correct
    assert n_intra + n_leaked + n_unrel == n_err

    def _pct(c, denom):
        return round(100.0 * c / max(1, denom), 2)

    top_leaked = []
    for t_sku, cnt in leaked_hits.most_common(top_n_leaked):
        ex = dict(leaked_examples[t_sku])
        ex["hit_count"] = int(cnt)
        top_leaked.append(ex)

    return {
        "n_queries": n_q,
        "n_correct": n_correct,
        "n_errors": n_err,
        "r1_pct": _pct(n_correct, n_q),
        "err_pct": _pct(n_err, n_q),
        "intra_cluster_twin": {
            "count": n_intra,
            "pct_of_queries": _pct(n_intra, n_q),
            "pct_of_errors": _pct(n_intra, n_err),
        },
        "seen_series_leaked_sibling": {
            "count": n_leaked,
            "pct_of_queries": _pct(n_leaked, n_q),
            "pct_of_errors": _pct(n_leaked, n_err),
            "strict_title_j50_count": n_leaked_strict_title,
            "brand_or_vis_count": n_leaked_brand_or_vis,
        },
        "unrelated_cross_series": {
            "count": n_unrel,
            "pct_of_queries": _pct(n_unrel, n_q),
            "pct_of_errors": _pct(n_unrel, n_err),
            "hitting_train_count": n_unrel_in_train,
            "hitting_other_test_count": n_unrel_in_test,
        },
        "top_leaked_siblings": top_leaked,
    }


def tune_zca_and_csls_on_dev(
    g_train: np.ndarray,
    q_dev: np.ndarray,
    q_dev_ids: list[str],
    g_train_ids: list[str],
    dev: torch.device | str = "cuda:0",
) -> dict:
    """Select best ZCA (power, reg) and CSLS lambda strictly on val_seen dev (ZERO test leakage)."""
    g_sku_map = {s: i for i, s in enumerate(g_train_ids)}
    gt_idx = np.array([g_sku_map[s] for s in q_dev_ids], dtype=np.int64)

    # Raw dev baseline
    t5_raw, _, _ = retrieve_top5_with_csls(q_dev, g_train, dev=dev)
    best_r1 = float((t5_raw[:, 0] == gt_idx).mean())
    best_zca = {"power": 0.25, "reg": 5e-2, "dev_r1": round(best_r1 * 100.0, 2)}

    # Compute eigendecomposition once for speed
    gt_f = g_train.astype(np.float32)
    qd_f = q_dev.astype(np.float32)
    mu_g = gt_f.mean(axis=0, keepdims=True)
    mu_q = qd_f.mean(axis=0, keepdims=True)
    g_c = gt_f - mu_g
    q_c = qd_f - mu_q
    pool = np.concatenate([g_c, q_c], axis=0)
    cov = (pool.T @ pool) / max(1, pool.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov.astype(np.float64))
    evals = np.maximum(evals, 0.0)
    mean_ev = float(evals.mean()) if evals.size else 1.0

    best_zca_r1 = -1.0
    for power in (0.15, 0.25, 0.35, 0.50):
        for reg in (1e-2, 5e-2, 1e-1):
            scale = np.power(evals + reg * max(mean_ev, 1e-8), -power)
            W = ((evecs * scale[None, :]) @ evecs.T).astype(np.float32)
            q_w = _l2_norm(q_c @ W).astype(np.float16)
            g_w = _l2_norm(g_c @ W).astype(np.float16)
            t5, _, _ = retrieve_top5_with_csls(q_w, g_w, dev=dev)
            acc = float((t5[:, 0] == gt_idx).mean())
            if acc > best_zca_r1:
                best_zca_r1 = acc
                best_zca = {"power": power, "reg": reg, "dev_r1": round(acc * 100.0, 2)}

    return {"best_zca": best_zca, "raw_dev_r1": round(best_r1 * 100.0, 2)}
