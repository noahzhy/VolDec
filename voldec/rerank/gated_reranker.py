"""Two-Stage Collision-Gated Adaptive Reranker for VolDec.

Stage 1: Coarse ANN recall (Faiss IndexFlatIP / HNSW) using z_series.
Stage 2: Collision gate eta(q) = sigmoid((delta - (S_1 - S_k)) / tau)
         (FIXED SIGN: eta -> 1 when candidates collide, i.e. S_1 - S_k is small!)
         with sharpness confidence u(q) scaling micro-text weight w_d, and optional
         historical camera bbox diagonal scale prior s_scale.
"""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class ScalePrior:
    """Per-SKU Gaussian log-likelihood over normalized shelf bbox diagonal."""

    def __init__(self, min_std: float = 0.025):
        self.min_std = min_std
        self.params = {}

    def fit(self, sku_ids, bbox_diags):
        from collections import defaultdict
        vals = defaultdict(list)
        for sid, d in zip(sku_ids, bbox_diags):
            if d is not None and d > 0.005:
                vals[str(sid)].append(float(d))
        for sid, arr in vals.items():
            mu = float(np.mean(arr))
            std = max(self.min_std, float(np.std(arr)) if len(arr) >= 2 else self.min_std * 1.5)
            self.params[sid] = (mu, std)
        return self

    def score_matrix(self, query_diags, gallery_sku_ids):
        Nq = len(query_diags)
        Ng = len(gallery_sku_ids)
        out = np.zeros((Nq, Ng), dtype=np.float32)
        for j, sid in enumerate(gallery_sku_ids):
            sid = str(sid)
            if sid not in self.params:
                continue
            mu, std = self.params[sid]
            for i, d in enumerate(query_diags):
                if d is None or d <= 0.005:
                    continue
                z = (float(d) - mu) / std
                out[i, j] = -0.5 * z * z - np.log(std)
        # Per-query z-score normalization so lambda is well-scaled
        mean = out.mean(axis=1, keepdims=True)
        std = out.std(axis=1, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        return (out - mean) / std


def gated_rerank_scores(
    s_series: np.ndarray,
    s_vol: np.ndarray,
    s_detail: np.ndarray,
    sharpness_u: np.ndarray,
    s_scale: np.ndarray | None = None,
    top_k: int = 20,
    gate_k: int = 2,
    w_vol: float = 0.6,
    w_detail: float = 0.6,
    delta: float = 0.12,
    tau: float = 0.04,
    lam_scale: float = 0.0,
):
    """Compute final Stage-2 reranked similarity matrix over Top-K candidates.
    Non-Top-K candidates retain s_series - 10.0 so they never leap ahead of Stage-1 recall.
    """
    Nq, Ng = s_series.shape
    k = min(top_k, Ng)
    gk = min(max(1, gate_k - 1), k - 1) if k > 1 else 0

    final = s_series.copy() - 10.0
    etas = np.zeros(Nq, dtype=np.float32)

    for i in range(Nq):
        cand_idx = np.argpartition(-s_series[i], k - 1)[:k]
        cand_idx = cand_idx[np.argsort(-s_series[i, cand_idx])]
        s1 = float(s_series[i, cand_idx[0]])
        sk = float(s_series[i, cand_idx[gk]])
        margin = s1 - sk
        eta = float(sigmoid((delta - margin) / max(tau, 1e-4)))
        etas[i] = eta
        u = float(sharpness_u[i])

        # Z-score secondary branch similarities within the candidate pool for balanced fusion
        ss = s_series[i, cand_idx]
        sv = s_vol[i, cand_idx]
        sd = s_detail[i, cand_idx]
        score = ss + eta * (w_vol * sv + u * w_detail * sd)
        if s_scale is not None and lam_scale > 0.0:
            score = score + lam_scale * s_scale[i, cand_idx]
        final[i, cand_idx] = score

    return final, etas


def tune_reranker_params(
    s_series: np.ndarray,
    s_vol: np.ndarray,
    s_detail: np.ndarray,
    sharpness_u: np.ndarray,
    query_sku_ids: list,
    gallery_sku_ids: list,
    s_scale: np.ndarray | None = None,
    top_k: int = 20,
    use_scale: bool = False,
):
    """Lightweight grid search on train-dev split (NEVER val_crops!)."""
    q_arr = np.array(query_sku_ids)
    g_arr = np.array(gallery_sku_ids)

    best_score = -1.0
    best_cfg = {"w_vol": 0.6, "w_detail": 0.6, "delta": 0.12, "tau": 0.04, "lam_scale": 0.0}
    w_grid = [0.2, 0.5, 0.9, 1.3]
    d_grid = [0.06, 0.12, 0.25]
    l_grid = [0.0, 0.06, 0.12, 0.20] if (use_scale and s_scale is not None) else [0.0]

    for wv in w_grid:
        for wd in w_grid:
            for dlt in d_grid:
                for lam in l_grid:
                    fin, _ = gated_rerank_scores(
                        s_series, s_vol, s_detail, sharpness_u,
                        s_scale=s_scale if use_scale else None,
                        top_k=top_k, w_vol=wv, w_detail=wd, delta=dlt, tau=0.04, lam_scale=lam,
                    )
                    pred = g_arr[np.argmax(fin, axis=1)]
                    acc = float(np.mean(pred == q_arr))
                    if acc > best_score:
                        best_score = acc
                        best_cfg = {
                            "w_vol": wv, "w_detail": wd, "delta": dlt, "tau": 0.04, "lam_scale": lam,
                            "dev_acc": round(acc * 100.0, 2),
                        }
    return best_cfg


def gated_rerank_v4(
    s_series: np.ndarray,
    s_vol: np.ndarray,
    s_detail: np.ndarray,
    top_k: int = 50,
    w1: float = 0.45,
    w2: float = 0.55,
    tau: float = 0.12,
    beta: float = 0.04,
    s_scale: np.ndarray | None = None,
    lam_scale: float = 0.0,
):
    """VolDec-V4 Two-Stage Collision-Gated Reranker (exact spec formula).

    For each query q:
      1. Stage 1 retrieves Top-K candidates by s_series (cosine/IP).
      2. Margin: ds = s_series^(1) - s_series^(2).
      3. Collision gate: eta(q) = sigmoid((tau - ds) / beta).
      4. Final score on Top-K:
         S_final = (1 - eta) * s_series + eta * (w1 * s_vol + w2 * s_detail)
                   [+ lam_scale * s_scale if provided]
    Non-Top-K candidates keep s_series - 10.0 so Stage-1 recall boundary is respected.
    """
    Nq, Ng = s_series.shape
    k = min(top_k, Ng)
    final = s_series.astype(np.float32, copy=True) - 10.0
    etas = np.zeros(Nq, dtype=np.float32)

    for i in range(Nq):
        cand_idx = np.argpartition(-s_series[i], k - 1)[:k]
        cand_idx = cand_idx[np.argsort(-s_series[i, cand_idx])]
        s1 = float(s_series[i, cand_idx[0]])
        s2 = float(s_series[i, cand_idx[1]]) if k > 1 else s1
        ds = s1 - s2
        eta = float(sigmoid((tau - ds) / max(beta, 1e-4)))
        etas[i] = eta

        ss = s_series[i, cand_idx]
        sv = s_vol[i, cand_idx]
        sd = s_detail[i, cand_idx]
        score = (1.0 - eta) * ss + eta * (w1 * sv + w2 * sd)
        if s_scale is not None and lam_scale > 0.0:
            score = score + lam_scale * s_scale[i, cand_idx]
        final[i, cand_idx] = score

    return final, etas


def tune_reranker_params_v4(
    s_series: np.ndarray,
    s_vol: np.ndarray,
    s_detail: np.ndarray,
    query_sku_ids: list,
    gallery_sku_ids: list,
    top_k: int = 50,
    s_scale: np.ndarray | None = None,
    use_scale: bool = False,
):
    """Grid search V4 collision-gate hyperparameters ONLY on train-dev (NEVER val_crops)."""
    q_arr = np.array(query_sku_ids)
    g_arr = np.array(gallery_sku_ids)

    best_score = -1.0
    best_cfg = {"w1": 0.45, "w2": 0.55, "tau": 0.12, "beta": 0.04, "lam_scale": 0.0, "top_k": top_k}
    w_pairs = [(0.15, 0.85), (0.30, 0.70), (0.45, 0.55), (0.60, 0.40), (0.75, 0.25)]
    tau_grid = [0.06, 0.12, 0.20, 0.30]
    beta_grid = [0.03, 0.06]
    lam_grid = [0.0, 0.04, 0.08, 0.14] if (use_scale and s_scale is not None) else [0.0]

    for w1, w2 in w_pairs:
        for tau in tau_grid:
            for beta in beta_grid:
                for lam in lam_grid:
                    fin, _ = gated_rerank_v4(
                        s_series, s_vol, s_detail,
                        top_k=top_k, w1=w1, w2=w2, tau=tau, beta=beta,
                        s_scale=s_scale if use_scale else None, lam_scale=lam,
                    )
                    pred = g_arr[np.argmax(fin, axis=1)]
                    acc = float(np.mean(pred == q_arr))
                    if acc > best_score:
                        best_score = acc
                        best_cfg = {
                            "w1": w1, "w2": w2, "tau": tau, "beta": beta,
                            "lam_scale": lam, "top_k": top_k,
                            "dev_acc": round(acc * 100.0, 2),
                        }
    return best_cfg
