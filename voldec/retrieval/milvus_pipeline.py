"""Milvus Schema & Two-Stage Collision-Gated HNSW Retrieval Pipeline for VolDec-V4.

Implements:
1. build_milvus_voldec_schema(): exact single-collection multi-vector Milvus schema:
     - sku_id   (VARCHAR, primary key)
     - z_series (FLOAT_VECTOR, dim=768, HNSW index)
     - z_vol    (FLOAT_VECTOR, dim=256, payload)
     - z_detail (ARRAY<FLOAT_VECTOR>, dim=128, max_capacity=64, payload)
2. MilvusVolDecIndex: production pymilvus client wrapper (lazy import).
3. LocalHNSWVolDecIndex: faithful local mirror using faiss.IndexHNSWFlat(768, 16, IP)
   + in-memory z_vol / z_detail payload table + exact V4 collision-gated reranker,
   supporting both CPU FP32 and GPU FP16 Stage-2 MaxSim benchmarking.
"""

import time
import numpy as np
import torch


def build_milvus_voldec_schema(collection_name: str = "voldec_v4_catalog", max_detail_tokens: int = 64):
    """Build exact Milvus CollectionSchema for VolDec-V4 single-collection retrieval."""
    from pymilvus import CollectionSchema, DataType, FieldSchema

    sku_id = FieldSchema(name="sku_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64)
    z_series = FieldSchema(name="z_series", dtype=DataType.FLOAT_VECTOR, dim=768)
    z_vol = FieldSchema(name="z_vol", dtype=DataType.FLOAT_VECTOR, dim=256)
    z_detail = FieldSchema(
        name="z_detail",
        dtype=DataType.ARRAY,
        element_type=DataType.FLOAT_VECTOR,
        dim=128,
        max_capacity=max_detail_tokens,
    )
    return CollectionSchema(
        fields=[sku_id, z_series, z_vol, z_detail],
        description="VolDec-V4 decoupled 3-branch catalog (z_series HNSW + z_vol/z_detail payload)",
    )


def build_milvus_hnsw_params(m: int = 16, ef_construction: int = 200, ef_search: int = 64):
    return {
        "index_params": {
            "index_type": "HNSW",
            "metric_type": "IP",
            "params": {"M": m, "efConstruction": ef_construction},
        },
        "search_params": {"metric_type": "IP", "params": {"ef": ef_search}},
    }


class MilvusVolDecIndex:
    """Production Milvus wrapper for VolDec-V4 two-stage collision-gated retrieval."""

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection_name: str = "voldec_v4_catalog",
        hnsw_m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
    ):
        from pymilvus import Collection, connections

        self.collection_name = collection_name
        self.hnsw_cfg = build_milvus_hnsw_params(hnsw_m, ef_construction, ef_search)
        connections.connect(alias="default", uri=uri)
        self.collection: Collection | None = None

    def create_collection(self, drop_if_exists: bool = False):
        from pymilvus import Collection, utility

        if drop_if_exists and utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
        schema = build_milvus_voldec_schema(self.collection_name)
        self.collection = Collection(name=self.collection_name, schema=schema)
        self.collection.create_index("z_series", self.hnsw_cfg["index_params"])
        self.collection.load()
        return self.collection

    def insert(self, sku_ids: list[str], z_series: np.ndarray, z_vol: np.ndarray, z_detail: np.ndarray):
        assert self.collection is not None, "Call create_collection() first"
        data = [
            list(sku_ids),
            z_series.astype(np.float32).tolist(),
            z_vol.astype(np.float32).tolist(),
            z_detail.astype(np.float32).tolist(),
        ]
        self.collection.insert(data)
        self.collection.flush()

    def search_two_stage(
        self,
        q_series: np.ndarray,
        q_vol: np.ndarray,
        q_detail: np.ndarray,
        q_det_mask: np.ndarray,
        top_k: int = 50,
        w1: float = 0.45,
        w2: float = 0.55,
        tau: float = 0.12,
        beta: float = 0.04,
    ):
        assert self.collection is not None
        hits_all = self.collection.search(
            data=q_series.astype(np.float32).tolist(),
            anns_field="z_series",
            param=self.hnsw_cfg["search_params"],
            limit=top_k,
            output_fields=["sku_id", "z_vol", "z_detail"],
        )
        results = []
        for i, hits in enumerate(hits_all):
            cand_ids = [h.entity.get("sku_id") for h in hits]
            s_ser = np.array([float(h.score) for h in hits], dtype=np.float32)
            ds = float(s_ser[0] - s_ser[1]) if len(s_ser) > 1 else float(s_ser[0])
            eta = float(1.0 / (1.0 + np.exp(-np.clip((tau - ds) / max(beta, 1e-4), -20.0, 20.0))))
            if eta < 1e-3:
                results.append((cand_ids[0], s_ser[0], eta, cand_ids[:5]))
                continue
            g_vol = np.asarray([h.entity.get("z_vol") for h in hits], dtype=np.float32)
            g_det = np.asarray([h.entity.get("z_detail") for h in hits], dtype=np.float32)
            s_vol = g_vol @ q_vol[i].astype(np.float32)
            # MaxSim over 64 tokens
            qm = q_det_mask[i].astype(np.float32)
            sim_tok = np.einsum("pd,kqd->kpq", q_detail[i].astype(np.float32), g_det)
            s_det = (sim_tok.max(axis=-1) * qm[None, :]).sum(axis=-1) / max(1.0, qm.sum())
            score = (1.0 - eta) * s_ser + eta * (w1 * s_vol + w2 * s_det)
            order = np.argsort(-score)
            results.append((cand_ids[int(order[0])], float(score[int(order[0])]), eta, [cand_ids[int(j)] for j in order[:5]]))
        return results


class LocalHNSWVolDecIndex:
    """Faiss HNSW-768 mirror of MilvusVolDecIndex with exact Stage-2 GPU/CPU timing."""

    def __init__(self, series_dim: int = 768, hnsw_m: int = 16, ef_construction: int = 200, ef_search: int = 64):
        import faiss

        self.series_dim = series_dim
        self.index = faiss.IndexHNSWFlat(series_dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.sku_ids: list[str] = []
        self.z_vol: np.ndarray | None = None
        self.z_detail: np.ndarray | None = None
        self.det_mask: np.ndarray | None = None
        self._gpu_vol = None
        self._gpu_det = None
        self._gpu_dmask = None
        self._device = None

    def insert(
        self,
        sku_ids: list[str],
        z_series: np.ndarray,
        z_vol: np.ndarray,
        z_detail: np.ndarray,
        det_mask: np.ndarray,
        stage2_gpu_device: str | None = None,
    ):
        self.sku_ids = list(sku_ids)
        zs = np.ascontiguousarray(z_series, dtype=np.float32)
        self.index.add(zs)
        self.z_vol = np.ascontiguousarray(z_vol, dtype=np.float32)
        self.z_detail = np.ascontiguousarray(z_detail, dtype=np.float32)
        self.det_mask = np.ascontiguousarray(det_mask, dtype=np.float32)
        if stage2_gpu_device is not None and torch.cuda.is_available():
            self._device = torch.device(stage2_gpu_device)
            self._gpu_vol = torch.from_numpy(self.z_vol).to(self._device, dtype=torch.float16)
            self._gpu_det = torch.from_numpy(self.z_detail).to(self._device, dtype=torch.float16)
            self._gpu_dmask = torch.from_numpy(self.det_mask).to(self._device, dtype=torch.float16)

    def search_one(
        self,
        q_series: np.ndarray,
        q_vol: np.ndarray,
        q_detail: np.ndarray,
        q_det_mask: np.ndarray,
        top_k: int = 50,
        w1: float = 0.45,
        w2: float = 0.55,
        tau: float = 0.12,
        beta: float = 0.04,
        use_gpu_stage2: bool = False,
    ):
        k = min(top_k, len(self.sku_ids))
        t0 = time.perf_counter()
        D, I = self.index.search(np.ascontiguousarray(q_series[None, :], dtype=np.float32), k)
        t1 = time.perf_counter()

        cand_idx = I[0]
        s_ser = D[0]
        ds = float(s_ser[0] - s_ser[1]) if k > 1 else float(s_ser[0])
        eta = float(1.0 / (1.0 + np.exp(-np.clip((tau - ds) / max(beta, 1e-4), -20.0, 20.0))))

        if use_gpu_stage2 and self._gpu_det is not None:
            idx_t = torch.from_numpy(cand_idx).to(self._device, dtype=torch.long)
            qv_t = torch.from_numpy(q_vol).to(self._device, dtype=torch.float16)
            qd_t = torch.from_numpy(q_detail).to(self._device, dtype=torch.float16)
            qm_t = torch.from_numpy(q_det_mask).to(self._device, dtype=torch.float16)
            sv_t = torch.mv(self._gpu_vol[idx_t], qv_t)
            gd_t = self._gpu_det[idx_t]
            gm_t = self._gpu_dmask[idx_t]
            sim_tok = torch.einsum("pd,kqd->kpq", qd_t, gd_t)
            sim_tok = sim_tok.masked_fill((gm_t <= 0.5).unsqueeze(1), -1e4)
            sd_t = (sim_tok.max(dim=-1).values * qm_t.unsqueeze(0)).sum(dim=-1) / qm_t.sum().clamp(min=1.0)
            torch.cuda.synchronize(self._device)
            s_vol = sv_t.float().cpu().numpy()
            s_det = sd_t.float().cpu().numpy()
        else:
            gv = self.z_vol[cand_idx]
            gd = self.z_detail[cand_idx]
            gm = self.det_mask[cand_idx]
            s_vol = gv @ q_vol.astype(np.float32)
            sim_tok = np.einsum("pd,kqd->kpq", q_detail.astype(np.float32), gd)
            sim_tok = np.where(gm[:, None, :] > 0.5, sim_tok, -1e4)
            qm = q_det_mask.astype(np.float32)
            s_det = (sim_tok.max(axis=-1) * qm[None, :]).sum(axis=-1) / max(1.0, qm.sum())

        score = (1.0 - eta) * s_ser + eta * (w1 * s_vol + w2 * s_det)
        order = np.argsort(-score)
        t2 = time.perf_counter()

        return {
            "top1_id": self.sku_ids[int(cand_idx[int(order[0])])],
            "top5_ids": [self.sku_ids[int(cand_idx[int(j)])] for j in order[:5]],
            "eta": eta,
            "margin12": ds,
            "stage1_ms": (t1 - t0) * 1000.0,
            "stage2_ms": (t2 - t1) * 1000.0,
            "total_ms": (t2 - t0) * 1000.0,
        }
