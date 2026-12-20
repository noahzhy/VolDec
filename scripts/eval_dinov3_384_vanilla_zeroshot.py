"""Download & Zero-Shot Evaluate Vanilla Untuned DINOv3-ViT-L/16 (384x384).

Uses the publicly ungated timm checkpoint `timm/vit_large_patch16_dinov3.lvd1689m`
(architecturally identical to Cat2Real-DINOv3-384: ViT-L/16, hidden=1024, 24 layers,
4 register tokens, ZERO retail/Cat2Real fine-tuning).

Evaluates 3 input modes in one forward pass per mode, extracting BOTH:
  - CLS token (primary — matches HF DINOv3ViTModel.pooler_output / Cat2Real-DINOv3-384)
  - Avg-Patch token (secondary — matches timm default global_pool='avg')

Modes:
  - resize:         tight_white=False (matches b1_1k_cat2real_resize.json)
  - letterbox_w255: fill=(255,255,255), tight_white=is_catalog (matches b1_1k_cat2real_letterbox.json)
  - letterbox_g128: fill=(128,128,128), tight_white=is_catalog (matches zs_siglip2_384_letterbox.json)
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import requests
from huggingface_hub import HfApi, hf_hub_url
from safetensors.torch import load_file
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import letterbox_with_meta, make_normalize, tight_crop_catalog
from voldec.eval.metrics import compute_retrieval_metrics, print_metrics_summary, save_metrics

REPO_ID = "timm/vit_large_patch16_dinov3.lvd1689m"
TIMM_MODEL_NAME = "vit_large_patch16_dinov3.lvd1689m"
TARGET_FILES = ("config.json", "model.safetensors")


def download_selected_files(repo_id: str, local_dir: Path, target_files=TARGET_FILES):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    local_dir.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_ENDPOINT", endpoint)
    print(f"Checking/downloading {repo_id} {list(target_files)} -> {local_dir} (endpoint={os.environ['HF_ENDPOINT']})", flush=True)

    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    info = api.model_info(repo_id, files_metadata=True)
    size_map = {s.rfilename: s.size for s in info.siblings}

    for fname in target_files:
        if fname not in size_map:
            raise RuntimeError(f"File {fname} not found in {repo_id}: {list(size_map.keys())}")
        total_expected = size_map[fname] or 0
        dst = local_dir / fname
        if dst.exists() and total_expected and dst.stat().st_size == total_expected:
            print(f"  [skip] {fname} ({total_expected/1e6:.1f} MB)", flush=True)
            continue

        url = hf_hub_url(repo_id, fname, endpoint=os.environ["HF_ENDPOINT"])
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"  [get ] {fname} ({total_expected/1e6:.1f} MB) ...", flush=True)
        for attempt in range(1, 21):
            done = tmp.stat().st_size if tmp.exists() else 0
            if total_expected and done >= total_expected:
                break
            headers = {"Range": f"bytes={done}-"} if done > 0 else {}
            try:
                t0 = time.time()
                with requests.get(url, stream=True, allow_redirects=True, headers=headers, timeout=60) as r:
                    if r.status_code == 416:
                        break
                    r.raise_for_status()
                    mode = "ab" if (done > 0 and r.status_code == 206) else "wb"
                    if mode == "wb":
                        done = 0
                    last_log = done
                    with open(tmp, mode) as out:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                out.write(chunk)
                                done += len(chunk)
                                if total_expected > 50e6 and done - last_log >= 200 * 1024 * 1024:
                                    dt = max(1e-3, time.time() - t0)
                                    print(f"    {fname}: {done/1e6:.1f}/{total_expected/1e6:.1f} MB", flush=True)
                                    last_log = done
                if not total_expected or done >= total_expected:
                    break
            except Exception as e:
                print(f"  [retry {attempt}/20] {fname} at {done/1e6:.1f} MB: {e}", flush=True)
                time.sleep(2)
        if total_expected and (not tmp.exists() or tmp.stat().st_size != total_expected):
            got = tmp.stat().st_size if tmp.exists() else 0
            raise RuntimeError(f"Incomplete download for {fname}: {got} vs {total_expected}")
        tmp.replace(dst)
        print(f"  [done] {fname} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


class DINOv3ZSImgDS(Dataset):
    def __init__(self, records, size=384, mode="resize"):
        self.records = records
        self.size = size
        self.mode = mode
        self.norm = make_normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        im = Image.open(r["path"]).convert("RGB")
        if self.mode == "letterbox_w255":
            im, _, _ = letterbox_with_meta(
                im, size=self.size, fill=(255, 255, 255), patch_size=16,
                tight_white=bool(r.get("is_catalog", False)),
            )
        elif self.mode == "letterbox_g128":
            im, _, _ = letterbox_with_meta(
                im, size=self.size, fill=(128, 128, 128), patch_size=16,
                tight_white=bool(r.get("is_catalog", False)),
            )
        elif self.mode == "resize":
            # Matches b1_1k_cat2real_resize.json (tight_white=False)
            im = im.resize((self.size, self.size), Image.BICUBIC)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return self.norm(im)


@torch.inference_mode()
def encode_cls_and_avg(model, records, device, mode="resize", batch_size=32, num_workers=4):
    ds = DINOv3ZSImgDS(records, size=384, mode=mode)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    cls_outs, avg_outs = [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for x in dl:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp):
            feats = model.forward_features(x)  # (B, 1+4+576, 1024)
            z_cls = feats[:, 0]
            z_avg = feats[:, 5:].mean(dim=1)
        cls_outs.append(F.normalize(z_cls.float(), dim=-1).cpu().numpy())
        avg_outs.append(F.normalize(z_avg.float(), dim=-1).cpu().numpy())
    return np.concatenate(cls_outs, axis=0), np.concatenate(avg_outs, axis=0)


def load_vanilla_dinov3(local_dir: Path, device: torch.device):
    model = timm.create_model(TIMM_MODEL_NAME, pretrained=False, num_classes=0, img_size=384)
    sd = load_file(str(local_dir / "model.safetensors"), device="cpu")
    res = model.load_state_dict(sd, strict=True)
    print(f"Loaded {TIMM_MODEL_NAME} with strict=True: {res}", flush=True)
    print(
        f"  num_prefix_tokens={getattr(model, 'num_prefix_tokens', None)} "
        f"global_pool={getattr(model, 'global_pool', None)} "
        f"data_cfg={timm.data.resolve_model_data_config(model)}",
        flush=True,
    )
    model = model.to(device).eval()
    # Sanity check token layout
    with torch.inference_mode():
        f = model.forward_features(torch.randn(1, 3, 384, 384, device=device))
        assert f.shape == (1, 581, 1024), f"Unexpected forward_features shape: {tuple(f.shape)}"
        h = model.forward_head(f, pre_logits=True)
        diff = float((h - f[:, 5:].mean(dim=1)).abs().max().item())
        print(f"  Token layout OK: {tuple(f.shape)} | max_diff(forward_head, avg_patches)={diff:.2e}", flush=True)
        assert diff < 1e-5
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--model-dir", type=Path, default=Path("/datadrive/haoyu/VolDec/models/dinov3-vitl16-pretrain"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    download_selected_files(REPO_ID, args.model_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_vanilla_dinov3(args.model_dir, device)

    data_dir = args.root / "data" / "mvp1000"
    out_dir = args.root / "results" / "1k" / "metrics" / "v4_siglip2"
    stress_dir = out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    stress_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    with open(data_dir / "unseen_40_clusters.json", encoding="utf-8") as f:
        unseen_set = set(json.load(f)["unseen_clusters"])

    sku_meta = {
        s["sku_id"]: {
            "slice": s["slice"],
            "cluster_id": s["cluster_id"],
            "routing_type": s["routing_type"],
            "sku_name": s["sku_name"],
        }
        for s in skus
    }
    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va]
    g_ids = [r["sku_id"] for r in g_recs]
    q_ids = [r["sku_id"] for r in q_recs]
    unseen_idx = [i for i, r in enumerate(q_recs) if sku_meta[r["sku_id"]]["cluster_id"] in unseen_set]
    u_qids = [q_ids[i] for i in unseen_idx]
    print(f"Dataset ready: gallery={len(g_recs)}, seen_queries={len(q_recs)}, unseen40_queries={len(unseen_idx)}", flush=True)

    for mode in ("resize", "letterbox_w255", "letterbox_g128"):
        t0 = time.time()
        print(f"\n=== Vanilla DINOv3-ViT-L/16-384 ({mode}) ===", flush=True)
        g_cls, g_avg = encode_cls_and_avg(model, g_recs, device, mode=mode, batch_size=args.batch_size)
        q_cls, q_avg = encode_cls_and_avg(model, q_recs, device, mode=mode, batch_size=args.batch_size)
        dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        print(f"Encoded in {dt:.1f}s | peak_vram={peak_gb:.2f} GB", flush=True)

        for pool_name, ge, qe, suffix in (
            ("cls", g_cls, q_cls, ""),
            ("avg_patch", g_avg, q_avg, "_avg"),
        ):
            sim = qe @ ge.T
            m_all = compute_retrieval_metrics(sim, q_ids, g_ids, sku_meta)
            print_metrics_summary(f"ZS Vanilla DINOv3-L/16-384 ({mode}, {pool_name}) [Seen-1K]", m_all)
            save_metrics(
                m_all,
                out_dir / f"zs_dinov3_vanilla_384_{mode}{suffix}.json",
                extra={"backbone": REPO_ID, "mode": mode, "pool": pool_name, "img_size": 384},
            )

            m_un = compute_retrieval_metrics(sim[unseen_idx], u_qids, g_ids, sku_meta)
            print_metrics_summary(f"ZS Vanilla DINOv3-L/16-384 ({mode}, {pool_name}) [Unseen-40]", m_un)
            save_metrics(
                m_un,
                stress_dir / f"unseen1k_zs_dinov3_vanilla_384_{mode}{suffix}.json",
                extra={"backbone": REPO_ID, "mode": mode, "pool": pool_name, "img_size": 384},
            )

    print("\nALL 12 VANILLA DINOV3-384 ZERO-SHOT JSONS SAVED.", flush=True)


if __name__ == "__main__":
    main()
