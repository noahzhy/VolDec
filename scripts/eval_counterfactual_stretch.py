"""Reviewer Defense #2: Counterfactual Anisotropic Stretch Test.

Applies horizontal anisotropic stretches of {-20%, -10%, 0%, +10%, +20%} to
val_crops queries (keeping visual texture identical while distorting aspect ratio).
Measures cosine similarity drop to the true catalog image AND R@1 drop for:
  - VolDec z_vol (Letterbox + AR-aware FiLM + Strip Pooling)
  - VolDec z_series (standard square Resize)
  - Forced-Resize Ablation B3' z_vol (square Resize, no AR meta)
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voldec.data.transforms import apply_anisotropic_stretch, letterbox_with_meta, make_normalize, tight_crop_catalog
from voldec.models.voldec_net import VolDecNet


class StretchDataset(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, force_resize_vol=False):
        self.records = records
        self.size = size
        self.patch_size = patch_size
        self.stretch = stretch
        self.force_resize_vol = force_resize_vol
        self.norm = make_normalize()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        if self.stretch != 0.0 and not r.get("is_catalog", False):
            img = apply_anisotropic_stretch(img, self.stretch)
        x_ser = self.norm(img.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize_vol:
            im_v = tight_crop_catalog(img) if r.get("is_catalog", False) else img
            canvas = im_v.resize((self.size, self.size), Image.BICUBIC)
            grid = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((grid, grid), dtype=np.float32)
        else:
            canvas, gm, pm = letterbox_with_meta(
                img, size=self.size, patch_size=self.patch_size, tight_white=bool(r.get("is_catalog", False))
            )
        x_vol = self.norm(canvas)
        return x_ser, x_vol, torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode(model, records, device, stretch=0.0, force_resize_vol=False, size=384, batch_size=32):
    ds = StretchDataset(records, size=size, patch_size=model.patch_size, stretch=stretch, force_resize_vol=force_resize_vol)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    zs, zv = [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        xs, xv, pm, gm = xs.to(device), xv.to(device), pm.to(device), gm.to(device)
        with torch.cuda.amp.autocast(dtype=amp):
            out = model(xs, xv, pm, gm)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zs, 0), np.concatenate(zv, 0)


def load_model(ckpt_path: Path, backbone: str, device, force_resize_vol: bool):
    model = VolDecNet(backbone_name=backbone, unfreeze_last_n=2, use_ar_meta=not force_resize_vol).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--voldec-ckpt", type=Path, required=True)
    ap.add_argument("--resize-ckpt", type=Path, required=True)
    ap.add_argument("--backbone", default="/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-queries", type=int, default=400)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp100"
    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))

    # Focus on Volume-Confused + balanced sample of val crops
    va_vol = [r for r in va if r["slice"] == "volume"]
    va_other = [r for r in va if r["slice"] != "volume"][: max(0, args.max_queries - len(va_vol))]
    chosen_va = va_vol[: args.max_queries] + va_other

    gallery_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    sku_to_gidx = {s["sku_id"]: i for i, s in enumerate(skus)}
    query_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in chosen_va]
    gt_idx = np.array([sku_to_gidx[r["sku_id"]] for r in query_recs])

    factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    results = {"factors": factors, "n_queries": len(chosen_va), "n_volume_queries": sum(1 for r in chosen_va if r["slice"] == "volume")}

    for name, ckpt, fr in [
        ("voldec", args.voldec_ckpt, False),
        ("forced_resize_b3p", args.resize_ckpt, True),
    ]:
        print(f"Testing {name} ({ckpt}) ...")
        model = load_model(ckpt, args.backbone, device, force_resize_vol=fr)
        gs, gv = encode(model, gallery_recs, device, stretch=0.0, force_resize_vol=fr)
        entry = {"z_vol_pos_sim": [], "z_vol_r1": [], "z_series_pos_sim": [], "z_series_r1": []}
        for f in factors:
            qs, qv = encode(model, query_recs, device, stretch=f, force_resize_vol=fr)
            sv = qv @ gv.T
            ss = qs @ gs.T
            pos_v = sv[np.arange(len(gt_idx)), gt_idx]
            pos_s = ss[np.arange(len(gt_idx)), gt_idx]
            r1_v = float(np.mean(np.argmax(sv, axis=1) == gt_idx)) * 100.0
            r1_s = float(np.mean(np.argmax(ss, axis=1) == gt_idx)) * 100.0
            entry["z_vol_pos_sim"].append(round(float(pos_v.mean()), 4))
            entry["z_vol_r1"].append(round(r1_v, 2))
            entry["z_series_pos_sim"].append(round(float(pos_s.mean()), 4))
            entry["z_series_r1"].append(round(r1_s, 2))
            print(f"  stretch={f:+.2f} | z_vol sim={pos_v.mean():.4f} R@1={r1_v:.2f}% | z_ser sim={pos_s.mean():.4f} R@1={r1_s:.2f}%")
        # Relative drops vs stretch=0.0
        zero_idx = factors.index(0.0)
        entry["z_vol_sim_drop_pm10"] = round(entry["z_vol_pos_sim"][zero_idx] - 0.5 * (entry["z_vol_pos_sim"][1] + entry["z_vol_pos_sim"][3]), 4)
        entry["z_vol_r1_drop_pm10"] = round(entry["z_vol_r1"][zero_idx] - 0.5 * (entry["z_vol_r1"][1] + entry["z_vol_r1"][3]), 2)
        entry["z_vol_r1_drop_pm20"] = round(entry["z_vol_r1"][zero_idx] - 0.5 * (entry["z_vol_r1"][0] + entry["z_vol_r1"][4]), 2)
        results[name] = entry
        del model
        torch.cuda.empty_cache()

    out_json = args.root / "results" / "metrics" / "counterfactual_stretch.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    xs = [int(round(f * 100)) for f in factors]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, ylabel, title in [
        (axes[0], "pos_sim", "Mean Positive Cosine Sim", "Positive Similarity Under Anisotropic Stretch"),
        (axes[1], "r1", "Retrieval R@1 (%)", "R@1 Under Anisotropic Stretch"),
    ]:
        ax.plot(xs, results["voldec"][f"z_vol_{metric}"], "o-", lw=2.4, color="#d62728", label="VolDec $z_{vol}$ (Letterbox+AR)")
        ax.plot(xs, results["voldec"][f"z_series_{metric}"], "s--", lw=1.8, color="#1f77b4", label="VolDec $z_{series}$ (Resize)")
        ax.plot(xs, results["forced_resize_b3p"][f"z_vol_{metric}"], "^:", lw=2.0, color="#7f7f7f", label="Forced-Resize B3' $z_{vol}$")
        ax.axvline(0, color="#bbbbbb", ls="--", lw=1)
        ax.set_xlabel("Horizontal Width Stretch (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    out_fig = args.root / "results" / "figures" / "counterfactual_stretch.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=180)
    print(f"Saved counterfactual stretch plot to {out_fig}")


if __name__ == "__main__":
    main()
