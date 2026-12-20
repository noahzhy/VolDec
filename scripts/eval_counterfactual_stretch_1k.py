"""1K Counterfactual Anisotropic Stretch Test comparing VolDec-v2 (LoRA + Color-Dropout Pure Geometry)
vs B3' Forced-Resize ablation on 600 Volume-Confused val queries.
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
from voldec.models.voldec_v2 import VolDecNetV2


class StretchDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, force_resize=False):
        self.records, self.size, self.patch_size, self.stretch, self.force_resize = records, size, patch_size, stretch, force_resize
        self.norm = make_normalize()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        if self.stretch != 0.0 and not r.get("is_catalog", False):
            img = apply_anisotropic_stretch(img, self.stretch)
        xs = self.norm(img.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize:
            iv = tight_crop_catalog(img) if r.get("is_catalog", False) else img
            cv = iv.resize((self.size, self.size), Image.BICUBIC)
            g = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((g, g), dtype=np.float32)
        else:
            cv, gm, pm = letterbox_with_meta(img, size=self.size, patch_size=self.patch_size, tight_white=bool(r.get("is_catalog", False)))
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode(model, recs, device, stretch=0.0, force_resize=False):
    ds = StretchDS(recs, 384, model.patch_size, stretch, force_resize)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv = [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zs, 0), np.concatenate(zv, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--voldec-ckpt", type=Path, required=True)
    ap.add_argument("--resize-ckpt", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-queries", type=int, default=600)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    va_vol = [r for r in va if r["slice"] == "volume"][: args.max_queries]

    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs])

    factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    results = {"factors": factors, "n_queries": len(q_recs)}
    bb = str(args.root / "models" / "Cat2Real-DINOv3-384")

    for name, ckpt_p, fr in [("voldec_v2", args.voldec_ckpt, False), ("b3p_forced_resize", args.resize_ckpt, True)]:
        print(f"Stretch test: {name} ({ckpt_p})")
        model = VolDecNetV2(backbone_name=bb, use_ar_meta=not fr).to(device)
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        gs, gv = encode(model, g_recs, device, 0.0, fr)
        ent = {"z_vol_pos_sim": [], "z_vol_r1": [], "z_series_pos_sim": [], "z_series_r1": []}
        for fc in factors:
            qs, qv = encode(model, q_recs, device, fc, fr)
            sv, ss = qv @ gv.T, qs @ gs.T
            pv = float(sv[np.arange(len(gt)), gt].mean())
            ps = float(ss[np.arange(len(gt)), gt].mean())
            rv = float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0
            rs = float(np.mean(np.argmax(ss, axis=1) == gt)) * 100.0
            ent["z_vol_pos_sim"].append(round(pv, 4))
            ent["z_vol_r1"].append(round(rv, 2))
            ent["z_series_pos_sim"].append(round(ps, 4))
            ent["z_series_r1"].append(round(rs, 2))
            print(f"  stretch={fc:+.2f} | z_vol sim={pv:.4f} R@1={rv:.2f}% | z_ser sim={ps:.4f} R@1={rs:.2f}%")
        ent["z_vol_drop_m20"] = round(ent["z_vol_pos_sim"][2] - ent["z_vol_pos_sim"][0], 4)
        ent["z_vol_drop_p20"] = round(ent["z_vol_pos_sim"][2] - ent["z_vol_pos_sim"][4], 4)
        ent["z_vol_r1_drop_m20"] = round(ent["z_vol_r1"][2] - ent["z_vol_r1"][0], 2)
        results[name] = ent
        del model
        torch.cuda.empty_cache()

    out_json = args.root / "results" / "1k" / "metrics" / "counterfactual_stretch_1k.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    xs = [int(round(f * 100)) for f in factors]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, met, yl, tl in [
        (ax1, "pos_sim", "Mean Positive Cosine Sim", "1K Positive Sim Under Anisotropic Stretch"),
        (ax2, "r1", "Volume Retrieval R@1 (%)", "1K Volume R@1 Under Anisotropic Stretch"),
    ]:
        ax.plot(xs, results["voldec_v2"][f"z_vol_{met}"], "o-", lw=2.4, color="#d62728", label="VolDec-v2 $z_{vol}$ (Letterbox+GrayDrop+AR)")
        ax.plot(xs, results["voldec_v2"][f"z_series_{met}"], "s--", lw=1.8, color="#1f77b4", label="VolDec-v2 $z_{series}$ (Resize)")
        ax.plot(xs, results["b3p_forced_resize"][f"z_vol_{met}"], "^:", lw=2.0, color="#7f7f7f", label="Forced-Resize B3' $z_{vol}$")
        ax.axvline(0, color="#bbbbbb", ls="--", lw=1)
        ax.set_xlabel("Horizontal Width Stretch (%)")
        ax.set_ylabel(yl)
        ax.set_title(tl)
        ax.set_xticks(xs)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.0)
    plt.tight_layout()
    out_fig = args.root / "results" / "1k" / "figures" / "counterfactual_stretch_1k.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=180)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
