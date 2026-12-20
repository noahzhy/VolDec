"""Defense Experiment 2: 0% -> 12% Top-Down Perspective Tilt Distortion Test.

Evaluates 600 Volume-Confused 1K val queries under deterministic trapezoid perspective
tilt [0%, 4%, 8%, 12%] across:
  - b3p_forced_resize       (no Letterbox / no Homography Jitter)
  - voldec_v2_nocd_diff     (Letterbox, no Homography Jitter)
  - voldec_v3_homog_diff1k  (Letterbox + Homography Jitter)
  - voldec_v4_jepa          (Pure-Vision 2D AR-RoPE + Fourier-AR + Homography Jitter + JEPA)

Reports z_vol similarity drop (< 0.011 target), z_vol R@1 degradation & % reduction vs
no-Jitter baselines, plus full gated VolDec-V4-JEPA R@1 under 0% -> 12% tilt!

Outputs:
  - results/1k/metrics/defense/perspective_distortion_v4_jepa.json
  - results/1k/figures/defense_2_perspective_distortion.png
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
from voldec.data.transforms import (
    apply_perspective_tilt,
    letterbox_with_meta,
    make_normalize,
    tight_crop_catalog,
)
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.models.voldec_v4 import VolDecNetV4
from voldec.rerank.gated_reranker import gated_rerank_v4


class TiltDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, tilt=0.0, force_resize=False, fill=(128, 128, 128)):
        self.records, self.size, self.patch_size = records, size, patch_size
        self.tilt, self.force_resize, self.fill = tilt, force_resize, fill
        self.norm = make_normalize()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["path"]).convert("RGB")
        if self.tilt > 0.0 and not r.get("is_catalog", False):
            img = apply_perspective_tilt(img, self.tilt)
        xs = self.norm(img.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize:
            iv = tight_crop_catalog(img) if r.get("is_catalog", False) else img
            cv = iv.resize((self.size, self.size), Image.BICUBIC)
            g = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((g, g), dtype=np.float32)
        else:
            cv, gm, pm = letterbox_with_meta(
                img, size=self.size, fill=self.fill, patch_size=self.patch_size,
                tight_white=bool(r.get("is_catalog", False)),
            )
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode_feats(model, recs, device, tilt=0.0, force_resize=False, fill=(128, 128, 128), need_full=False):
    ds = TiltDS(recs, 384, model.patch_size, tilt, force_resize, fill)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv, zd, dm = [], [], [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None)
        zv.append(out["z_vol"].float().cpu().numpy())
        if need_full:
            zs.append(out["z_series"].float().cpu().numpy())
            zd.append(out["z_detail"].float().cpu().numpy())
            dm.append(out["det_mask"].float().cpu().numpy())
    if need_full:
        return {
            "z_series": np.concatenate(zs, 0),
            "z_vol": np.concatenate(zv, 0),
            "z_detail": np.concatenate(zd, 0),
            "det_mask": np.concatenate(dm, 0),
        }
    return {"z_vol": np.concatenate(zv, 0)}


def maxsim_chunked(qd, qm, gd, gm, device, chunk=128):
    g_d = torch.from_numpy(gd).to(device, dtype=torch.float16)
    g_m = torch.from_numpy(gm).to(device, dtype=torch.float16)
    g_inv = (g_m <= 0.5).unsqueeze(0).unsqueeze(2)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(qd), chunk):
            q_d = torch.from_numpy(qd[i : i + chunk]).to(device, dtype=torch.float16)
            q_m = torch.from_numpy(qm[i : i + chunk]).to(device, dtype=torch.float16)
            denom = q_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            parts = []
            for j in range(0, g_d.shape[0], 250):
                sim = torch.einsum("qpd,gkd->qgpk", q_d, g_d[j : j + 250])
                sim = sim.masked_fill(g_inv[:, j : j + 250], -1e4)
                parts.append(((sim.max(dim=-1).values * q_m.unsqueeze(1)).sum(dim=-1) / denom).float().cpu().numpy())
            outs.append(np.concatenate(parts, axis=1))
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-queries", type=int, default=600)
    ap.add_argument("--primary-run", default="voldec_v4_jepa")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_dir = args.root / "data" / "mvp1000"
    ckpt_root = args.root / "results" / "1k" / "checkpoints"
    out_dir = args.root / "results" / "1k" / "metrics" / "defense"
    fig_dir = args.root / "results" / "1k" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    bb = str(args.root / "models" / "Cat2Real-DINOv3-384")

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    va_vol = [r for r in va if r["slice"] == "volume"][: args.max_queries]

    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs])

    specs = [
        ("b3p_forced_resize", "v2", ckpt_root / "b3p_1k_forced_resize" / "best.pt", True, (255, 255, 255)),
        ("voldec_v2_nocd_diff", "v2", ckpt_root / "voldec_1k_nocd_plus_diff" / "best.pt", False, (255, 255, 255)),
        ("voldec_v3_homog_diff1k", "v2", ckpt_root / "voldec_1k_v3_homog_diff1k" / "best.pt", False, (255, 255, 255)),
        (args.primary_run, "v4", ckpt_root / args.primary_run / "best.pt", False, (128, 128, 128)),
    ]
    specs = [s for s in specs if s[2].exists()]

    tilts = [0.0, 0.04, 0.08, 0.12]
    results = {"tilt_factors": tilts, "n_queries": len(q_recs), "primary_model": args.primary_run, "models": {}}

    # Load tuned reranker cfg for primary model
    pm_json = args.root / "results" / "1k" / "metrics" / "v4" / f"{args.primary_run}.json"
    p_cfg = json.loads(pm_json.read_text())["meta"]["reranker_cfg"] if pm_json.exists() else {"w1": 0.25, "w2": 0.75, "tau": 0.06, "beta": 0.06, "top_k": 50}

    for name, arch, ckpt_p, fr, fill in specs:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ck_args = ck.get("args", {})
        is_primary = (name == args.primary_run)
        if arch == "v4":
            ar_alpha = float(ck_args.get("ar_alpha", 0.10))
            lb_fill = int(ck_args.get("letterbox_fill", 128))
            fill = (lb_fill, lb_fill, lb_fill)
            print(f"=== Tilt {name} (V4, ar_alpha={ar_alpha}, fill={fill}) ===", flush=True)
            model = VolDecNetV4(backbone_name=bb, ar_alpha=ar_alpha, use_ar_meta=True).to(device)
        else:
            gs_val = float(ck_args.get("geo_res_scale", 0.25 if "v3" in name else 0.65))
            print(f"=== Tilt {name} (V2/V3, fr={fr}, geo_res_scale={gs_val}) ===", flush=True)
            model = VolDecNetV2(backbone_name=bb, use_ar_meta=not fr, geo_res_scale=gs_val).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()

        gf = encode_feats(model, g_recs, device, 0.0, fr, fill, need_full=is_primary)
        ent = {"tilt_sim": [], "tilt_r1": []}
        if is_primary:
            ent["gated_r1"] = []
        for t in tilts:
            qf = encode_feats(model, q_recs, device, t, fr, fill, need_full=is_primary)
            sv = qf["z_vol"] @ gf["z_vol"].T
            pv = float(sv[np.arange(len(gt)), gt].mean())
            rv = float(np.mean(np.argmax(sv, axis=1) == gt)) * 100.0
            ent["tilt_sim"].append(round(pv, 4))
            ent["tilt_r1"].append(round(rv, 2))
            extra_s = ""
            if is_primary:
                ss = qf["z_series"] @ gf["z_series"].T
                sd = maxsim_chunked(qf["z_detail"], qf["det_mask"], gf["z_detail"], gf["det_mask"], device)
                fin, _ = gated_rerank_v4(ss, sv, sd, top_k=p_cfg["top_k"], w1=p_cfg["w1"], w2=p_cfg["w2"], tau=p_cfg["tau"], beta=p_cfg["beta"])
                rg = float(np.mean(np.argmax(fin, axis=1) == gt)) * 100.0
                ent["gated_r1"].append(round(rg, 2))
                extra_s = f" | gated_R@1={rg:.2f}%"
            print(f"  tilt={t:.2f} | z_vol sim={pv:.4f} R@1={rv:.2f}%{extra_s}", flush=True)

        ent["tilt_sim_drop_12"] = round(ent["tilt_sim"][0] - ent["tilt_sim"][-1], 4)
        ent["tilt_r1_drop_12"] = round(ent["tilt_r1"][0] - ent["tilt_r1"][-1], 2)
        if is_primary:
            ent["gated_r1_drop_12"] = round(ent["gated_r1"][0] - ent["gated_r1"][-1], 2)
        results["models"][name] = ent
        del model
        torch.cuda.empty_cache()

    if "b3p_forced_resize" in results["models"] and "voldec_v2_nocd_diff" in results["models"]:
        b_sim = results["models"]["b3p_forced_resize"]["tilt_sim_drop_12"]
        b_r1 = results["models"]["b3p_forced_resize"]["tilt_r1_drop_12"]
        v2_sim = results["models"]["voldec_v2_nocd_diff"]["tilt_sim_drop_12"]
        v2_r1 = results["models"]["voldec_v2_nocd_diff"]["tilt_r1_drop_12"]
        for name, d in results["models"].items():
            d["sim_drop_reduction_vs_b3p_pct"] = round(100.0 * (b_sim - d["tilt_sim_drop_12"]) / max(b_sim, 1e-6), 1)
            d["r1_drop_reduction_vs_b3p_pct"] = round(100.0 * (b_r1 - d["tilt_r1_drop_12"]) / max(b_r1, 1e-6), 1)
            d["r1_drop_reduction_vs_v2_pct"] = round(100.0 * (v2_r1 - d["tilt_r1_drop_12"]) / max(v2_r1, 1e-6), 1)
            d["sim_drop_reduction_vs_v2_pct"] = round(100.0 * (v2_sim - d["tilt_sim_drop_12"]) / max(v2_sim, 1e-6), 1)

    out_json = out_dir / "perspective_distortion_v4_jepa.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")

    # 2-panel plot
    xs = [int(round(t * 100)) for t in tilts]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    palette = {
        "b3p_forced_resize": ("#7f7f7f", "^:", "B3' Forced-Resize (no Jitter)"),
        "voldec_v2_nocd_diff": ("#1f77b4", "s--", "VolDec-v2 Letterbox (no Jitter)"),
        "voldec_v3_homog_diff1k": ("#ff7f0e", "D-.", "VolDec-v3 Homog Jitter"),
        args.primary_run: ("#d62728", "o-", "VolDec-V4-JEPA (RoPE+Homog)"),
    }
    for name, d in results["models"].items():
        col, sty, lbl = palette[name]
        ax1.plot(xs, [v - d["tilt_sim"][0] for v in d["tilt_sim"]], sty, color=col, lw=2.3,
                 label=f"{lbl} (Δ12%={-d['tilt_sim_drop_12']:.4f})")
        ax2.plot(xs, d["tilt_r1"], sty, color=col, lw=2.2,
                 label=f"{lbl} $z_{{vol}}$ (Δ12%={-d['tilt_r1_drop_12']:.2f} pp)")
    if args.primary_run in results["models"] and "gated_r1" in results["models"][args.primary_run]:
        dp = results["models"][args.primary_run]
        ax2.plot(xs, dp["gated_r1"], "P-", color="#2ca02c", lw=2.2,
                 label=f"VolDec-V4-JEPA Gated (Δ12%={-dp['gated_r1_drop_12']:.2f} pp)")

    ax1.set_title("Perspective Tilt (0%→12%): Relative $z_{vol}$ Sim Drop\n(↑ closer to 0 = stronger perspective invariance)", pad=46)
    ax1.set_xlabel("Top-Down Perspective Tilt (%)")
    ax1.set_ylabel("Δ Positive Cosine Sim vs 0% Tilt")
    ax1.set_xticks(xs)
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.0, frameon=False)

    ax2.set_title("Perspective Tilt (0%→12%): Volume R@1 (%) Degradation\n(n=600 Real Queries vs 1,000 Catalog)", pad=54)
    ax2.set_xlabel("Top-Down Perspective Tilt (%)")
    ax2.set_ylabel("Volume Retrieval R@1 (%)")
    ax2.set_xticks(xs)
    ax2.grid(alpha=0.28)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.0, frameon=False)

    plt.tight_layout()
    out_fig = fig_dir / "defense_2_perspective_distortion.png"
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
