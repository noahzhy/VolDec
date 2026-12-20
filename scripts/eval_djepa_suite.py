"""Evaluation & Plotting Suite for D-JEPA (Frozen Diffusion Latent Distillation) Matrix.

1. Counterfactual ±20% horizontal anisotropic stretch test (600 Volume val queries):
   Measures BOTH:
     - z_vol cosine similarity drop & sensitivity ratio vs B3' Forced-Resize
     - z_series cosine similarity stability (confirms geometric vs appearance decoupling!)
   AND 0%->12% perspective tilt robustness on z_vol.
   Saves: results/1k/metrics/v4_siglip2_djepa/counterfactual_stretch_djepa.json

2. Generates 2 clean publication figures:
     - results/1k/figures/djepa_coldstart_and_unseen.png
     - results/1k/figures/djepa_counterfactual_stretch.png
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
    apply_anisotropic_stretch,
    apply_perspective_tilt,
    letterbox_with_meta,
    make_normalize,
    tight_crop_catalog,
)
from voldec.models.voldec_v2 import VolDecNetV2
from voldec.models.voldec_v4_siglip2 import VolDecNetV4SigLIP2


class StretchTiltDS(Dataset):
    def __init__(self, records, size=384, patch_size=16, stretch=0.0, tilt=0.0, force_resize=False, fill=(128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5)):
        self.records, self.size, self.patch_size = records, size, patch_size
        self.stretch, self.tilt, self.force_resize, self.fill = stretch, tilt, force_resize, fill
        self.norm = make_normalize(mean=norm_mean, std=norm_std)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        im = Image.open(r["path"]).convert("RGB")
        if not r.get("is_catalog", False):
            if self.stretch != 0.0:
                im = apply_anisotropic_stretch(im, self.stretch)
            if self.tilt > 0.0:
                im = apply_perspective_tilt(im, self.tilt)
        xs = self.norm(im.resize((self.size, self.size), Image.BICUBIC))
        if self.force_resize:
            iv = tight_crop_catalog(im) if r.get("is_catalog", False) else im
            cv = iv.resize((self.size, self.size), Image.BICUBIC)
            g = self.size // self.patch_size
            gm = np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float32)
            pm = np.ones((g, g), dtype=np.float32)
        else:
            cv, gm, pm = letterbox_with_meta(
                im, size=self.size, fill=self.fill, patch_size=self.patch_size,
                tight_white=bool(r.get("is_catalog", False)),
            )
        return xs, self.norm(cv), torch.from_numpy(pm), torch.from_numpy(gm)


@torch.inference_mode()
def encode_zv_zs(model, recs, device, stretch=0.0, tilt=0.0, force_resize=False, fill=(128, 128, 128), norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5)):
    ds = StretchTiltDS(recs, 384, model.patch_size, stretch, tilt, force_resize, fill, norm_mean, norm_std)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True)
    zs, zv = [], []
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for xs, xv, pm, gm in dl:
        with torch.amp.autocast("cuda", dtype=amp):
            out = model(xs.to(device), xv.to(device), pm.to(device), gm.to(device), x_detail=None)
        zs.append(out["z_series"].float().cpu().numpy())
        zv.append(out["z_vol"].float().cpu().numpy())
    return np.concatenate(zs, 0), np.concatenate(zv, 0)


def run_geom(root: Path, device: torch.device, max_queries: int = 600):
    data_dir = root / "data" / "mvp1000"
    ckpt_root = root / "results" / "1k" / "checkpoints"
    out_dir = root / "results" / "1k" / "metrics" / "v4_siglip2_djepa"
    out_dir.mkdir(parents=True, exist_ok=True)
    dino_bb = str(root / "models" / "Cat2Real-DINOv3-384")
    s2l_bb = str(root / "models" / "siglip2-large-patch16-384")

    with open(data_dir / "skus.csv", encoding="utf-8") as f:
        skus = list(csv.DictReader(f))
    with open(data_dir / "val_crops.csv", encoding="utf-8") as f:
        va = list(csv.DictReader(f))
    va_vol = [r for r in va if r["slice"] == "volume"][:max_queries]

    g_recs = [{"path": s["primary_catalog_path"], "sku_id": s["sku_id"], "is_catalog": True} for s in skus]
    s2i = {s["sku_id"]: i for i, s in enumerate(skus)}
    q_recs = [{"path": r["local_path"], "sku_id": r["product_id"], "is_catalog": False} for r in va_vol]
    gt = np.array([s2i[r["sku_id"]] for r in q_recs])

    specs = [
        ("b3p_forced_resize", "v2", ckpt_root / "b3p_1k_forced_resize" / "best.pt", True, (255, 255, 255), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ("s2l_v4_full", "s2l", ckpt_root / "s2l_v4_full" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("cs1_200_s2l_A", "s2l", ckpt_root / "cs1_200_s2l_A" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("cs1_200_s2l_C", "s2l", ckpt_root / "cs1_200_s2l_C" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("cs1_200_s2l_B", "s2l", ckpt_root / "cs1_200_s2l_B" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("cs1_200_s2l_D", "s2l", ckpt_root / "cs1_200_s2l_D" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("unseen1k_s2l_v4_full", "s2l", ckpt_root / "unseen1k_s2l_v4_full" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("unseen1k_s2l_djepa", "s2l", ckpt_root / "unseen1k_s2l_djepa" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("unseen1k_s2l_diff_rgb", "s2l", ckpt_root / "unseen1k_s2l_diff_rgb" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ("unseen1k_s2l_djepa_diff_rgb", "s2l", ckpt_root / "unseen1k_s2l_djepa_diff_rgb" / "best.pt", False, (128, 128, 128), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
    specs = [s for s in specs if s[2].exists()]

    stretch_factors = [-0.20, -0.10, 0.0, 0.10, 0.20]
    tilt_factors = [0.0, 0.04, 0.08, 0.12]
    results = {"stretch_factors": stretch_factors, "tilt_factors": tilt_factors, "n_queries": len(q_recs), "models": {}}

    for name, kind, ckpt_p, fr, fill, nm, ns in specs:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        if kind == "v2":
            model = VolDecNetV2(backbone_name=dino_bb, use_ar_meta=not fr, geo_res_scale=float(ca.get("geo_res_scale", 0.65))).to(device)
        else:
            model = VolDecNetV4SigLIP2(backbone_name=s2l_bb, ar_alpha=float(ca.get("ar_alpha", 0.10)), use_ar_meta=True).to(device)
        model.load_trainable_state_dict(ck["trainable"])
        model.eval()
        print(f"=== Diagnosing {name} ({kind}) ===", flush=True)
        gs, gv = encode_zv_zs(model, g_recs, device, 0.0, 0.0, fr, fill, nm, ns)

        st_v_sim, st_s_sim, st_v_r1 = [], [], []
        self_s_sim, self_v_sim = [], []
        cached_q = []
        for sf in stretch_factors:
            qs, qv = encode_zv_zs(model, q_recs, device, sf, 0.0, fr, fill, nm, ns)
            cached_q.append((qs, qv))
            sim_v = qv @ gv.T
            sim_s = qs @ gs.T
            v_gt = float(sim_v[np.arange(len(gt)), gt].mean())
            s_gt = float(sim_s[np.arange(len(gt)), gt].mean())
            r1 = float((np.argmax(sim_v, axis=1) == gt).mean() * 100.0)
            st_v_sim.append(round(v_gt, 4))
            st_s_sim.append(round(s_gt, 4))
            st_v_r1.append(round(r1, 2))
            print(f"  stretch={sf:+.2f} | z_vol sim={v_gt:.4f} R@1={r1:.2f}% | z_series sim={s_gt:.4f}", flush=True)

        q0_s, q0_v = cached_q[2]
        for qs, qv in cached_q:
            self_s_sim.append(round(float((qs * q0_s).sum(axis=1).mean()), 4))
            self_v_sim.append(round(float((qv * q0_v).sum(axis=1).mean()), 4))
        del cached_q

        ti_v_sim, ti_v_r1 = [st_v_sim[2]], [st_v_r1[2]]
        for tf in tilt_factors[1:]:
            _, qv = encode_zv_zs(model, q_recs, device, 0.0, tf, fr, fill, nm, ns)
            sim_v = qv @ gv.T
            v_gt = float(sim_v[np.arange(len(gt)), gt].mean())
            r1 = float((np.argmax(sim_v, axis=1) == gt).mean() * 100.0)
            ti_v_sim.append(round(v_gt, 4))
            ti_v_r1.append(round(r1, 2))
            print(f"  tilt={tf:.2f}     | z_vol sim={v_gt:.4f} R@1={r1:.2f}%", flush=True)

        results["models"][name] = {
            "vol_stretch_sim_gt": st_v_sim,
            "series_stretch_sim_gt": st_s_sim,
            "vol_stretch_self_sim": self_v_sim,
            "series_stretch_self_sim": self_s_sim,
            "vol_stretch_r1": st_v_r1,
            "vol_drop_m20_gt": round(st_v_sim[2] - st_v_sim[0], 4),
            "vol_drop_p20_gt": round(st_v_sim[2] - st_v_sim[4], 4),
            "vol_drop_m20_self": round(1.0 - self_v_sim[0], 4),
            "vol_drop_p20_self": round(1.0 - self_v_sim[4], 4),
            "series_drop_m20_self": round(1.0 - self_s_sim[0], 4),
            "series_drop_p20_self": round(1.0 - self_s_sim[4], 4),
            "series_min_gt": round(min(st_s_sim), 4),
            "series_max_gt": round(max(st_s_sim), 4),
            "tilt_sim": ti_v_sim,
            "tilt_r1": ti_v_r1,
            "tilt_sim_drop_12": round(ti_v_sim[0] - ti_v_sim[-1], 4),
            "tilt_r1_drop_12": round(ti_v_r1[0] - ti_v_r1[-1], 2),
        }
        del model
        torch.cuda.empty_cache()

    if "b3p_forced_resize" in results["models"]:
        base_gt = max(1e-4, abs(results["models"]["b3p_forced_resize"]["vol_drop_m20_gt"]))
        base_self = max(1e-4, abs(results["models"]["b3p_forced_resize"]["vol_drop_m20_self"]))
        for d in results["models"].values():
            d["sensitivity_gt_vs_b3p"] = round(abs(d["vol_drop_m20_gt"]) / base_gt, 2)
            d["sensitivity_self_vs_b3p"] = round(abs(d["vol_drop_m20_self"]) / base_self, 2)

    out_json = out_dir / "counterfactual_stretch_djepa.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)
    return results


def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def make_figs(root: Path, geom: dict | None):
    md = root / "results" / "1k" / "metrics" / "v4_siglip2_djepa" / "stress"
    ms = root / "results" / "1k" / "metrics" / "v4_siglip2" / "stress"
    figs = root / "results" / "1k" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # 1. Cold-Start (0-Shot, 1-Shot, Warm-Start 1-Shot Unseen-40) + Unseen-40 Zero-Shot
    panels = [
        ("200-SKU 0-Shot (Cold Start)", [
            ("A: No Diff", load_j(md / "cs0_200_s2l_A.json")),
            ("C: D-JEPA\n(0 RGB)", load_j(md / "cs0_200_s2l_C.json")),
            ("B: Diff RGB\n(2:1)", load_j(md / "cs0_200_s2l_B.json")),
            ("D: B+C\nSynergy", load_j(md / "cs0_200_s2l_D.json")),
        ]),
        ("200-SKU 1-Shot (Cold Start)", [
            ("A: No Diff", load_j(md / "cs1_200_s2l_A.json")),
            ("C: D-JEPA\n(0 RGB)", load_j(md / "cs1_200_s2l_C.json")),
            ("B: Diff RGB\n(2:1)", load_j(md / "cs1_200_s2l_B.json")),
            ("D: B+C\nSynergy", load_j(md / "cs1_200_s2l_D.json")),
        ]),
        ("Warm-Start 1-Shot Unseen-40", [
            ("A: No Diff", load_j(md / "ws1_u40_s2l_A.json")),
            ("C: D-JEPA\n(0 RGB)", load_j(md / "ws1_u40_s2l_C.json")),
            ("B: Diff RGB\n(2:1)", load_j(md / "ws1_u40_s2l_B.json")),
            ("D: B+C\nSynergy", load_j(md / "ws1_u40_s2l_D.json")),
        ]),
        ("Unseen-40 Cross-Cluster (0-Shot)", [
            ("A: No Diff", load_j(ms / "unseen1k_s2l_v4_full.json")),
            ("C: D-JEPA\n(0 RGB)", load_j(md / "unseen1k_s2l_djepa.json")),
            ("B: Diff RGB\n(2:1)", load_j(md / "unseen1k_s2l_diff_rgb.json")),
            ("D: B+C\nSynergy", load_j(md / "unseen1k_s2l_djepa_diff_rgb.json")),
        ]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6))
    for ax, (title, items) in zip(axes.flatten(), panels):
        items = [(l, d) for l, d in items if d is not None]
        if not items:
            ax.set_title(f"{title} (pending)")
            continue
        x = np.arange(len(items)); w = 0.20
        bo = ax.bar(x - 1.5 * w, [d["overall"]["R@1"] for _, d in items], w, label="Overall R@1", color="#2ca02c", alpha=0.9)
        bv = ax.bar(x - 0.5 * w, [d["volume"]["R@1"] for _, d in items], w, label="Volume R@1", color="#d62728", alpha=0.92)
        bt = ax.bar(x + 0.5 * w, [d["volume"]["TwinOnly_R@1"] for _, d in items], w, label="Vol Twin-Only", color="#1f77b4", alpha=0.9)
        bm = ax.bar(x + 1.5 * w, [d["volume_type_microtext"]["R@1"] for _, d in items], w, label="MicroText R@1", color="#ff7f0e", alpha=0.9)
        for rect, col in ((bv, "#8b0000"), (bm, "#9e4b00")):
            for r in rect:
                h = r.get_height()
                ax.text(r.get_x() + r.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")
        lo = max(0, min(min(d["volume"]["R@1"], d["volume_type_microtext"]["R@1"]) for _, d in items) - 8)
        hi = min(102, max(d["overall"]["R@1"] for _, d in items) + 7)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items], fontsize=8.0)
        ax.set_ylabel("R@1 (%)")
        ax.set_title(title, pad=24, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=7.2, frameon=False)
    plt.tight_layout(h_pad=2.6)
    plt.savefig(figs / "djepa_coldstart_and_unseen.png", dpi=180)
    plt.close()
    print(f"Saved {figs / 'djepa_coldstart_and_unseen.png'}")

    # 2. ±20% Counterfactual Stretch (z_vol vs z_series) + 0%->12% Tilt
    if geom is not None:
        show_keys = [
            ("b3p_forced_resize", "#7f7f7f", "^:", "B3' Forced-Resize"),
            ("s2l_v4_full", "#8c564b", "D-.", "S2-Large Full (Seen-1K)"),
            ("unseen1k_s2l_v4_full", "#1f77b4", "s--", "Unseen-40 A (No Diff)"),
            ("unseen1k_s2l_djepa", "#d62728", "o-", "Unseen-40 C (D-JEPA)"),
            ("unseen1k_s2l_diff_rgb", "#ff7f0e", "v--", "Unseen-40 B (Diff RGB)"),
            ("unseen1k_s2l_djepa_diff_rgb", "#2ca02c", "P-", "Unseen-40 D (B+C)"),
        ]
        show_keys = [s for s in show_keys if s[0] in geom["models"]]
        xs_st = [int(round(f * 100)) for f in geom["stretch_factors"]]
        xs_ti = [int(round(t * 100)) for t in geom["tilt_factors"]]
        fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.4))
        for key, col, sty, lbl in show_keys:
            d = geom["models"][key]
            dv_self = [v - d["vol_stretch_self_sim"][2] for v in d["vol_stretch_self_sim"]]
            ds_self = [v - d["series_stretch_self_sim"][2] for v in d["series_stretch_self_sim"]]
            rt = d.get("sensitivity_self_vs_b3p", 1.0)
            axes[0].plot(xs_st, dv_self, sty, color=col, lw=2.1, label=f"{lbl} ({rt:.1f}×)")
            axes[1].plot(xs_st, ds_self, sty, color=col, lw=2.1, label=f"{lbl} (Δ-20%={ds_self[0]:.4f})")
            axes[2].plot(xs_ti, [v - d["tilt_sim"][0] for v in d["tilt_sim"]], sty, color=col, lw=2.1, label=f"{lbl} (Δ12%={-d['tilt_sim_drop_12']:.4f})")
        axes[0].axvline(0, color="#ccc", ls="--", lw=1)
        axes[0].set_title("±20% Stretch: $z_{vol}$ Self-Sim Drop", pad=80)
        axes[0].set_xlabel("Horizontal Width Stretch (%)"); axes[0].set_ylabel("Δ Cosine Sim vs 0%")
        axes[0].set_xticks(xs_st); axes[0].grid(alpha=0.28)
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.0, frameon=False)

        axes[1].axvline(0, color="#ccc", ls="--", lw=1)
        axes[1].set_title("±20% Stretch: $z_{series}$ Stability", pad=80)
        axes[1].set_xlabel("Horizontal Width Stretch (%)"); axes[1].set_ylabel("Δ Cosine Sim vs 0%")
        axes[1].set_xticks(xs_st); axes[1].grid(alpha=0.28)
        axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.0, frameon=False)

        axes[2].set_title("0%→12% Tilt: $z_{vol}$ GT-Sim Drop", pad=80)
        axes[2].set_xlabel("Perspective Tilt (%)"); axes[2].set_ylabel("Δ Cosine Sim vs 0%")
        axes[2].set_xticks(xs_ti); axes[2].grid(alpha=0.28)
        axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.0, frameon=False)

        plt.tight_layout()
        plt.savefig(figs / "djepa_counterfactual_stretch.png", dpi=180)
        plt.close()
        print(f"Saved {figs / 'djepa_counterfactual_stretch.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/datadrive/haoyu/VolDec"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--max-queries", type=int, default=600)
    ap.add_argument("--skip-geom", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    geom = None
    gp = args.root / "results" / "1k" / "metrics" / "v4_siglip2_djepa" / "counterfactual_stretch_djepa.json"
    if not args.skip_geom:
        geom = run_geom(args.root, device, args.max_queries)
    elif gp.exists():
        geom = json.loads(gp.read_text(encoding="utf-8"))
    make_figs(args.root, geom)


if __name__ == "__main__":
    main()
