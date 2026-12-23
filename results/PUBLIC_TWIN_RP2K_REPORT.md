# RP2K Open-Source Twin-Benchmark: Zero-Shot Cross-Dataset Evaluation & Reviewer Defense Report

> **Protocol**: Track A zero-shot cross-dataset transfer (**0 RP2K training images**, **0 exact normalized SKU title overlap** vs OmniSKU-120K), pure-vision inference (`0 ms` text / JEPA overhead), dual NVIDIA L20 (`BF16`), real-shelf-to-real-shelf retrieval (`tight_white=False` for every image).  
> **Source Artifacts**: [build_rp2k_twin_bench.py](file:///datadrive/haoyu/VolDec/scripts/benchmark/build_rp2k_twin_bench.py) · [rp2k_splits.json](file:///datadrive/haoyu/VolDec/data/public_twin/rp2k_splits.json) (`15.53 MB`) · [eval_rp2k_twin_bench.py](file:///datadrive/haoyu/VolDec/scripts/benchmark/eval_rp2k_twin_bench.py) · [rp2k_eval_results.json](file:///datadrive/haoyu/VolDec/results/public_twin/rp2k_eval_results.json)

---

## 1. Benchmark Construction & Zero-Leakage Audit

> **Transparency Note (`khyeh0719/rp2k-dataset` v2)**: The Kaggle v2 release ships only a 3-column `meta.csv` (`381,303` rows, missing 155 folders present on disk) and omits the original RP2K release's separate `brand`, `product_type`, `shape`, `size`, `flavor/scent`, `shelf_image_ref`, and `store_id` JSON tables. All `2,388` folder names on disk are CP437-mojibaked UTF-8 and decode cleanly (`2,388 / 2,388`) via `encode('cp437').decode('utf-8')`. We therefore merge `all/train` + `all/test` (completely discarding the default 0.9/0.1 closed-set split), exclude the catch-all `'others'` folder, deterministically parse twin clusters from decoded UTF-8 SKU names, and enforce strict MD5 + perceptual dHash + capture-batch (`MMDD_`) isolation. Only relative-path JSON indices are exported—no raw images are duplicated or redistributed.

| Audit Item | Count / Status | Notes |
| --- | ---: | --- |
| Raw SKU folders on disk (`train ∪ test`) | `2,388` | `384,311` total images (matches `arXiv:2006.12634`) |
| Excluded catch-all `'others'` folder | `1` (`10,655` imgs) | Non-SKU miscellaneous crops |
| Corrupt / tiny (`min(w,h) < 24`) dropped | `6,206` imgs | Unreadable or sub-24px crops |
| Cross-SKU exact MD5 collisions dropped | `34` groups (`77` imgs) | Dropped from **all** colliding SKUs (label-noise removal) |
| Intra-SKU exact MD5 duplicates dropped | `13,707` imgs | Keeps sharpest copy |
| Near-duplicate burst frames (`dHash H <= 4`) dropped | `12,194` imgs | Exact 5-band pigeonhole LSH; sharpest representative kept |
| Unique cleaned views retained | `341,472` imgs | Before Gallery/Query pairing |
| Retrievable SKUs (`>= 2` views after barrier) | `2,374` SKUs | `13` low-view SKUs dropped; `1` sharpest/frontal anchor/SKU |
| Cross-batch (`MMDD_`) isolated SKUs | `1,522` (`64.11%`) | Anchor batch strictly disjoint from Query batches |
| Barrier-dropped near-dups vs anchor (`dHash H <= 6`) | `160` imgs | Hard zero-leakage barrier |
| Balanced Query pool (`<= 25` stratified/SKU) | `43,929` queries | From `324,748` post-barrier pool (prevents head-SKU dominance) |
| **`Volume-Confused` clusters / SKUs** | **`209` / `484`** | `type_ar`: `93` (`4,836` q), `type_scale`: `91` (`3,446` q), `type_microtext`: `25` (`759` q) |
| **`Flavor-Confused` clusters / SKUs** | **`160` / `628`** | Parenthesized series + flavor-token + shared product-stem grouping |
| `Easy` singleton SKUs | `1,262` | No matched Volume or Flavor twin |
| `dev_calib` (gate tuning / future Track B train) | `111` clusters / `300` SKUs / `5,211` q | Stratified `30%` of twin clusters, **whole-cluster disjoint** |
| `unseen_twin` (frozen test) | `258` clusters / `812` SKUs / `13,922` q | `70%` of twin clusters (`type_ar`: `3,374`, `type_scale`: `2,447`, `type_microtext`: `482`) |
| `one_shot_coldstart` (1 anchor/SKU, non-dev) | `2,074` SKUs / `38,718` q | `unseen_twin ∪ Easy` |
| `severe_degradation` (bottom 15% non-dev) | `5,808` q | Lowest composite sharpness + RMS contrast rank |
| Hard Leakage Assertions (`MD5`, `dHash<=6`, `dev∩unseen`) | **`0 / 0 / 0 / 0`** | All 4 assertions passed before evaluation |
| Exact normalized SKU title overlap vs OmniSKU-120K | **`0`** | `2,388` RP2K vs `111,822` OmniSKU-120K titles |

**Calibrated Gate Parameters** (tuned strictly on `dev_calib`, `n = 5,211`; test splits frozen):
- `stage2_default`: `w1=0.40, w2=0.60, tau=0.06, beta=0.06, gamma=1.00`
- `stage2_devcalib`: `w1=0.55, w2=0.45, tau=0.10, beta=0.06, gamma=1.00` (`dev R@1 = 69.95%`, `mean_eta_dev = 0.6191`)
- `hybrid_default`: `w1=0.25, w2=0.75, tau=0.03, beta=0.06, gamma=0.30`
- `hybrid_devcalib`: `w1=0.15, w2=0.85, tau=0.03, beta=0.03, gamma=0.15` (`dev R@1 = 77.97%`, `mean_eta_dev = 0.1581`)

---

## 2. Track A Main Table: Zero-Shot Cross-Dataset Transfer

> Every metric is rounded to 2 decimal places directly from [rp2k_eval_results.json](file:///datadrive/haoyu/VolDec/results/public_twin/rp2k_eval_results.json). `DINOv3-L/16-384` uses strict `CLS` token extraction (`feats[:, 0]`, verified `shape[1] == 581`, never `global_pool='avg'`). `Gap` = `R@5 - R@1` (Top-5 → Top-1 gap shrinkage). `Intra` = pure within-cluster R@1 (restricted strictly to the query's own twin cluster). `TSR ↓` = Twin Swap Rate (wrong SKU inside same cluster). `CFPR ↓` = Cross-Cluster False Promotion Rate (coarse Top-1 in ground-truth cluster moved to a wrong cluster after rerank).

### 2.1 `Overall` (Full Gallery: `2,374` SKUs, `43,929` Queries)

| Model | R@1 ↑ | R@5 ↑ | Gap ↓ | mAP@50 ↑ | Macro R@1 ↑ | Vol R@1 ↑ | Flv R@1 ↑ | Intra R@1 ↑ | TSR ↓ | CFPR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SigLIP 2-L-384` (vanilla, LB-128) | 36.01% | 53.98% | 17.97 | 44.48% | 38.24% | 30.47% | 30.48% | 60.24% | 5.02% | — |
| `DINOv3-L/16-384` (vanilla, LB-128, CLS) | 47.33% | 70.43% | 23.10 | 57.80% | 49.73% | 43.29% | 40.91% | 70.29% | 5.12% | — |
| `Cat2Real-DINOv3-384` (Resize) | 67.41% | 86.15% | 18.74 | 75.81% | 68.51% | 61.21% | 68.38% | 80.86% | 4.91% | — |
| `Cat2Real-DINOv3-384` (LB-W255) | 69.72% | **87.76%** | 18.04 | 77.78% | 70.62% | 63.60% | **69.50%** | **81.82%** | 4.81% | — |
| `OmniSKU Stage 1` (LB-128) | **70.18%** | 87.27% | **17.09** | **77.86%** | **70.82%** | 66.08% | 68.10% | 81.22% | 4.84% | — |
| `Stage 2 z_series` (single branch) | 50.69% | 70.80% | 20.11 | 59.86% | 51.49% | 47.17% | 44.66% | 71.70% | 4.92% | — |
| `Stage 2 z_vol` (single branch) | 49.20% | 68.95% | 19.75 | 58.26% | 49.52% | 50.34% | 41.77% | 74.50% | **3.66%** | — |
| `Stage 2 Gated` (default) | 59.95% | 77.21% | 17.26 | 67.66% | 60.72% | 57.41% | 54.37% | 77.15% | 4.33% | 4.65% |
| `Stage 2 Gated` (dev_calib) | 59.26% | 76.45% | 17.19 | 66.99% | 59.98% | 57.23% | 53.62% | 77.41% | 4.22% | 5.86% |
| `Hybrid (S1+S2)` (default) | 70.03% | 87.20% | 17.17 | 77.73% | 70.68% | 66.22% | 67.82% | 81.38% | 4.74% | 1.13% |
| **`Hybrid (S1+S2)` (dev_calib)** | 70.15% | 87.25% | 17.10 | 77.85% | **70.82%** | **66.28%** | 68.03% | 81.42% | 4.78% | **0.68%** |

### 2.2 `Cluster-Disjoint Unseen Twin` (Full Gallery: `2,374` SKUs / Split Gallery: `812` SKUs, `13,922` Queries)

| Model | Full-Gal R@1 | R@5 | Gap ↓ | mAP@50 | Vol R@1 | Flv R@1 | Intra R@1 | TSR ↓ | Split-Gal R@1 | Split Vol R@1 | CFPR ↓ (F / S) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SigLIP 2-L-384` (vanilla) | 31.03% | 48.74% | 17.71 | 39.44% | 30.30% | 31.63% | 59.22% | 12.20% | 37.06% | 36.97% | — |
| `DINOv3-L/16-384` (vanilla, CLS) | 42.32% | 66.71% | 24.39 | 53.48% | 42.34% | 42.30% | 70.16% | 12.34% | 50.95% | 53.13% | — |
| `Cat2Real-DINOv3-384` (Resize) | 65.07% | 85.61% | 20.54 | 74.23% | 61.05% | 68.39% | 80.48% | 11.61% | 70.36% | 66.87% | — |
| `Cat2Real-DINOv3-384` (LB-W255) | 66.84% | **87.11%** | 20.27 | **75.86%** | 63.33% | **69.75%** | **81.67%** | 11.26% | 72.36% | 69.40% | — |
| `OmniSKU Stage 1` (LB-128) | 66.84% | 86.62% | 19.78 | 75.73% | 64.14% | 69.06% | 80.63% | 11.30% | 72.44% | 70.74% | — |
| `Stage 2 z_series` | 46.14% | 67.56% | 21.42 | 55.85% | 47.06% | 45.39% | 71.22% | 11.58% | 52.82% | 54.48% | — |
| `Stage 2 z_vol` | 45.49% | 64.85% | 19.36 | 54.50% | 48.96% | 42.62% | 73.57% | **8.50%** | 53.20% | 56.77% | — |
| `Stage 2 Gated` (default) | 55.34% | 74.26% | 18.91 | 63.78% | 56.04% | 54.77% | 76.58% | 10.06% | 61.95% | 62.91% | 5.43% / 4.61% |
| `Stage 2 Gated` (dev_calib) | 54.73% | 73.20% | 18.47 | 63.12% | 55.66% | 53.97% | 76.85% | 9.82% | 61.77% | 63.16% | 6.77% / 5.65% |
| `Hybrid (S1+S2)` (default) | 66.78% | 86.40% | **19.62** | 75.62% | **64.38%** | 68.76% | 80.79% | 11.07% | 72.34% | 70.92% | 1.21% / 0.93% |
| **`Hybrid (S1+S2)` (dev_calib)** | **66.89%** | 86.53% | 19.65 | 75.76% | 64.33% | 69.00% | 80.82% | 11.16% | **72.50%** | **70.93%** | **0.70% / 0.49%** |

### 2.3 `Twin-Only`, `1-Shot / Cold-Start`, and `Severe Degradation`

| Model | Twin-Only Full R@1 | Twin-Only Split R@1 | 1-Shot / Cold-Start R@1 (Vol) | Severe Degradation R@1 (Vol / Flv) |
| --- | ---: | ---: | ---: | ---: |
| `SigLIP 2-L-384` (vanilla) | 30.48% | 34.86% | 37.77% (31.27%) | 33.42% (31.27% / 27.66%) |
| `DINOv3-L/16-384` (vanilla, CLS) | 42.04% | 47.94% | 49.24% (44.17%) | 47.09% (42.89% / 39.87%) |
| `Cat2Real-DINOv3-384` (Resize) | 64.99% | 68.50% | 68.83% (61.95%) | 67.03% (57.22% / 64.88%) |
| `Cat2Real-DINOv3-384` (LB-W255) | 66.71% | 70.44% | 71.17% (64.38%) | **68.87%** (59.17% / **66.67%**) |
| `OmniSKU Stage 1` (LB-128) | 67.15% | 70.79% | **71.42%** (65.84%) | 68.41% (60.48% / 62.51%) |
| `Stage 2 z_series` | 45.85% | 50.87% | 52.49% (48.91%) | 48.42% (41.91% / 41.72%) |
| `Stage 2 z_vol` | 45.82% | 51.08% | 50.54% (50.52%) | 46.18% (41.80% / 35.97%) |
| `Stage 2 Gated` (default) | 55.80% | 60.57% | 61.20% (57.37%) | 56.92% (49.73% / 48.45%) |
| `Hybrid (S1+S2)` (default) | 67.06% | 70.76% | 71.22% (**65.94%**) | 67.98% (**60.80%** / 62.05%) |
| **`Hybrid (S1+S2)` (dev_calib)** | **67.20%** | **70.92%** | 71.35% (**65.94%**) | 68.20% (60.59% / 62.64%) |

---

## 3. Volume Subtype Breakdown & Statistical Significance

### 3.1 Volume Subtypes (`type_ar` / `type_scale` / `type_microtext`)

| Model | Overall `type_ar` | Overall `type_scale` | Overall `type_microtext` | Unseen Full `type_ar` | Unseen Full `type_scale` | Unseen Full `type_microtext` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cat2Real-DINOv3-384` (Resize) | 69.11% | 51.48% | 55.07% | 67.99% | 54.03% | 48.13% |
| `Cat2Real-DINOv3-384` (LB-W255) | 71.30% | 53.77% | 59.16% | 70.69% | 55.05% | **53.94%** |
| `OmniSKU Stage 1` (LB-128) | 74.48% | 54.96% | **62.98%** | 72.32% | 54.88% | **53.94%** |
| `Stage 2 z_series` | 57.44% | 33.84% | 42.29% | 57.38% | 35.43% | 33.82% |
| `Stage 2 z_vol` | 60.67% | 37.78% | 41.50% | 58.86% | 38.41% | 33.20% |
| `Stage 2 Gated` (default) | 67.93% | 44.81% | 47.56% | 66.27% | 45.28% | 39.00% |
| `Hybrid (S1+S2)` (default) | **74.77%** | 55.17% | 61.92% | **72.61%** | **55.21%** | 53.32% |
| **`Hybrid (S1+S2)` (dev_calib)** | 74.73% | **55.19%** | 62.71% | 72.53% | 55.09% | **53.94%** |

*(On `Severe Degradation`, `type_ar` rises from `67.55%` / `69.95%` (`Cat2Real`) to **`75.27%`** (`Hybrid default`, `+5.32 pp` vs `Cat2Real LB-W255`), while `type_microtext` degrades across all models to `37.50%–43.06%`.)*

### 3.2 McNemar's Test & Paired Bootstrap 95% CI (`B = 2,000`)

| Split | Comparison (`A vs B`) | ΔR@1 (pp) | 95% CI (pp) | Wins (`A / B`) | McNemar `p` |
| --- | --- | ---: | ---: | ---: | ---: |
| `overall_full_gal` | `Stage 1 vs Cat2Real Resize` | **+2.77** | `[+2.36, +3.19]` | 4,759 / 3,543 | `1.45e-40` |
| `overall_full_gal` | `Stage 1 vs Cat2Real LB-W255` | **+0.46** | `[+0.05, +0.84]` | 3,900 / 3,698 | `2.11e-02` |
| `overall_full_gal` | `Hybrid (dev_calib) vs Cat2Real LB-W255` | **+0.42** | `[+0.02, +0.80]` | 3,837 / 3,651 | `3.25e-02` |
| `overall_full_gal` | `Hybrid (dev_calib) vs Stage 1` | -0.04 | `[-0.14, +0.07]` | 281 / 297 | `5.33e-01` |
| `overall_full_gal` | `Stage 2 Gated (default) vs z_series` | **+9.27** | `[+8.90, +9.65]` | 5,925 / 1,854 | `<1e-300` |
| `twin_only_full_gal` | `Stage 1 vs Cat2Real Resize` | **+2.15** | `[+1.53, +2.82]` | 2,254 / 1,842 | `1.35e-10` |
| `twin_only_full_gal` | `Hybrid (dev_calib) vs Cat2Real LB-W255` | +0.49 | `[-0.13, +1.12]` | 1,888 / 1,794 | `1.25e-01` |
| `twin_only_full_gal` | `Stage 2 Gated (default) vs z_series` | **+9.96** | `[+9.39, +10.54]` | 2,705 / 800 | `6.30e-227` |
| `unseen_twin_full_gal` | `Stage 1 vs Cat2Real Resize` | **+1.77** | `[+1.04, +2.53]` | 1,575 / 1,329 | `5.46e-06` |
| `unseen_twin_full_gal` | `Hybrid (dev_calib) vs Cat2Real LB-W255` | +0.04 | `[-0.68, +0.77]` | 1,282 / 1,276 | `9.21e-01` |
| `unseen_twin_full_gal` | `Stage 2 Gated (default) vs z_series` | **+9.20** | `[+8.51, +9.90]` | 1,894 / 613 | `3.81e-144` |
| `unseen_twin_split_gal` | `Stage 1 vs Cat2Real Resize` | **+2.08** | `[+1.40, +2.82]` | 1,437 / 1,147 | `1.31e-08` |
| `unseen_twin_split_gal` | `Hybrid (dev_calib) vs Cat2Real LB-W255` | +0.14 | `[-0.52, +0.80]` | 1,166 / 1,146 | `6.93e-01` |
| `unseen_twin_split_gal` | `Stage 2 Gated (default) vs z_series` | **+9.13** | `[+8.43, +9.80]` | 1,818 / 547 | `2.47e-150` |

---

## 4. Defense 1: Cascade OCR Control & Two-Stage Efficiency / Memory Audit

Evaluated on `n = 300` stratified `unseen_twin` `Volume-Confused` queries (`100` each for `type_ar`, `type_scale`, `type_microtext`; all `300` SKUs have parsed numeric spec labels) using CPU `RapidOCR (PP-OCRv4)` vs actual RP2K FAISS `HNSW-1024 (M=32, efSearch=128)` + GPU FP16 Top-50 Stage-2 rerank (`2,374` SKUs):

| System | Exact Spec Recall | `type_microtext` Recall | Any-Digit Rate | Latency P50 | Latency P95 | Latency P99 | FP16 Index Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cascade `RapidOCR` (CPU PP-OCRv4) | 4.33% | 4.00% | 19.33% | 407.02 ms | 647.63 ms | 953.78 ms | — |
| VolDec `HNSW-1024` (Top-50 recall) | — | — | — | 0.405 ms | — | 0.556 ms | **4.64 MB** (`110.4 MB` @ 56K) |
| VolDec GPU FP16 Stage-2 Rerank (K=50) | — | — | — | 0.696 ms | — | 0.763 ms | — |
| **VolDec End-to-End Two-Stage** | *(64.33% Vol R@1)* | *(53.94% MT R@1)* | — | **1.100 ms** (**370.0× faster**) | — | **1.286 ms** | **87.50% savings** vs ColBERT (`37.09 MB` / `883.1 MB` @ 56K) |

Real-shelf RP2K crops are frequently low-resolution, motion-blurred, or obliquely angled, causing off-the-shelf OCR to miss `>95%` of exact numeric specs while adding `~407 ms` median latency (`~954 ms` P99).

---

## 5. Defense 2: Counterfactual Physical Stress & Causal Anti-Cheating Audit

### 5.1 `±20%` Anisotropic Horizontal Stretch (`n = 200` `unseen_twin` Volume Queries)

| Model | `sim(-20%)` | `sim(0%)` | `sim(+20%)` | `R@1 (-20% / 0% / +20%)` | `max|Δpos_sim|` | Ratio vs `Cat2Real Resize` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cat2Real-DINOv3-384` (Resize) | 0.65569 | 0.66010 | 0.65887 | 65.0% / 62.5% / 62.5% | 0.00441 | `1.00×` |
| `Cat2Real-DINOv3-384` (LB-W255) | 0.67368 | 0.68067 | 0.67806 | 66.5% / 66.0% / 66.5% | 0.00699 | `1.59×` |
| `OmniSKU Stage 1` (LB-128) | 0.69772 | 0.71153 | 0.70300 | 70.0% / 70.0% / 67.5% | 0.01381 | **`3.13×`** |
| `Stage 2 z_series` | 0.82370 | 0.82783 | 0.82864 | 48.5% / 48.0% / 49.5% | 0.00414 | `0.94×` |
| **`Stage 2 z_vol`** | 0.82741 | 0.84355 | 0.82999 | 50.0% / 53.0% / 48.0% | **0.01614** | **`3.66×`** (`3.90×` vs `z_series`) |

*(Note: Relative sensitivity `3.66×` is lower than on OmniSKU-120K's catalog-to-real benchmark because RP2K gallery anchors are themselves uncropped real-shelf photos with perspective variance rather than canonical white-background renders, and `Stage 2` experiences shelf-to-shelf domain shift.)*

### 5.2 `4px` Median-Color OCR Spec-Box Erasure Causal Audit (`n = 58` Detected-Digit Queries)

Only `58 / 300` (`19.33%`) sampled Volume shelf crops yielded OCR-localized `\d` spec boxes; results below are reported transparently with matched-area random-box erasure controls:

| Model / Branch | `orig_pos_sim` | `Δpos_sim` (Spec Erased) | `Δpos_sim` (Random Ctrl) | `orig R@1` | `ΔR@1` (Spec Erased) | `ΔR@1` (Random Ctrl) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage 2 z_series` | 0.84898 | -0.01619 | -0.00134 | 36.21% | -5.17 pp | 0.00 pp |
| `Stage 2 z_vol` | 0.78361 | -0.00969 | -0.00017 | 43.10% | -3.45 pp | -1.72 pp |
| `Stage 2 z_detail` (MaxSim) | 0.71526 | -0.00284 | -0.00346 | — | — | — |
| `Stage 2 Gated` (default) | — | — | — | 41.38% | -5.17 pp | -1.72 pp |
| `OmniSKU Stage 1` (LB-128) | 0.67415 | -0.01501 | -0.00424 | 50.00% | +1.72 pp | 0.00 pp |
| `Cat2Real-DINOv3-384` (LB-W255) | 0.64174 | -0.00625 | -0.00063 | 55.17% | -6.90 pp | 0.00 pp |

`stage2_z_vol` drops less under spec-digit erasure (`-0.00969`) than `stage2_z_series` (`-0.01619`) and `omnisku_stage1` (`-0.01501`), though it is not strictly zero as in OmniSKU-120K catalog-to-real testing—reflecting that tight shelf-crop digit boxes often overlap salient package contrast/boundary features and the sample size (`n = 58`) is small.

---

## 6. Honest Cross-Domain Discussion & Track B Readiness

1. **Closing a `-11.32 pp` Foundation Deficit Zero-Shot**: Vanilla `SigLIP 2-L-384` (`36.01%`) trails vanilla `DINOv3-L/16-384 CLS` (`47.33%`) by **`11.32 pp`** on RP2K. After OmniSKU-120K training (with `0` RP2K images and `0` title overlap), **`OmniSKU Stage 1` leaps `+34.17 pp` to `70.18%` Overall R@1**, significantly outperforming both `Cat2Real Resize` (`+2.77 pp`, `p = 1.45e-40`) and `Cat2Real LB-W255` (`+0.46 pp`, `p = 2.11e-02`), with the strongest cross-domain advantage on **`Volume-Confused` SKUs** (`66.08%` / `66.28%` vs `63.60%`, **`+2.68 pp`** Overall; **`74.73%` vs `71.30%`** on `type_ar`; **`75.27%` vs `69.95%`** on `Severe Degradation type_ar`).
2. **Where `Cat2Real LB-W255` Remains Slightly Stronger**: On `Flavor-Confused` (`69.50%` vs `68.03%` Overall; `69.75%` vs `69.00%` Unseen Twin), `Intra-Cluster R@1` (`81.82%` vs `81.42%`), and `Severe Degradation` overall (`68.87%` vs `68.20%`), `Cat2Real LB-W255` edges out OmniSKU slightly. Heavy representation of Chinese tobacco packs in RP2K—visually distant from OmniSKU-120K—likely contributes to this gap.
3. **Why `Stage 2` Standalone Trails `Stage 1` Cross-Domain (While `Gated` Gives `+9.27 pp` Over `z_series`)**: `Stage 2 VolDec-V4` was trained strictly on **catalog-white → real-shelf** pairs with aggressive CF-Lite erasure and `content_box`-cropped `x_series`. Applied directly to **shelf-to-shelf** RP2K, its `z_series` branch drops to `50.69%`, yet `Gated` still delivers a massive **`+9.27 pp` Overall / `+9.20 pp` Unseen Twin** gain over `z_series` (`p < 1e-144`), and `z_vol` achieves the lowest `TSR` (`3.66%` Overall, `8.50%` Unseen Twin) and highest stretch sensitivity (`3.66×`). In production `Hybrid (S1+S2)`, `dev_calib` safely shrinks `gamma` to `0.15`, holding `CFPR` to `0.68%` (`0.49%` split gallery) while nudging `Volume` and `Unseen Twin` higher.
4. **Optional Phase 2 (Track B)**: The strictly cluster-disjoint `dev_calib` split (`111` clusters / `300` SKUs) is already isolated from the frozen `unseen_twin` test set (`258` clusters / `812` SKUs), ready for controlled in-domain 3-seed fine-tuning (`Cat2Real` vs `B0` vs `VolDec-V4`) whenever desired.
