# OmniSKU-120K Stage 1 DINOv3-L/16-384 Dual-Benchmark Report

> **Recipe**: Exact apples-to-apples migration of SigLIP 2 Stage 1 (`sorted_train_skus.json` dual-pairing + pre-packed `384×384` `LB-128` + `h12`-GradCache + Epoch 2–3 FAISS Top-50 hard-negative mining) onto vanilla untuned `DINOv3-L/16-384` (`CLS` token, ImageNet norm, last 12 blocks + `norm` unfrozen, 3 epochs, BF16).  
> **Source JSONs**: [dinov3_stage1_dual_eval.json](file:///datadrive/haoyu/VolDec/results/omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json) · [vs_cat2real_final.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/vs_cat2real_final.json) · [rp2k_eval_results.json](file:///datadrive/haoyu/VolDec/results/public_twin/rp2k_eval_results.json)

---

## 1. OmniSKU-120K Full-56K Catalog (`56,516` Anchors, Zero Leakage)

### 1.1 `test_unseen_clusters` (Full 56,516 Gallery)

| Model | Ov R@1 | R@5 | Vol R@1 | AR | Scale | MicroText | Flavor | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cat2Real-DINOv3-384` (Resize) | 67.66% | 89.25% | 64.10% | 63.21% | 66.67% | 64.42% | 72.78% | 10.97% |
| `Cat2Real-DINOv3-384` (LB-W255) | 68.42% | 90.01% | 64.56% | 63.84% | 66.94% | 64.04% | 73.98% | 11.21% |
| `SigLIP 2-L-384` (vanilla) | 58.45% | 84.94% | 55.47% | 54.20% | 59.62% | 54.68% | 62.74% | 13.86% |
| `OmniSKU S1 — SigLIP 2-L-384` | 86.65% | 98.02% | 86.63% | 87.32% | 86.45% | 81.27% | 86.68% | 5.20% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 86.88% | 98.14% | 86.69% | 87.41% | 86.59% | 80.90% | 87.17% | 5.13% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 80.55% | 96.85% | 79.17% | 79.91% | 78.05% | 76.03% | 82.55% | 7.17% |

### 1.2 `test_coldstart` (Full 56,516 Gallery)

| Model | Ov R@1 | R@5 | Vol R@1 | AR | Scale | MicroText | Flavor | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cat2Real-DINOv3-384` (Resize) | 71.87% | 86.70% | 63.91% | 62.30% | 65.53% | 81.71% | 73.51% | 5.44% |
| `Cat2Real-DINOv3-384` (LB-W255) | 72.26% | 87.47% | 63.36% | 61.40% | 67.70% | 75.61% | 74.13% | 5.91% |
| `SigLIP 2-L-384` (vanilla) | 61.60% | 81.36% | 53.62% | 52.44% | 54.04% | 69.51% | 60.48% | 7.17% |
| `OmniSKU S1 — SigLIP 2-L-384` | 87.99% | 96.71% | 86.46% | 86.32% | 84.78% | 95.12% | 89.83% | 2.34% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 88.19% | 96.66% | 86.40% | 86.24% | 84.47% | 96.34% | 90.19% | 2.30% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 81.82% | 94.78% | 76.72% | 75.49% | 79.50% | 84.15% | 82.96% | 3.84% |

### 1.3 `test_1shot` (Full 56,516 + 2,690 Support Gallery)

| Model | Ov R@1 | R@5 | Vol R@1 | AR | Scale | MicroText | Flavor | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cat2Real-DINOv3-384` (Resize) | 86.88% | 96.28% | 76.96% | 75.73% | 78.26% | 90.24% | 85.54% | 7.17% |
| `Cat2Real-DINOv3-384` (LB-W255) | 86.77% | 96.69% | 76.10% | 74.59% | 78.88% | 87.80% | 86.43% | 7.14% |
| `SigLIP 2-L-384` (vanilla) | 82.38% | 96.58% | 69.61% | 67.26% | 76.40% | 78.05% | 78.04% | 11.52% |
| `OmniSKU S1 — SigLIP 2-L-384` | 94.50% | 99.03% | 91.05% | 90.72% | 91.30% | 95.12% | 95.00% | 2.12% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 94.54% | 98.96% | 91.18% | 90.55% | 91.93% | 97.56% | 95.36% | 2.08% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 91.56% | 98.81% | 85.91% | 84.69% | 88.82% | 92.68% | 91.25% | 3.46% |

### 1.4 Geometry Stress (`600` Unseen Volume Queries) & Single-GPU L20 Latency

| Model | `sim(-20% / 0% / +20%)` | `max|Δsim|` | `tilt 0->12%` Drop (pp) | `BS=1` (ms) | `BS=32` (img/s) | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Cat2Real-DINOv3-384` (LB-W255) | [0.71257, 0.71562, 0.71631] | 0.00305 | 0.67 | 11.62 | 133.1 | 2.28 GB |
| `OmniSKU S1 — SigLIP 2-L-384` | [0.81572, 0.8291, 0.82378] | 0.01338 | 1.33 | 10.59 | 174.8 | 2.38 GB |
| **`OmniSKU S1 — DINOv3-L/16-384`** | [0.75354, 0.76648, 0.7612] | 0.01294 | 2.33 | 11.38 | 140.6 | 2.33 GB |

---

## 2. RP2K Twin-Benchmark (Zero-Shot Cross-Dataset Transfer, `0` RP2K Training)

### 2.1 `Overall` (Full Gallery: `2,374` SKUs, `43,929` Queries)

| Model | R@1 | R@5 | mAP@50 | Vol R@1 | Flv R@1 | Intra R@1 | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv3-L/16-384` (vanilla CLS) | 47.33% | 70.43% | 57.80% | 43.29% | 40.91% | 70.29% | 5.12% |
| `Cat2Real-DINOv3-384` (Resize) | 67.41% | 86.15% | 75.81% | 61.21% | 68.38% | 80.86% | 4.91% |
| `Cat2Real-DINOv3-384` (LB-W255) | 69.72% | 87.76% | 77.78% | 63.60% | 69.50% | 81.82% | 4.81% |
| `OmniSKU S1 — SigLIP 2-L-384` | 70.18% | 87.27% | 77.86% | 66.08% | 68.10% | 81.22% | 4.84% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 70.15% | 87.25% | 77.85% | 66.28% | 68.03% | 81.42% | 4.78% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 73.50% | 89.47% | 80.69% | 68.99% | 73.12% | 83.36% | 4.49% |

### 2.2 `Cluster-Disjoint Unseen Twin` (Full Gallery, `13,922` Queries)

| Model | R@1 | R@5 | mAP@50 | Vol R@1 | Flv R@1 | Intra R@1 | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv3-L/16-384` (vanilla CLS) | 42.32% | 66.71% | 53.48% | 42.34% | 42.30% | 70.16% | 12.34% |
| `Cat2Real-DINOv3-384` (Resize) | 65.07% | 85.61% | 74.23% | 61.05% | 68.39% | 80.48% | 11.61% |
| `Cat2Real-DINOv3-384` (LB-W255) | 66.84% | 87.11% | 75.86% | 63.33% | 69.75% | 81.67% | 11.26% |
| `OmniSKU S1 — SigLIP 2-L-384` | 66.84% | 86.62% | 75.73% | 64.14% | 69.06% | 80.63% | 11.30% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 66.89% | 86.53% | 75.76% | 64.33% | 69.00% | 80.82% | 11.16% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 71.12% | 89.00% | 79.15% | 68.13% | 73.61% | 82.80% | 10.65% |

### 2.3 `Cluster-Disjoint Unseen Twin` (Split Gallery: `812` SKUs)

| Model | R@1 | R@5 | mAP@50 | Vol R@1 | Flv R@1 | Intra R@1 | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv3-L/16-384` (vanilla CLS) | 50.95% | 75.42% | 61.97% | 53.13% | 49.14% | 70.16% | 15.97% |
| `Cat2Real-DINOv3-384` (Resize) | 70.36% | 89.51% | 78.92% | 66.87% | 73.24% | 80.48% | 13.54% |
| `Cat2Real-DINOv3-384` (LB-W255) | 72.36% | 90.58% | 80.47% | 69.40% | 74.81% | 81.67% | 12.92% |
| `OmniSKU S1 — SigLIP 2-L-384` | 72.44% | 90.22% | 80.41% | 70.74% | 73.84% | 80.63% | 13.53% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 72.50% | 90.16% | 80.43% | 70.93% | 73.80% | 80.82% | 13.36% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 75.99% | 92.39% | 83.26% | 73.79% | 77.82% | 82.80% | 12.63% |

### 2.4 `Severe Degradation` (Bottom 15% Sharpness + Contrast, `5,808` Queries)

| Model | R@1 | R@5 | mAP@50 | Vol R@1 | Flv R@1 | Intra R@1 | TSR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv3-L/16-384` (vanilla CLS) | 47.09% | 69.15% | 57.10% | 42.89% | 39.87% | 64.86% | 5.70% |
| `Cat2Real-DINOv3-384` (Resize) | 67.03% | 84.97% | 74.95% | 57.22% | 64.88% | 76.64% | 5.87% |
| `Cat2Real-DINOv3-384` (LB-W255) | 68.87% | 85.66% | 76.49% | 59.17% | 66.67% | 77.50% | 5.63% |
| `OmniSKU S1 — SigLIP 2-L-384` | 68.41% | 84.99% | 75.97% | 60.48% | 62.51% | 75.53% | 5.79% |
| `OmniSKU Hybrid S1+S2 — SigLIP 2` | 68.20% | 84.83% | 75.81% | 60.59% | 62.64% | 75.62% | 5.80% |
| **`OmniSKU S1 — DINOv3-L/16-384`** | 71.50% | 87.83% | 78.80% | 62.98% | 68.65% | 78.24% | 5.63% |

### 2.5 RP2K Statistical Significance (`McNemar` + Paired Bootstrap 95% CI, `B = 2,000`)

| Split | Comparison | ΔR@1 (pp) | 95% CI (pp) | Wins (`A / B`) | McNemar `p` |
| --- | --- | ---: | ---: | ---: | ---: |
| `overall_full_gal` | `dinov3_s1_vs_cat2real_lb_w255` | +3.78 | [+3.42, +4.13] | 4045 / 2383 | `2.422e-95` |
| `overall_full_gal` | `dinov3_s1_vs_siglip2_s1` | +3.32 | [+2.95, +3.67] | 3878 / 2418 | `1.654e-75` |
| `twin_only_full_gal` | `dinov3_s1_vs_cat2real_lb_w255` | +4.45 | [+3.87, +5.04] | 2021 / 1169 | `2.659e-51` |
| `twin_only_full_gal` | `dinov3_s1_vs_siglip2_s1` | +4.02 | [+3.44, +4.60] | 1942 / 1173 | `4.409e-43` |
| `unseen_twin_full_gal` | `dinov3_s1_vs_cat2real_lb_w255` | +4.28 | [+3.61, +4.93] | 1420 / 824 | `3.483e-36` |
| `unseen_twin_full_gal` | `dinov3_s1_vs_siglip2_s1` | +4.29 | [+3.62, +4.93] | 1428 / 831 | `4.525e-36` |
| `unseen_twin_split_gal` | `dinov3_s1_vs_cat2real_lb_w255` | +3.63 | [+3.04, +4.25] | 1241 / 735 | `6.576e-30` |
| `unseen_twin_split_gal` | `dinov3_s1_vs_siglip2_s1` | +3.56 | [+2.94, +4.17] | 1235 / 740 | `1.050e-28` |

**RP2K `±20%` Stretch (`n=200` Volume)**: `sim = [0.68756, 0.7036, 0.69689]`, `R@1 = [71.0, 70.5, 69.0]`, `max|Δsim| = 0.01604`.

**Total Eval Time**: `830.9s`.
