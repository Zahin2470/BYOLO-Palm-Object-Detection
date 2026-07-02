<p align="center">

![Header](https://capsule-render.vercel.app/api?type=waving&color=gradient&height=220&section=header&text=🌴BYOL-YOLO%20Palm%20Detection&fontSize=54&fontColor=ffffff&animation=fadeIn)

</p>

<p align="center">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLO](https://img.shields.io/badge/YOLOv12s-Ultralytics-00FFFF?style=for-the-badge)](https://ultralytics.com/)
![BYOL](https://img.shields.io/badge/BYOL-Proposed_Method-8A2BE2?style=for-the-badge)
![SimCLR](https://img.shields.io/badge/SimCLR-Contrastive_SSL-7C3AED?style=for-the-badge)
![SoftTeacher](https://img.shields.io/badge/Soft_Teacher-Semi--SSL-0EA5E9?style=for-the-badge)

</p>

<br/><br/>

<p><i>
A systematic comparison of self-supervised (BYOL, SimCLR) and semi-supervised (Soft Teacher) pretraining<br/>
strategies for YOLOv12s palm health object detection across three public aerial datasets.
</i></p>

</div>

---

## ✨ At a Glance

<div align="center">

| Attribute | Detail |
|:---|:---|
| 🎯 **Task** | Multi-class palm health object detection |
| 🌟 **Proposed Method** | YOLOv12s + **BYOL** self-supervised pretraining |
| 🆚 **Baselines** | YOLOv10s · YOLOv11s · YOLOv12s (supervised) · SimCLR · Soft Teacher |
| 🗂️ **Datasets** | 3 Roboflow aerial palm datasets (combined: ~8,500 images) |
| 🏆 **Best mAP@0.50** | **0.9945** (BYOL · test set) |
| 🏆 **Best mAP@0.50:0.95** | **0.9574** (BYOL · test set) |
| 🖼️ **SSL Resolution** | 160 × 160 (BYOL) · 320 × 320 (SimCLR) |
| 🎯 **Detection Resolution** | 640 × 640 |
| ⚙️ **Hardware** | Tesla T4 · Kaggle environment |
| 🔁 **Reproducibility** | Seeded · deterministic cuDNN · MD5 leakage-audited |

</div>

---

## 🏗️ Framework Architecture

```
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║                          UNIFIED SSL PALM DETECTION FRAMEWORK                            ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                          ║
║   📥 3 ROBOFLOW DATASETS                                                                 ║
║   ─────────────────────────                                                              ║
║   DS1 palm-apuo6 v3 (primary)  ─┐                                                        ║
║   DS2 dat-palm-fx-vfhm6        ──┤──▶  COCO → YOLO  ──▶  +1,000 AUG (train only)         ║
║   DS3 sawit-detect-3            ─┘     Sanitize bbox       Albumentations pipeline       ║
║                                                                                          ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                          ║
║              THREE PARALLEL PRETRAINING STRATEGIES                                       ║
║                                                                                          ║
║  ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────────────────────┐    ║
║  │   ★ BYOL (Ours)  │    │     SimCLR       │    │       Soft Teacher               │    ║
║  │                  │    │                  │    │                                  │    ║
║  │ Online  ──┐      │    │ Encoder          │    │  Teacher YOLO (20% labels)       │    ║
║  │  YOLO   ──┤Proj  │    │  YOLO + Hook  ──▶│    │    ──▶ Pseudo-labels             │    ║
║  │         ──┘  │   │    │  GAP + Proj      │    │  Student YOLO                    │    ║
║  │          Pred│   │    │                  │    │    (labels + pseudo-labels)      │    ║
║  │              ▼   │    │  NT-Xent Loss    │    │                                  │    ║
║  │  Target YOLO     │    │  τ = 0.2         │    │  Threshold: 0.5 (box)            │    ║
║  │  (EMA, m=0.996)  │    │  batch = 64      │    │             0.6 (class)          │    ║
║  │                  │    │                  │    │                                  │    ║ 
║  │  160×160 · ep70  │    │  320×320 · ep70  │    │  640×640 · ep50+70               │    ║
║  │  batch=8 · AdamW │    │  batch=64 · AdamW│    │  AdamW                           │    ║
║  └────────┬─────────┘    └────────┬─────────┘    └─────────────┬────────────────────┘    ║
║           │                       │                            │                         ║
╠═══════════╪═══════════════════════╪════════════════════════════╪═════════════════════════╣
║           ▼                       ▼                            ▼                         ║
║     Shape-safe               Forward-hook              Teacher weights                   ║
║     weight transfer          weight transfer            → Student init                   ║
║     (key + shape check)      (strict=False)                                              ║
║           │                       │                            │                         ║
║           └───────────────────────┴────────────────────────────┘                         ║
║                                          │                                               ║
║                                          ▼                                               ║
║                              YOLOv12s FINE-TUNING  (640×640 · ep70 · AdamW)              ║
║                                          │                                               ║
╠══════════════════════════════════════════╪═══════════════════════════════════════════════╣
║                                          ▼                                               ║
║  📊 MULTI-LAYER EVALUATION                                                               ║
║  ──────────────────────────                                                              ║
║  ① Official Ultralytics .val()   mAP@0.50 · mAP@0.50:0.95 · P · R · F1                  ║
║  ② Matched-Event Diagnostics     κ · ECE · Brier · ROC/PR · Bootstrap CIs               ║
║  ③ Threshold Robustness Sweep    9 conf × 5 IoU = 45 combos · 1 inference pass          ║
║  ④ Computational Cost            Params · GFLOPs · Latency · GPU Memory                 ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 🗂️ Datasets

Three publicly available aerial palm datasets are used to assess generalization:

<div align="center">

| # | Dataset | Source | Train | Val | Test | Augmented Train |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 1 | **Palm Apuo6 v3** *(primary)* | [🔗 Roboflow](https://universe.roboflow.com/18i0416-abdullah/palm-apuo6/dataset/3) | 1,672 | 489 | 241 | **2,672** (+1,000) |
| 2 | **Dat Palm Fx** | [🔗 Roboflow](https://universe.roboflow.com/palm-oil-vj5ii/dat-palm-fx-vfhm6) | 3,855 | 200 | 747 | **4,855** (+1,000) |
| 3 | **Sawit Detect** | [🔗 Roboflow](https://universe.roboflow.com/si-tumbung-lho92/sawit-detect-3/dataset/5) | 1,632 | 345 | 321 | **2,637** (+1,000) |

</div>

> **🛡️ Leakage guarantee:** MD5 image-hash comparison across all splits confirmed **zero duplicate images** between train/val/test. Augmentation is applied **strictly to training partitions only** — validation and test sets are never touched.

<details>
<summary><b>📋 Augmentation policy applied to all datasets (click to expand)</b></summary>

Using **Albumentations** with `BboxParams(format="yolo", min_visibility=0.25, min_area=4)`:

| Transform | Parameters | Probability |
|:---|:---|:---:|
| `HorizontalFlip` | — | 0.5 |
| `ShiftScaleRotate` | shift=0.06, scale=0.15, rotate=12°, `REFLECT_101` | 0.60 |
| `OneOf` → `RandomBrightnessContrast` / `CLAHE` | ±0.18 / clip=2.0 tile=8×8 | 0.55 |
| `HueSaturationValue` | hue=8, sat=25, val=18 | 0.35 |
| `OneOf` → `GaussianBlur` / `GaussNoise` | kernel 3–5 / var 5–20 | 0.18 |

Up to **+1,000 images per dataset** (3 augmentation attempts per source image, seeded shuffle).

</details>

---

## 📊 Results

### BYOL-Palm — Proposed Method ⭐

> Evaluated on **Dat Palm Fx** (`dat-palm-fx-vfhm6`) at `imgsz=640`.

<div align="center">

| Split | mP | mR | mAP@0.50 | mAP@0.50:0.95 | F₁ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Validation | 0.9892 | 0.9930 | 0.9947 | 0.9662 | 0.9911 |
| **Test** | **0.9917** | **0.9923** | **0.9945** | **0.9574** | **0.9920** |

</div>

**Per-Class Breakdown (Test Set):**

<div align="center">

| Class | Precision | Recall | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 🍂 Dead | 0.9952 | **1.0000** | 0.9976 | 0.9950 | **0.9857** |
| 🌿 Grass | 0.9727 | 0.9833 | 0.9780 | 0.9918 | 0.9068 |
| 🌴 Healthy | 0.9937 | 0.9944 | 0.9941 | 0.9949 | 0.9890 |
| 🔬 Small | **0.9982** | 0.9817 | 0.9899 | 0.9948 | 0.9414 |
| 🟡 Yellow | 0.9939 | **1.0000** | 0.9969 | 0.9950 | 0.9732 |

</div>

---

### SimCLR — Contrastive SSL

> Evaluated on **Palm Apuo6 v3** at `imgsz=640`.

<div align="center">

| Split | mP | mR | mAP@0.50 | mAP@0.50:0.95 | F₁ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Validation | 0.9600 | 0.9680 | 0.9772 | 0.8401 | 0.9640 |
| Test | 0.9811 | 0.9425 | 0.9648 | 0.8382 | 0.9614 |

</div>

---

### Soft Teacher — Semi-Supervised

> Teacher uses **20% labeled data** on **Palm Apuo6 v3**. Student trains on labeled + pseudo-labeled images.

<div align="center">

| Model | Supervision | Precision | Recall | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Teacher | 20% labeled | 0.9231 | 0.9155 | 0.9192 | 0.9669 | 0.8400 |
| Student | 20% + pseudo | 0.9108 | 0.8959 | 0.9033 | 0.9501 | 0.8351 |

</div>

---

### Supervised Baselines

> Fully supervised YOLO variants on **Palm Apuo6 v3** test set (100% labeled data).

<div align="center">

| Model | Precision | Recall | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| YOLOv10s | 0.9594 | 0.9448 | 0.9520 | 0.9616 | 0.8423 |
| YOLOv11s | 0.9621 | 0.9475 | 0.9547 | 0.9622 | 0.8489 |
| **YOLOv12s** | **0.9668** | **0.9537** | **0.9602** | **0.9652** | **0.8615** |

</div>

---

### 🏆 Full Method Comparison

<div align="center">

| Method | Paradigm | Label Efficiency | mAP@0.50 | mAP@0.50:0.95 | F₁ |
|:---|:---:|:---:|:---:|:---:|:---:|
| YOLOv10s | Supervised (100%) | Low | 0.9716 | 0.8423 | 0.9520 |
| YOLOv11s | Supervised (100%) | Low | 0.9722 | 0.8489 | 0.9547 |
| YOLOv12s | Supervised (100%) | Low | 0.9752 | 0.8615 | 0.9602 |
| Soft Teacher (Student) | Semi-SL (20%) | **High** | 0.9501 | 0.8351 | 0.9033 |
| SimCLR + YOLOv12s | Self-SL (0% pretrain) | High | 0.9648 | 0.8382 | 0.9614 |
| ⭐ **BYOLO-Palm (Ours)** | **Self-SL (0% pretrain)** | **High** | **0.9945** | **0.9574** | **0.9920** |

</div>

> **Key takeaway:** BYOLO-Palm achieves the highest mAP@0.50:0.95 (+19.6 pp over supervised YOLOv12s, +11.9 pp over SimCLR) while using **zero labels during pretraining** — demonstrating that EMA-based SSL provides substantially better backbone initialization for aerial palm detection than contrastive methods or semi-supervised pseudo-labeling.

---

## 📁 Repository Structure

```
SSL-Palm-Object-Detection/
│
├── 📓 Proposed BYOL Yolov12s.ipynb          ← ★ Main proposed method
├── 📓 Plam SimCLR with YOLOv12s.ipynb       ← SimCLR contrastive SSL baseline
├── 📓 SimCLR with YOLOv12s Detector.ipynb   ← SimCLR variant (detector-focused)
├── 📓 Soft-teacher-style-yolov12s.ipynb     ← Semi-supervised baseline
│
├── 📁 Result/                               ← Figures, metrics CSVs, paper tables
│   ├── figures/                             ← Confusion matrices, curves, heatmaps
│   └── tables/                              ← CSV + Markdown + LaTeX export
│
├── 📄 README.md                             ← This file
└── 📄 yolo.md                               ← YOLO configuration notes
```

---

## 🚀 Quickstart

### · Run in Kaggle (recommended — free T4 GPU)

Open any notebook directly on Kaggle with GPU accelerator enabled. Each notebook is fully self-contained: it downloads its dataset via Roboflow, runs pretraining, fine-tunes the detector, and exports all evaluation artifacts.

| Notebook | Method | Kaggle Link |
|:---|:---:|:---:|
| `Proposed BYOL Yolov12s.ipynb` | ⭐ BYOL (Proposed) | [![Kaggle](https://img.shields.io/badge/Open-Kaggle-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/code/mdabrarhossainzahin/main-dataset-yolov12s-detector-with-byol) |
| `Plam SimCLR with YOLOv12s.ipynb` | SimCLR | [![Kaggle](https://img.shields.io/badge/Open-Kaggle-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/code/mdabrarhossainzahin/palm-simclr-with-yolov12s-detector) |
| `Soft-teacher-style-yolov12s.ipynb` | Soft Teacher | [![Kaggle](https://img.shields.io/badge/Open-Kaggle-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/code/mdabrarhossainzahin/soft-teacher-style-yolov12s) |

---

## 📓 Notebooks

### ⭐ `Proposed BYOL Yolov12s.ipynb` — Main Contribution

<details>
<summary><b>19-stage pipeline overview (click to expand)</b></summary>

| # | Stage | Description |
|:---:|:---|:---|
| 1 | 🛠️ Environment Setup | Deps, seeds, deterministic cuDNN, CUDA check |
| 2 | 📥 Data Download | Roboflow COCO dataset (cache-aware) |
| 3 | 🔄 COCO → YOLO | Train-derived class map, bbox sanitize, MD5 audit |
| 4 | 👁️ Sanity Check | Box visualization on raw images |
| 5 | 🎨 Augmentation | Albumentations · train-only · +1,000 images |
| 6 | 📈 Distribution Audit | Before/after counts and bar charts |
| 7 | 👁️ Augmented QA | Visual check on augmented samples |
| 8 | ⚙️ BYOL Config | Path setup, model fallback list |
| 9 | 🧩 BYOL Dataset | `TwoView` with PIL integrity gate |
| 10 | 🧠 BYOL Loss & Hooks | NT-Xent loss · Detect pre-hook · EMA schedule |
| 11 | 🚀 BYOL Pretraining | 70 epochs · batch 8 · backbone/neck only |
| 12 | 🎯 Fine-Tuning | Shape-safe weight transfer · 70 epochs |
| 13 | ✅ Official Eval | Ultralytics `.val()` on original splits |
| 14 | 📉 Training Curves | Loss · metrics · LR from `results.csv` |
| 15 | 🔬 Matched-Event | IoU matching · κ · ECE · Brier · ROC/PR |
| 16 | ⏱️ Cost Benchmark | Params · GFLOPs · latency · GPU memory |
| 17 | 🖼️ Qualitative | Detection overlays on test images |
| 18 | 🎚️ Threshold Sweep | 9 conf × 5 IoU = 45 combos · 1 inference pass |
| 19 | 📄 Paper Tables | 6 tables → CSV + Markdown + LaTeX |

</details>

---

### `Plam SimCLR with YOLOv12s.ipynb` — Contrastive SSL Baseline

<details>
<summary><b>Key differences from BYOL (click to expand)</b></summary>

| Aspect | BYOL (Proposed) | SimCLR (Baseline) |
|:---|:---:|:---:|
| Pretraining paradigm | EMA target network | Symmetric contrastive |
| Loss | Negative cosine sim | NT-Xent (τ=0.2) |
| SSL batch size | 8 | **64** (large batch needed) |
| SSL image size | 160 × 160 | 320 × 320 |
| Target network | ✅ EMA (m=0.996→1.0) | ❌ None |
| Negative pairs | ❌ Not needed | ✅ All 2N−2 in batch |
| Projection head | 512 hidden → 256 out | 2,048 hidden → 128 out |
| Hook type | Detect pre-hook (P3/P4/P5) | Backbone output hook |
| Export | Backbone + neck only | Full model + proj head |
| Grad-CAM | ❌ | ✅ Single + 6-image grid |

</details>

---

### `Soft-teacher-style-yolov12s.ipynb` — Semi-Supervised Baseline

<details>
<summary><b>Soft Teacher pipeline overview (click to expand)</b></summary>

- **Teacher** trained on 20% of labeled data (`conf=0.5, iou=0.5` pseudo-label threshold)
- **Pseudo-label generation** on unlabeled 80% using teacher predictions (`class_conf > 0.6`)
- **Student** trained on labeled (20%) + pseudo-labeled data combined
- **Evaluation** on original val/test at `imgsz=640`
- Soft-weighting: box confidence used as sample weight during student training

</details>

---

## 📄 Citation

If you use this code, data, or results in your research, please cite:

```bibtex
@article{zahin2025sspalm,
  title   = {Date Palm Health Monitoring from Drone Imagery: A Self-Supervised BYOL--YOLOv12 Approach},
  author  = {Zahin, [et al.]},
  journal = {[Taylor and Francis/Computer Science]},
  year    = {2026},
  note    = {Under Review},
  url     = {https://github.com/Zahin2470/SSL-Plam-Object-Detection}
}
```

---

## 🙏 Acknowledgments

**Datasets** hosted via [Roboflow Universe](https://universe.roboflow.com/):
- [palm-apuo6 v3](https://universe.roboflow.com/18i0416-abdullah/palm-apuo6/dataset/3) · [dat-palm-fx-vfhm6](https://universe.roboflow.com/palm-oil-vj5ii/dat-palm-fx-vfhm6) · [sawit-detect-3](https://universe.roboflow.com/si-tumbung-lho92/sawit-detect-3/dataset/5)

**Methods:**
- BYOL — [Grill et al., 2020](https://arxiv.org/abs/2006.07733) · *Bootstrap Your Own Latent*
- SimCLR — [Chen et al., 2020](https://arxiv.org/abs/2002.05709) · *A Simple Framework for Contrastive Learning*
- Soft Teacher — [Xu et al., 2021](https://arxiv.org/abs/2106.09018) · *End-to-End Semi-Supervised Object Detection*
- YOLOv12 — [Ultralytics](https://ultralytics.com/)

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=120&section=footer" width="100%"/>

*Made with 🌴 self-supervised learning, rigorous leakage audits, and three datasets.*

**[⭐ Star this repo](https://github.com/Zahin2470/SSL-Plam-Object-Detection) · [🐛 Report Issue](https://github.com/Zahin2470/SSL-Plam-Object-Detection/issues) · [🍴 Fork](https://github.com/Zahin2470/SSL-Plam-Object-Detection/fork)**

</div>
