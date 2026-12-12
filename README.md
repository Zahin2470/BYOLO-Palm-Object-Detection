<p align="center">

![Header](https://capsule-render.vercel.app/api?type=waving&color=gradient&height=220&section=header&text=🌴BYOLO-Palm%20Detection&fontSize=54&fontColor=ffffff&animation=fadeIn)

</p>

<p align="center">
  
[![YOLO](https://img.shields.io/badge/YOLOv12s-Ultralytics-00FFFF?style=for-the-badge)](https://ultralytics.com/)
![BYOL](https://img.shields.io/badge/BYOL-Proposed_Method-8A2BE2?style=for-the-badge)
![SimCLR](https://img.shields.io/badge/SimCLR-Contrastive_SSL-7C3AED?style=for-the-badge)
![TeacherStudent](https://img.shields.io/badge/Teacher--Student-Pseudo--Labelling-0EA5E9?style=for-the-badge)

</p>

<br/><br/>

<p><i>
A UAV-based five-class palm-object detection study combining Bootstrap Your Own Latent (BYOL) self-supervised pretraining with YOLOv12s, alongside SimCLR, supervised detector baselines, a separate three-class teacher--student experiment, and forward cross-dataset evaluation.
</i></p>

---

## ✨ At a Glance

<div align="center">

| Attribute | Detail |
|:---|:---|
| 🎯 **Task** | Five-class object detection in UAV RGB imagery |
| 🌟 **Proposed Method** | **BYOL-pretrained YOLOv12s** |
| 🏷️ **Primary Classes** | Healthy · Dead · Yellow · Small · Grass |
| 🗂️ **Primary Dataset** | Palm-Apuo6 v3 — 2,402 images and 158,322 boxes |
| 🌐 **External Evaluation** | Palm-trained checkpoint evaluated on Sawit-Detect-3 v5 |
| 🏆 **Palm-Apuo6 Test mAP@0.50** | **0.9927** |
| 🏆 **Palm-Apuo6 Test mAP@0.50:0.95** | **0.9560** |
| 📈 **Palm-Apuo6 Test F₁** | **0.9918** (official Ultralytics precision/recall harmonic mean) |
| 🌐 **Sawit-Detect-3 Test mAP@0.50 / 0.50:0.95** | **0.9949 / 0.9800** (forward transfer only) |
| 🖼️ **Pretraining / Detection Resolution** | 160 × 160 (BYOL) / 640 × 640 (detector) |
| ⚙️ **Main Training Hardware** | NVIDIA Tesla T4 · Kaggle |
| 🔁 **Uncertainty Analysis** | 2,000 image-cluster bootstrap replicates; seed 123 |

</div>

> **Scope note:** Palm-Apuo6 metadata do not establish the botanical species. The repository and manuscript therefore use the species-neutral term *palm*. The five labels are mutually exclusive object categories: three visible canopy-condition categories (Healthy, Dead, Yellow), one size/growth-stage category (Small), and one non-palm vegetation category (Grass). Yellow is a visual label, not a confirmed disease diagnosis.

---

## 🏗️ Framework Architecture

```text
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║                                BYOLO-PALM DETECTION                                      ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║  DATA SOURCES                                                                            ║
║  ────────────                                                                            ║
║  Palm-Apuo6 v3 (primary five-class benchmark)                                            ║
║  Sawit-Detect-3 v5 (external five-class evaluation target)                               ║
║  Separate three-class export (teacher–student experiment only)                           ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║  FIVE-CLASS SELF-SUPERVISED PIPELINES                                                    ║
║                                                                                          ║
║  BYOL (proposed)                         SimCLR (comparison)                             ║
║  ────────────────                        ───────────────────                             ║
║  Online YOLOv12s encoder                 YOLOv12s encoder                                ║
║       │                                  │                                               ║
║  Projection + predictor                 Projection head                                  ║
║       │                                  │                                               ║
║  EMA target encoder                     NT-Xent loss                                     ║
║       │                                  │                                               ║
║  160×160 · 70 epochs · batch 8           320×320 · 70 epochs · batch 8                   ║
║       │                                  │                                               ║
║  Shape/key-validated backbone + neck weight transfer to YOLOv12s detector                ║
║       └──────────────────────┬───────────┘                                               ║
║                              ▼                                                           ║
║                   DETECTOR FINE-TUNING                                                   ║
║                   640×640 · 70-epoch budget · batch 8 · AdamW                            ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║  SEPARATE THREE-CLASS TEACHER–STUDENT EXPERIMENT                                         ║
║  20% labelled training subset → teacher → 80% pseudo-label generation                    ║
║  confidence 0.60 · NMS IoU 0.50 → labelled + pseudo-labelled student                     ║
║  (offline pseudo-labelling baseline; not a full original Soft Teacher implementation)    ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║  EVALUATION                                                                              ║
║  ① Official Ultralytics metrics: P · R · F₁ · mAP@0.50 · mAP@0.50:0.95                  ║
║  ② Matched-event diagnostics: fixed IoU 0.50                                            ║
║  ③ Validation-selected confidence: 0.40                                                 ║
║  ④ Test uncertainty: 2,000 image-cluster bootstrap replicates                           ║
║  ⑤ Grad-CAM visualisation and computational-cost profiling                              ║
║  ⑥ Forward transfer: Palm-Apuo6 → Sawit-Detect-3 (no target fine-tuning)                ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 🗂️ Datasets

The main five-class detection task uses Palm-Apuo6 v3. Sawit-Detect-3 v5 is used as an external evaluation target. A separate three-class export is used only for the auxiliary teacher--student pseudo-labelling experiment.

<div align="center">

| # | Dataset | Role | Train | Validation | Test | Total |
|:---:|:---|:---|---:|---:|---:|---:|
| 1 | **[Palm-Apuo6 v3](https://universe.roboflow.com/18i0416-abdullah/palm-apuo6/dataset/3)** | Primary five-class training/evaluation | 1,672 | 489 | 241 | **2,402** |
| 2 | **[Sawit-Detect-3 v5](https://universe.roboflow.com/si-tumbung-lho92/sawit-detect-3/dataset/5)** | External five-class evaluation target | 1,637 | 345 | 321 | **2,303** |

</div>

**Important protocol distinctions**

- The primary BYOL detector is trained on Palm-Apuo6. Its original training split contains 1,672 images; up to 1,000 additional augmented images were generated for the training partition only (2,672 maximum training images).
- Palm-Apuo6 validation (489 images) and test (241 images) remain original and unaugmented.
- Sawit-Detect-3 validation (345 images) and test (321 images) are used as external target splits for the Palm-trained checkpoint. No Sawit-specific retraining or fine-tuning is performed in the reported forward-transfer evaluation. The Sawit training partition is not used to train the reported cross-dataset model.
- The three-class teacher--student experiment is a separate auxiliary experiment. Its results are not directly comparable with the five-class Palm-Apuo6 and Sawit-Detect-3 results.

<details>
<summary><b>🛡️ Data integrity and leakage-audit scope (click to expand)</b></summary>

Exact-file MD5 comparisons found zero shared hashes across the train--validation, train--test, and validation--test split pairs within each of the two five-class datasets. The forward cross-dataset audit also found zero shared MD5 hashes between the Palm-Apuo6 training images and Sawit-Detect-3 test images.

These checks detect byte-identical files only. They do **not** rule out resized or re-encoded duplicates, overlapping crops, visually similar images, or repeated views from the same UAV flight. A separate perceptual/crop-aware and manual visual-similarity audit has not been established; therefore, the datasets are not described as fully image-, scene-, or flight-independent.

</details>

<details>
<summary><b>🎨 Training augmentation policy (click to expand)</b></summary>

Offline Albumentations augmentation was applied only to the Palm-Apuo6 training partition. The pipeline generated up to 1,000 additional training images, with a maximum of three attempts per source image.

| Transform | Parameters | Probability |
|:---|:---|:---:|
| `HorizontalFlip` | — | 0.50 |
| `ShiftScaleRotate` | shift 0.06, scale 0.15, rotation ±12°, `REFLECT_101` border | 0.60 |
| `OneOf` — `RandomBrightnessContrast` / `CLAHE` | brightness/contrast ±0.18; CLAHE clip 2.0, grid 8×8 | 0.55 |
| `HueSaturationValue` | hue ±8, saturation ±25, value ±18 | 0.35 |
| `OneOf` — `GaussianBlur` / `GaussNoise` | blur kernel 3–5; noise variance 5–20 | 0.18 |

Bounding boxes use YOLO format with minimum visibility 0.25 and minimum area 4 px². Validation and test images and annotations are not augmented.

</details>

---

## 📊 Results

### ⭐ BYOLO-Palm — Official five-class detection performance

Evaluated on the original Palm-Apuo6 v3 validation and held-out test splits using the native Ultralytics validation evaluator.

<div align="center">

| Split | mP | mR | mAP@0.50 | mAP@0.50:0.95 | F₁ |
|:---:|---:|---:|---:|---:|---:|
| Validation (489 images) | 0.9879 | 0.9938 | 0.9923 | 0.9584 | 0.9909 |
| **Test (241 images)** | **0.9914** | **0.9922** | **0.9927** | **0.9560** | **0.9918** |

</div>

**Per-class test performance**

| Class | Precision | Recall | F₁ | AP@0.50 | AP@0.50:0.95 |
|:---|---:|---:|---:|---:|---:|
| Dead | 0.9965 | 1.0000 | 0.9982 | 0.9950 | 0.9802 |
| Grass | 0.9771 | 0.9833 | 0.9802 | 0.9843 | 0.8927 |
| Healthy | 0.9937 | 0.9939 | 0.9938 | 0.9948 | 0.9883 |
| Small | 0.9971 | 0.9837 | 0.9903 | 0.9945 | 0.9393 |
| Yellow | 0.9924 | 1.0000 | 0.9962 | 0.9949 | 0.9797 |

### 🌐 Forward cross-dataset evaluation: Palm-Apuo6 → Sawit-Detect-3

The Palm-trained BYOLO-Palm checkpoint was evaluated on the original Sawit-Detect-3 v5 target splits without Sawit-specific retraining or fine-tuning.

| Target split | Images | mP | mR | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---:|---:|---:|---:|---:|---:|---:|
| Validation | 345 | 0.9918 | 0.9863 | 0.9890 | 0.9945 | 0.9636 |
| **Test** | **321** | **0.9875** | **0.9938** | **0.9907** | **0.9949** | **0.9800** |

> This is a **forward Palm-to-Sawit evaluation only**. Reverse Sawit-to-Palm transfer, geographic independence, and acquisition-site independence are not established.

### 📊 Conventional supervised YOLO baselines

These are the conventional supervised detector baselines reported in the manuscript. They are **not** substituted for the separately trained matched no-BYOL control, because their downstream configurations differ.

| Model | Precision | Recall | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---:|---:|---:|---:|---:|---:|
| YOLOv10s | 0.953481 | 0.891415 | 0.921404 | 0.955449 | 0.766466 |
| YOLOv11s | **0.955617** | 0.891902 | 0.922661 | 0.964416 | 0.760882 |
| YOLOv12s | 0.923636 | **0.951172** | **0.937202** | **0.973451** | **0.785770** |

### SimCLR — contrastive self-supervised comparison

| Split | mP | mR | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---:|---:|---:|---:|---:|---:|
| Validation | 0.9600 | 0.9680 | 0.9640 | 0.9772 | 0.8401 |
| Test | 0.9811 | 0.9425 | 0.9614 | 0.9648 | 0.8382 |

The SimCLR and BYOL experiments use different pretraining and downstream configurations. Their score difference is therefore a comparison of complete experimental configurations and does not isolate a causal BYOL effect.

### Teacher--student pseudo-labelling — separate three-class experiment

| Model | Supervision | Precision | Recall | F₁ | mAP@0.50 | mAP@0.50:0.95 |
|:---|:---|---:|---:|---:|---:|---:|
| Teacher | 20% labelled | 0.9804 | 0.9793 | 0.9798 | 0.9873 | 0.8894 |
| Student | 20% labelled + pseudo-labels | 0.9622 | 0.9894 | 0.9756 | 0.9841 | 0.9080 |

The teacher is trained using 20% labelled training images; its predictions on the remaining 80% are filtered at confidence 0.60 and NMS IoU 0.50 to generate pseudo-labels for the student. This is an **offline teacher-generated pseudo-labelling baseline**, not a full implementation of the original Soft Teacher method. It is a separate three-class task and is not ranked directly against the five-class results.

### 🎯 Validation-selected operating threshold and uncertainty

The matched-event confidence threshold was selected on the 489-image validation split by maximising matched-event F₁ while fixing the matching IoU at 0.50. The selected confidence threshold was **0.40** and was applied unchanged to the 241-image test split.

| Metric | Validation | Test | Test 95% image-cluster bootstrap CI |
|:---|---:|---:|:---:|
| Precision | 0.984067 | 0.985004 | [0.983003, 0.986957] |
| Recall | 0.983606 | 0.984097 | [0.981929, 0.986204] |
| F₁ | 0.983836 | 0.984550 | [0.983059, 0.985958] |
| Event accuracy | 0.968187 | 0.969629 | [0.966759, 0.972379] |
| Five-class macro-F₁ | 0.980307 | 0.979380 | [0.968769, 0.988702] |

**Bootstrap protocol:** 2,000 replicates; 241 test images sampled with replacement; all detections and annotations within a sampled image retained together; random seed 123. Intervals are conditional on the selected checkpoint, frozen confidence threshold, and fixed test split. They do not estimate training-seed or flight-level variability.

> **Metric distinction:** the official Ultralytics F₁ of 0.9918 is derived from the native evaluator's mean precision and recall. The matched-event F₁ of 0.984550 is a separate custom operating-point diagnostic using confidence 0.40 and image-wise greedy matching at IoU 0.50. These two metrics should not be treated as interchangeable.

### Matched no-BYOL control — reporting status

A matched YOLOv12s control without BYOL pretraining was trained, but its final verified held-out test metric export and run/checkpoint identifier are not available in the paper's validated result record. Consequently, this repository does not report a numerical BYOL-minus-control gain. The conventional supervised YOLOv12s baseline above is not used as a substitute for this matched control.

---

## 📁 Repository Structure

```text
BYOLO-Palm-Object-Detection/
│
├── 📓 Proposed BYOL Yolov12s.ipynb          ← Main BYOL pipeline
├── 📓 Plam SimCLR with YOLOv12s.ipynb       ← SimCLR comparison
├── 📓 Soft-teacher-style-yolov12s.ipynb     ← Separate teacher–student experiment
│
├── 📁 Result/                               ← Metrics, tables, plots and evaluation exports
│   ├── figures/                             ← Training curves, confusion matrices, Grad-CAM
│   └── tables/                              ← CSV, Markdown and LaTeX result tables
│
├── 📄 README.md
└── 📄 yolo.md                                ← YOLO configuration notes
```

*The file tree above describes the project organisation. Consult the repository for the currently committed filenames and exported artifacts.*

---

## 🚀 Quickstart

### · Run in Kaggle

The experiments were developed in Kaggle notebook environments using an NVIDIA Tesla T4 GPU. GPU availability and usage quotas depend on the Kaggle account and current platform policy. Open the relevant notebook, enable a GPU accelerator, and follow the notebook's setup and dataset-access instructions.

### Main configuration summary

| Component | Configuration |
|:---|:---|
| BYOL pretraining input | 160 × 160 |
| BYOL batch size / epoch budget | 8 / 70 |
| BYOL optimizer | AdamW |
| BYOL EMA momentum | 0.996 → 1.0 (cosine schedule) |
| SimCLR input | 320 × 320 |
| SimCLR loss | NT-Xent, temperature 0.2 |
| Detector input | 640 × 640 |
| Detector batch size / epoch budget | 8 / 70 |
| Detector optimizer | AdamW; initial learning rate 0.001; weight decay 0.0001 |
| Mosaic | Probability 0.40; closed for final 10 epochs |
| Mixup / copy-paste / erasing | Disabled |
| Main training GPU | NVIDIA Tesla T4 |

Software versions differ between experiment notebooks: the main BYOL/SimCLR experiments used PyTorch 2.10.0+cu128 and Ultralytics 8.4.82; forward external evaluation used Ultralytics 8.4.90; the separate teacher--student experiment used PyTorch 2.6.0+cu124. Refer to each notebook's environment/setup cells for its exact package setup.

---

## 📓 Main Evaluation Stages

| # | Stage | Description |
|:---:|:---|:---|
| 1 | Environment setup | Dependencies, seeds, CUDA/GPU check |
| 2 | Dataset download | Roboflow dataset retrieval and cache checks |
| 3 | COCO → YOLO conversion | Train-derived class mapping and bounding-box validation |
| 4 | Data integrity | Image/label checks and exact-file MD5 comparisons |
| 5 | Training-only augmentation | Albumentations pipeline on Palm-Apuo6 training images |
| 6 | BYOL pretraining | Two-view learning with EMA target network |
| 7 | Safe weight transfer | Backbone/neck key and tensor-shape validation |
| 8 | Detector fine-tuning | YOLOv12s at 640 × 640 |
| 9 | Official detection evaluation | Native Ultralytics validation on original splits |
| 10 | Matched-event diagnostics | Image-wise greedy IoU matching and background pseudo-class |
| 11 | Threshold selection | Validation F₁ maximisation at fixed IoU 0.50 |
| 12 | Image-cluster bootstrap | 2,000 test-image resamples and percentile CIs |
| 13 | Explainability | Grad-CAM visualisation |
| 14 | Cross-dataset evaluation | Palm-Apuo6-trained checkpoint on Sawit-Detect-3 |
| 15 | Reporting | Tables, figures and exported evaluation summaries |

The previous exploratory 9-confidence × 5-IoU test-grid figures and best-point table are not presented as final evidence because their archived maximum could not be reconciled with the later fixed-IoU test evaluation. The final operating threshold reported here is selected on validation only.

---

## ⚠️ Interpretation and Limitations

- BYOL pretraining uses unlabelled images, but downstream object-detector fine-tuning still requires labelled bounding boxes. Annotation-time savings and label-budget efficiency were not quantified.
- The matched no-BYOL control was trained, but its final verifiable test metrics were unavailable for this manuscript version; no isolated numerical BYOL gain is claimed.
- BYOL and SimCLR use different pretraining and downstream configurations. Their metric difference is descriptive, not a causal estimate of the pretraining-objective effect.
- The five labels are mutually exclusive object classes, not simultaneous independent health and growth attributes for each crown.
- The cross-dataset result establishes only the tested Palm-Apuo6-to-Sawit-Detect-3 direction. It does not establish reverse transfer or geographic/flight-level independence.
- Exact-file MD5 checks do not rule out visually similar, re-encoded, resized, cropped, or repeated-flight images.
- The Django application is a prototype for image-level detection inspection. It does not demonstrate continuous plantation monitoring or validated field deployment.
- No physical MCU/embedded-device deployment or direct embedded-device energy measurement is claimed.

---

## 📄 Citation

If you use this code or reproduce the experiments, please cite the manuscript (currently under review):

```bibtex
@unpublished{zahin2026byolopalm,
  title  = {BYOLO-Palm: Self-Supervised Multi-Attribute Oil-Palm Condition Detection in UAV Imagery},
  author = {Zahin, Abrar Hossain and Rupai, Sanzida Sultana and
            Saykat, Md. Tamim Hasan and Kabir, Seendid Saleh and
            Khan, Saif and Zabin, Mahe and Alturki, Abdulrahman S.},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/Zahin2470/BYOLO-Palm-Object-Detection}
}
```

## 🙏 Acknowledgments

**Datasets** hosted on [Roboflow Universe](https://universe.roboflow.com/):

- [Palm-Apuo6 v3](https://universe.roboflow.com/18i0416-abdullah/palm-apuo6/dataset/3) — primary five-class benchmark.
- [Sawit-Detect-3 v5](https://universe.roboflow.com/si-tumbung-lho92/sawit-detect-3/dataset/5) — external five-class evaluation target.

**Methods and tools:**

- BYOL — [Grill et al. (2020)](https://arxiv.org/abs/2006.07733), *Bootstrap Your Own Latent*.
- SimCLR — [Chen et al. (2020)](https://arxiv.org/abs/2002.05709), *A Simple Framework for Contrastive Learning*.
- Soft Teacher — [Xu et al. (2021)](https://arxiv.org/abs/2106.09018), *End-to-End Semi-Supervised Object Detection* (methodological reference; our auxiliary experiment is an offline pseudo-labelling baseline, not a full reproduction).
- YOLOv12 — [Ultralytics](https://ultralytics.com/).

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=120&section=footer" width="100%"/>

*Made with 🌴 self-supervised learning, transparent evaluation, and UAV imagery.*

**[⭐ Star this repository](https://github.com/Zahin2470/BYOLO-Palm-Object-Detection) · [🐛 Report an issue](https://github.com/Zahin2470/BYOLO-Palm-Object-Detection/issues) · [🍴 Fork](https://github.com/Zahin2470/BYOLO-Palm-Object-Detection/fork)**

</div>
