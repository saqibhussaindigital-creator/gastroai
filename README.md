# Gastric Disease Detection from Endoscopy Images

Classify gastrointestinal findings in endoscopy images (Kvasir v2, 8
classes) with transfer learning. Best model: **EfficientNet-B0 (frozen) +
logistic regression — 85.83% test accuracy, 0.858 macro F1**.

> Research / screening aid only. **Not a diagnosis** — only a doctor can
> diagnose a patient.

## Results (test set: 600 images, 75 per class, stratified 70/15/15 split, seed 42)

| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 + LR | 0.8533 | 0.8533 | 0.8538 | 0.8533 | 0.8532 |
| **EfficientNet-B0 + LR** | **0.8583** | **0.8583** | **0.8585** | **0.8583** | **0.8582** |
| CNN from scratch (10 epochs) | 0.6733 | 0.6733 | 0.7455 | 0.6733 | 0.6306 |

The from-scratch CNN is the honest baseline: it is far behind the
pretrained models, and it almost never predicts `dyed_resection_margins`
(recall 0.093). The best model's main confusions are the two dyed-polyp
classes with each other, and `esophagitis` with `normal_z_line`.

## Dataset

Kvasir v2 — 4,000 endoscopy images, exactly 500 per class (counted from
the extracted files). Source: Hugging Face `TahaKoleilat/BiomedCoOp`,
https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp
(original: https://datasets.simula.no/kvasir/).

**Note on the download:** the Kvasir.zip that was already on disk was
truncated (only 1,897 images, no central directory). It was re-downloaded
in full from the same URL (1,237,066,034 bytes, integrity checked) and
that complete file is the one used. The truncated copy is kept as
`data/Kvasir_truncated.zip`. See `data/DATA_NOTES.md`.

The data is international (collected in Norway), **not** Pakistani
patient data.

## Project layout

```
.
├── src/
│   ├── common.py          # paths, class list, stratified split, image loading
│   ├── train.py           # trains all 3 models, writes results/metrics.json
│   ├── predict.py         # demo: classify one new image with the best model
│   └── make_figures.py    # figures from results/metrics.json
├── data/
│   ├── Kvasir.zip         # full dataset archive (1.24 GB)
│   ├── Kvasir/            # extracted images, one folder per class
│   └── DATA_NOTES.md      # source URL, exact counts, truncation note
├── results/
│   ├── metrics.json       # all real test metrics + confusion matrices
│   ├── demo_prediction.json
│   ├── features_cache/    # frozen-backbone features (reused by notebook)
│   └── figures/           # class_balance, model_comparison, confusion_matrix_best
├── models/                # mobilenetv2_lr.pkl, efficientnet_b0_lr.pkl,
│                          # cnn_scratch.pt, cnn_checkpoint.pt, best_model.json
├── report/
│   ├── Gastric_Disease_Detection_Report.md
│   ├── Gastric_Disease_Detection_Report.pdf   # 5 pages
│   ├── Gastric_Disease_Detection_Report.docx
│   ├── build_report.py    # Markdown -> DOCX + PDF
│   └── fill_report.py     # fills numbers from metrics.json, builds reports
├── gastric_disease_detection.ipynb   # executed end-to-end, zero errors
├── PRESENTATION_NOTES.md  # 10 viva Q&As
├── requirements.txt
└── logs/                  # training + notebook execution logs
```

## How to run

```bash
# 1. create the environment (Python 3.12, CPU-only torch)
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. train (uses cached features on re-runs; CNN checkpoints per epoch)
.venv/bin/python src/train.py

# 3. figures
.venv/bin/python src/make_figures.py

# 4. demo prediction on a new image
.venv/bin/python src/predict.py path/to/image.jpg
```

Demo on the supplied endoscopy image
(`~/workspace/user/media_library/image/temp_img_0.jpg`):
**normal_z_line, 83.35% confidence**
(top 3: normal_z_line 83.35%, normal_pylorus 8.61%, esophagitis 7.50%).

## Reproducing the report

```bash
.venv/bin/python report/fill_report.py   # fills numbers, rebuilds DOCX + PDF
```

## Environment

Python 3.12, PyTorch 2.16 CPU, scikit-learn 1.10. Runs on a 4-CPU /
~8 GB RAM box; full training takes roughly an hour (feature extraction
~6 min per backbone, CNN ~45 min for 10 epochs). The notebook reuses
the cached features and the CNN checkpoint, so re-execution is much
faster.
