# MACHINE LEARNING COURSE ASSIGNMENT

## Gastric Disease Detection from Endoscopy Images

**Subtitle:** Classifying gastrointestinal findings in Kvasir v2 endoscopy images with pretrained convolutional networks and a from-scratch CNN baseline.

| Field | Details |
|---|---|
| Student Name | |
| Registration / Roll No. | |
| Course | Artificial Intelligence / Machine Learning |
| Instructor | |
| Department / University | |
| Submission Date | |

*Editable report. Complete the student details and insert the final notebook link before submission.*

---

## 1. Introduction

Endoscopy is the standard way to look inside the stomach and bowel, but reading the images depends on a trained specialist, and specialists are scarce — especially outside big cities. A computer model that can sort endoscopy images into common findings could help a doctor triage cases faster and could support training and second opinions.

This project builds such a classifier on the public Kvasir v2 dataset: 4,000 endoscopy images in 8 classes (three disease findings, two dye-assisted polyp findings, and three normal landmarks). Three models are trained and compared on the same held-out test set: MobileNetV2 and EfficientNet-B0 used as frozen feature extractors with a logistic-regression head, and a small CNN trained from scratch as a baseline. The best model reaches **85.8% test accuracy** (EfficientNet-B0 + logistic regression). The model is a research and screening aid only — it is not a diagnosis and never replaces a doctor.

## 2. Problem Statement

1. Endoscopy images must be read by specialists, which is slow and expensive where specialists are few.
2. Common findings (polyps, esophagitis, ulcerative colitis) and normal landmarks look similar to an untrained eye, so a consistent automatic first sort is useful.
3. Training a deep network from scratch on a few thousand medical images is hard; pretrained networks may transfer better, but this must be tested, not assumed.
4. Any claim about accuracy must come from a held-out test set the model never saw during training — otherwise the number means nothing.

## 3. Proposed Solution

1. Take the Kvasir v2 dataset (4,000 images, 8 classes, 500 per class) and verify the real class counts by counting the files.
2. Split the data in a stratified 70/15/15 train/validation/test split (seed 42) so every class is equally represented in each part.
3. Resize all images to 128×128 and normalise them.
4. Train three models on the same split: MobileNetV2 + logistic regression, EfficientNet-B0 + logistic regression, and a small CNN from scratch.
5. Evaluate all three on the same 600-image test set with accuracy, balanced accuracy, macro precision/recall/F1, per-class scores and a confusion matrix.
6. Save the best model and build a small demo script (`src/predict.py`) that classifies a new image.
7. Report the real numbers honestly, including where the models fail.

## 4. Background and Previous Work

The Kvasir dataset was introduced by Pogorelov et al. (2017) as a multi-class image dataset for computer-aided gastrointestinal disease detection, collected at Bærum Hospital in Norway. Kvasir v2 contains 8 classes with 500 images each. It is a standard benchmark for endoscopy classification, and published work on it typically reports accuracies in the 80–95% range depending on the model and image size, with pretrained networks (transfer learning) usually beating networks trained from scratch on this amount of data.

Transfer learning is the standard approach for small medical datasets: a network pretrained on ImageNet already knows edges, textures and shapes, so only a small classifier head needs to be learned from the medical images. MobileNetV2 and EfficientNet-B0 are both lightweight networks designed for this kind of use — they are small enough to run on an ordinary CPU, which matters for clinics without GPU servers. The from-scratch CNN baseline is included to measure how much the pretrained knowledge is actually worth.

## 5. Methodology

### Methodology
All images are resized to 128×128 pixels. The data is split once, stratified by class, into train (2,800), validation (600) and test (600) with seed 42. For the two transfer-learning models, the pretrained backbone is frozen and used only to extract a 1,280-dimensional feature vector per image; a multinomial logistic-regression head (C = 1.0, LBFGS, 1,000 iterations) is trained on those features. The CNN baseline is trained end to end with Adam (learning rate 0.001), cross-entropy loss, batch size 64, for 10 epochs. The validation set is used only to watch training; all reported numbers come from the test set.

### Why chosen
Freezing a pretrained backbone keeps training fast and stable on a small dataset and on a CPU-only machine, and it directly tests whether ImageNet features transfer to endoscopy images. Logistic regression on top is a simple, well-understood classifier with no hidden tuning. The from-scratch CNN is the honest control: if it matched the pretrained models, transfer learning would be unnecessary. A stratified split keeps every class equally represented, and a single fixed seed makes the experiment repeatable.

### How it is used
`src/train.py` runs the whole pipeline: loading, splitting, feature extraction, training all three models, evaluation, and saving `results/metrics.json` and the model files. `src/predict.py` loads the best model and classifies one new image, printing the predicted class and confidence. The notebook `gastric_disease_detection.ipynb` runs the same steps interactively.

## 6. Dataset Description

- **Dataset source:** Kvasir v2, via Hugging Face dataset `TahaKoleilat/BiomedCoOp` — https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp (archive `Kvasir.zip`, 1.24 GB). Original source: https://datasets.simula.no/kvasir/
- **Features / input variables:** one endoscopy image per sample (JPEG, RGB, 720×576 pixels, resized to 128×128 for training). There are no tabular features — the image pixels are the input.
- **Target variable:** the finding shown in the image, one of 8 classes: `dyed_lifted_polyps`, `dyed_resection_margins`, `esophagitis`, `normal_cecum`, `normal_pylorus`, `normal_z_line`, `polyps`, `ulcerative_colitis`.
- **Size:** 4,000 images — exactly 500 per class (counted from the extracted files, not taken on trust). All 8 classes were kept; no class was dropped or merged, because the dataset is already balanced and every class is a distinct clinical finding.
- **Geographic / data scope:** the data is international, not Pakistani. Kvasir was collected in Norway, and the images carry no patient demographics. The model therefore reflects Norwegian endoscopy practice and equipment, and its performance on Pakistani patients or different equipment is untested. This is stated as a limitation, not hidden.

## 7. Machine Learning Models

### 7.1 MobileNetV2 (frozen) + logistic regression
MobileNetV2 pretrained on ImageNet, with its classification layer removed; the 1,280-dimensional pooled features feed a multinomial logistic-regression head. The backbone is never updated — only the head is trained. Chosen because it is fast and light, a realistic option for a CPU-only clinic computer.

### 7.2 EfficientNet-B0 (frozen) + logistic regression
Same setup with EfficientNet-B0, a more recent architecture that scales depth, width and resolution together and is generally more accurate than MobileNetV2 at a similar size. This is the best model in this project.

### 7.3 Small CNN trained from scratch (baseline)
Four convolutional blocks (32 → 64 → 128 → 128 channels, batch normalisation, ReLU, max-pooling), global average pooling, and a linear classifier — about 400k parameters, trained end to end for 10 epochs. Included as the control that shows what can be learned from 2,800 images alone, without any pretrained knowledge.

## 8. Results and Evaluation

All numbers below are measured on the same held-out test set of 600 images (75 per class) that no model saw during training.

### Overall test results

| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 + LR | 0.8533 | 0.8533 | 0.8538 | 0.8533 | 0.8532 |
| **EfficientNet-B0 + LR** | **0.8583** | **0.8583** | **0.8585** | **0.8583** | **0.8582** |
| CNN from scratch | 0.6733 | 0.6733 | 0.7455 | 0.6733 | 0.6306 |

EfficientNet-B0 is the best model, but only narrowly: it beats MobileNetV2 by 0.5 percentage points. Both pretrained models clearly beat the from-scratch CNN, which confirms that transfer learning is worth it on a dataset of this size.

### Per-class results — EfficientNet-B0 (best model)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| dyed_lifted_polyps | 0.8158 | 0.8267 | 0.8212 | 75 |
| dyed_resection_margins | 0.8108 | 0.8000 | 0.8054 | 75 |
| esophagitis | 0.7917 | 0.7600 | 0.7755 | 75 |
| normal_cecum | 0.8750 | 0.9333 | 0.9032 | 75 |
| normal_pylorus | 0.9867 | 0.9867 | 0.9867 | 75 |
| normal_z_line | 0.7662 | 0.7867 | 0.7763 | 75 |
| polyps | 0.9028 | 0.8667 | 0.8844 | 75 |
| ulcerative_colitis | 0.9189 | 0.9067 | 0.9128 | 75 |

### Per-class results — MobileNetV2

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| dyed_lifted_polyps | 0.8261 | 0.7600 | 0.7917 | 75 |
| dyed_resection_margins | 0.7722 | 0.8133 | 0.7922 | 75 |
| esophagitis | 0.8082 | 0.7867 | 0.7973 | 75 |
| normal_cecum | 0.8987 | 0.9467 | 0.9221 | 75 |
| normal_pylorus | 0.9863 | 0.9600 | 0.9730 | 75 |
| normal_z_line | 0.7922 | 0.8133 | 0.8026 | 75 |
| polyps | 0.8533 | 0.8533 | 0.8533 | 75 |
| ulcerative_colitis | 0.8933 | 0.8933 | 0.8933 | 75 |

### Confusion matrix — EfficientNet-B0 (best model, test set)

Rows = true class, columns = predicted class. Order: dyed_lifted_polyps, dyed_resection_margins, esophagitis, normal_cecum, normal_pylorus, normal_z_line, polyps, ulcerative_colitis.

```
true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7
dyed_lifted_polyps           |  62 |  13 |   0 |   0 |   0 |   0 |   0 |   0
dyed_resection_margins       |  14 |  60 |   0 |   1 |   0 |   0 |   0 |   0
esophagitis                  |   0 |   0 |  57 |   0 |   0 |  18 |   0 |   0
normal_cecum                 |   0 |   0 |   0 |  70 |   0 |   0 |   3 |   2
normal_pylorus               |   0 |   0 |   0 |   0 |  74 |   0 |   1 |   0
normal_z_line                |   0 |   1 |  15 |   0 |   0 |  59 |   0 |   0
polyps                       |   0 |   0 |   0 |   5 |   1 |   0 |  65 |   4
ulcerative_colitis           |   0 |   0 |   0 |   4 |   0 |   0 |   3 |  68
```

The main confusions are between the two dyed-polyp classes (13–14 images
each way) and between `esophagitis` and `normal_z_line` (15–18 images each
way) — both pairs look alike, since the Z-line is the junction where the
esophagus meets the stomach and esophagitis is inflammation of that same
area. The three normal landmarks are recognised more reliably
(`normal_pylorus` is nearly perfect at 0.987 F1). The from-scratch CNN
fails much worse: it almost never predicts `dyed_resection_margins`
(recall 0.093 — 68 of 75 such images are called `dyed_lifted_polyps`)
and it confuses `esophagitis` with `normal_z_line` (37 of 75). Full
per-class numbers and the confusion matrix figure are in
`results/metrics.json` and `results/figures/confusion_matrix_best.png`.

### Demo prediction
Running `src/predict.py` on a new endoscopy image supplied for the demo gives: ****normal_z_line**** (confidence 83.4%). This is a demonstration only, not a diagnosis.

## 9. Limitations and Ethical Considerations

- **Not a diagnosis.** The model is a research and screening aid. Only a qualified doctor can diagnose a patient, and a wrong prediction here could delay treatment or cause unnecessary worry. The demo output must never be shown to a patient as a result.
- **Not Pakistani data.** Kvasir comes from Norway. Performance on Pakistani patients, different endoscopes, or different image quality is unknown and must be tested before any local use.
- **Small, single-centre dataset.** 4,000 images from one hospital system cannot cover the full variety of real endoscopy. Rare findings are absent entirely.
- **Still images, not video.** Real endoscopy is a moving examination; a single frame can be ambiguous, and the model sees no context from neighbouring frames.
- **Errors are not equal.** Missing a polyp (false negative) is more harmful than a false alarm, but accuracy treats all errors the same. Future work should report sensitivity for the disease classes specifically.
- **No patient data was used.** The dataset contains images only, with no names or personal details, so no patient privacy is involved in this project.

## 10. Conclusion

On the Kvasir v2 dataset (4,000 images, 8 classes), transfer learning works clearly better than training from scratch: EfficientNet-B0 with a logistic-regression head reaches 85.8% test accuracy and 0.858 macro F1, ahead of MobileNetV2 at 85.3%, and both are well ahead of the from-scratch CNN baseline. The honest reading is that the model is good enough to be a useful sorting and study aid, and nowhere near good enough to make clinical decisions on its own. The next steps would be more data from more centres, testing on local (Pakistani) images, and measuring disease-class sensitivity rather than overall accuracy.

## 11. Google Colab Notebook

[PASTE THE SHAREABLE GOOGLE COLAB LINK FOR THE NOTEBOOK HERE]

Set the notebook sharing so the instructor can view it, and test the link in a private browser window before submitting.

## 12. References

1. Pogorelov, K. et al. "Kvasir: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection." *Proceedings of ACM Multimedia Systems Conference (MMSys)*, 2017. https://datasets.simula.no/kvasir/
2. Kvasir v2 dataset (Hugging Face mirror used in this project). https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp
3. Sandler, M. et al. "MobileNetV2: Inverted Residuals and Linear Bottlenecks." *CVPR*, 2018. https://arxiv.org/abs/1801.04381
4. Tan, M. & Le, Q. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." *ICML*, 2019. https://arxiv.org/abs/1905.11946
5. PyTorch documentation. https://pytorch.org/docs/stable/index.html
6. scikit-learn documentation — LogisticRegression. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

---

## Student Verification Checklist

- [ ] I ran the notebook from beginning to end and checked for errors.
- [ ] I inserted the correct shareable notebook link.
- [ ] I entered only actual evaluation results produced by the notebook.
- [ ] I can explain the target, features, models and evaluation metrics.
- [ ] I accurately described the dataset's geographic scope and limitations.
