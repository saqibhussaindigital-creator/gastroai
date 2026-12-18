# Data notes — Kvasir v2 endoscopy images

## Source
- **Dataset:** Kvasir v2 (Kvasir Dataset, version 2)
- **Downloaded from:** Hugging Face dataset `TahaKoleilat/BiomedCoOp`
- **File URL:** https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp/resolve/main/Kvasir.zip
- **Dataset page:** https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp
- **Original Kvasir paper:** Pogorelov et al., "Kvasir: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection", ACM MMSys 2017. https://datasets.simula.no/kvasir/
- **Licence on Hugging Face:** Apache-2.0
- **Downloaded:** 17 December 2026
- **Archive size:** 1,237,066,034 bytes (1.24 GB)
- **Integrity:** `zipfile.testzip()` returned no corrupt entries.

## Important: the first download was truncated
The Kvasir.zip that was already on disk when this project was resumed
(506,859,520 bytes) was **truncated** — it had no central directory and
only contained 3 full classes plus part of a 4th (1,897 images).
It is kept as `data/Kvasir_truncated.zip` for reference.
The file was re-downloaded in full from the same Hugging Face URL above
(1,237,066,034 bytes, matching the server's Content-Length) and that
complete file is the one used for training. It is stored as
`data/Kvasir.zip`.

## Extraction
Extracted with `unzip` into `data/Kvasir/`. The archive nests one extra
level (`Kvasir/Kvasir/<class>/`), which was flattened so the layout is
`data/Kvasir/<class>/*.jpg`.

## Actual class counts (counted from the extracted files, 17 Dec 2026)

| Class | Images |
|---|---:|
| dyed_lifted_polyps | 500 |
| dyed_resection_margins | 500 |
| esophagitis | 500 |
| normal_cecum | 500 |
| normal_pylorus | 500 |
| normal_z_line | 500 |
| polyps | 500 |
| ulcerative_colitis | 500 |
| **Total** | **4,000** |

The claimed "500 per class / 4,000 total" is confirmed exactly.
Class folder names use underscores (e.g. `dyed_lifted_polyps`), not
hyphens as sometimes written in dataset descriptions.

## Image properties
- Format: JPEG, RGB
- Size: 720 x 576 pixels (sampled across classes)
- Resized to 128 x 128 for training (see `src/train.py`)

## Split
Stratified 70/15/15, seed 42: train 2,800 / validation 600 / test 600
(350 / 75 / 75 per class).

## Scope and honesty note
Kvasir is an international research dataset collected in Norway
(Bærum Hospital / Vestre Viken HF). It is **not** Pakistani patient data,
and the images are not labelled with patient demographics. The model
trained here is a research/screening aid only — it is **not** a diagnosis
and must not replace a doctor.
