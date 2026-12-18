"""Build gastric_disease_detection.ipynb from scratch (nbformat)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3 (gastric venv)",
                   "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.3"},
}

cells = []

cells.append(nbf.v4.new_markdown_cell("""# Gastric / Gastrointestinal Disease Detection from Endoscopy Images

**Dataset:** Kvasir v2 — 4,000 endoscopy images, 8 classes, 500 per class.
**Source:** Hugging Face `TahaKoleilat/BiomedCoOp`
(https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp)

**Approach:** two ImageNet-pretrained backbones used as frozen feature
extractors (MobileNetV2, EfficientNet-B0) with a multinomial
logistic-regression head, plus a small CNN trained from scratch as a
baseline. Images are resized to 128×128. Split: stratified 70/15/15,
seed 42.

> Research demo only — this model is a screening aid, **not** a diagnosis.
"""))

cells.append(nbf.v4.new_code_cell("""%matplotlib inline
import sys
sys.path.insert(0, 'src')

import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import DATA_DIR, load_file_list, stratified_split
from train import train_lr_head, train_cnn, evaluate
import make_figures

torch.set_num_threads(4)
print('torch', torch.__version__)
print('data dir:', DATA_DIR, 'exists:', DATA_DIR.exists())"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. Load the data and check the real class counts"""))
cells.append(nbf.v4.new_code_cell("""files, classes = load_file_list()
counts = Counter(y for _, y in files)
print('classes:', classes)
for i, c in enumerate(classes):
    print(f'{c:28s} {counts[i]}')
print('total images:', len(files))"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Look at a few sample images"""))
cells.append(nbf.v4.new_code_cell("""from PIL import Image
import random

random.seed(42)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, cls in zip(axes.flat, classes):
    path = random.choice([f for f, y in files if classes[y] == cls])
    ax.imshow(Image.open(path))
    ax.set_title(cls.replace('_', ' '), fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Stratified split — 70% train / 15% validation / 15% test (seed 42)"""))
cells.append(nbf.v4.new_code_cell("""train, val, test = stratified_split(files)
print(f'train {len(train)}  val {len(val)}  test {len(test)}')
for name, split in [('train', train), ('val', val), ('test', test)]:
    c = Counter(y for _, y in split)
    print(name, {classes[i]: c[i] for i in range(len(classes))})"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Model 1 — MobileNetV2 (frozen) + logistic regression"""))
cells.append(nbf.v4.new_code_cell("""results = {}
results['mobilenetv2'] = train_lr_head('mobilenetv2', train, val, test, classes)"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Model 2 — EfficientNet-B0 (frozen) + logistic regression"""))
cells.append(nbf.v4.new_code_cell("""results['efficientnet_b0'] = train_lr_head('efficientnet_b0', train, val, test, classes)"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Model 3 — small CNN trained from scratch (baseline)"""))
cells.append(nbf.v4.new_code_cell("""results['cnn_scratch'] = train_cnn(train, val, test, classes)"""))

cells.append(nbf.v4.new_markdown_cell("""## 7. Compare the models"""))
cells.append(nbf.v4.new_code_cell("""import pandas as pd

rows = []
for k, m in results.items():
    rows.append({'model': k, 'accuracy': m['accuracy'],
                 'balanced_accuracy': m['balanced_accuracy'],
                 'macro_precision': m['macro_precision'],
                 'macro_recall': m['macro_recall'],
                 'macro_f1': m['macro_f1']})
comp = pd.DataFrame(rows).set_index('model')
print(comp)
best_name = comp['accuracy'].idxmax()
print('\\nBest model (test accuracy):', best_name)

# save metrics.json
from pathlib import Path
payload = {
    'dataset': 'Kvasir v2 (Hugging Face TahaKoleilat/BiomedCoOp)',
    'classes': classes,
    'class_counts': {c: int(counts[i]) for i, c in enumerate(classes)},
    'split': {'train': len(train), 'val': len(val), 'test': len(test),
              'seed': 42, 'image_size': 128},
    'models': results,
    'best_model': best_name,
}
Path('results').mkdir(exist_ok=True)
with open('results/metrics.json', 'w') as fh:
    json.dump(payload, fh, indent=2)
print('wrote results/metrics.json')"""))

cells.append(nbf.v4.new_markdown_cell("""## 8. Figures"""))
cells.append(nbf.v4.new_code_cell("""make_figures.main()
print('figures in results/figures/')"""))

cells.append(nbf.v4.new_markdown_cell("""## 9. Per-class report for the best model"""))
cells.append(nbf.v4.new_code_cell("""best = results[best_name]
for c in classes:
    p = best['per_class'][c]
    print(f\"{c:28s} P={p['precision']:.3f}  R={p['recall']:.3f}  F1={p['f1-score']:.3f}  n={p['support']}\")"""))

cells.append(nbf.v4.new_markdown_cell("""## 10. Demo — predict on a new endoscopy image"""))
cells.append(nbf.v4.new_code_cell("""from predict import predict

demo_path = '/home/hatch/workspace/user/media_library/image/temp_img_0.jpg'
out = predict(demo_path)
print('model:', out['model'])
print('prediction:', out['predicted_class'], f\"(confidence {out['confidence']:.2%})\")
print('top 3:', out['top3'])
print()
print('NOTE: research demo only — not a medical diagnosis.')"""))

nb.cells = cells
nbf.write(nb, 'gastric_disease_detection.ipynb')
print('notebook written')
