# Presentation Notes — Gastric Disease Detection from Endoscopy Images

Viva Q&A preparation. All numbers are the real measured results from
`results/metrics.json` (test set: 600 images, 75 per class).

## Q1. What problem does this project solve?
Endoscopy images must be read by a trained specialist, which is slow and
expensive where specialists are few. The project builds a model that sorts
an endoscopy image into one of 8 findings — 3 disease findings, 2
dye-assisted polyp findings and 3 normal landmarks — as an automatic first
sort to help a doctor triage cases faster. It is a screening aid, not a
diagnosis.

## Q2. Which dataset did you use, and where did it come from?
Kvasir v2, downloaded from Hugging Face (`TahaKoleilat/BiomedCoOp`).
4,000 images, exactly 500 per class — I counted the files myself instead of
trusting the description. The original dataset was collected at Bærum
Hospital in Norway (Pogorelov et al., 2017). It is international data, not
Pakistani patient data.

## Q3. Why did you keep all 8 classes instead of grouping them?
Because the dataset is already balanced (500 per class) and every class is
a distinct clinical finding — a dyed lifted polyp is a different procedure
stage from a plain polyp, and the three normal landmarks are different
parts of the gut. Merging them would throw away information the doctor
actually wants. The confusion matrix shows the model does confuse the
polyp classes with each other, and I report that openly instead of hiding
it by merging.

## Q4. What models did you train, and which was best?
Three models on the same split: (1) MobileNetV2 frozen + logistic
regression — 85.33% test accuracy; (2) EfficientNet-B0 frozen + logistic
regression — 85.83%, the best; (3) a small CNN trained from scratch —
67.33% test accuracy. The two pretrained models clearly beat the
from-scratch CNN, which is the point of the baseline: it measures how much
the pretrained ImageNet knowledge is worth on 2,800 training images.

## Q5. What is transfer learning, and why did you use it?
Transfer learning reuses a network already trained on a large dataset
(ImageNet) and only trains a small classifier on top of its features. On
a small medical dataset it is faster, more stable and more accurate than
training from scratch, because the network already knows edges, textures
and shapes. I froze the backbones completely — no fine-tuning — so the
comparison between backbones is clean.

## Q6. How did you split the data, and why does it matter?
Stratified 70/15/15 with seed 42: 2,800 train, 600 validation, 600 test,
with 350/75/75 images per class in each part. Stratification keeps every
class equally represented. All reported numbers come from the test set,
which no model saw during training — reporting validation accuracy as if
it were a final result would be misleading.

## Q7. Which metrics did you report, and why not just accuracy?
Accuracy, balanced accuracy, macro precision, macro recall and macro F1,
plus per-class precision/recall/F1 and the confusion matrix. Accuracy
alone hides which classes fail. Macro averaging gives every class equal
weight, so a model cannot score well by ignoring a hard class. The
confusion matrix shows the real failure mode: the model confuses the two
dyed-polyp classes with each other, and esophagitis with the normal
Z-line.

## Q8. What are the limitations of your work?
Four honest ones: (1) the data is Norwegian, not Pakistani, so performance
on local patients and equipment is untested; (2) 4,000 images from one
hospital system cannot cover real-world variety; (3) the model sees single
still frames, while real endoscopy is a moving examination; (4) accuracy
treats all errors equally, but missing a polyp is worse than a false
alarm — future work should report disease-class sensitivity specifically.
And the model is never a diagnosis on its own.

## Q9. How would you improve this model?
More data from more centres, ideally including local images; fine-tune
the top layers of the backbone instead of freezing it fully; add data
augmentation (rotations, brightness changes) to match endoscopy
variability; try a larger input size than 128×128; and evaluate
sensitivity per disease class, plus test on a separate hospital's images
to check generalisation.

## Q10. Show the demo — what does it do, and what did it predict?
`src/predict.py` loads the best model (EfficientNet-B0 + logistic
regression) and classifies one new image, printing the predicted class,
confidence and top-3 probabilities. On the supplied demo endoscopy image
it predicted **normal_z_line** with 83.35% confidence. That is a
demonstration of the pipeline only — the image has no ground-truth label
here, so the prediction cannot be scored, and it is not a diagnosis.
