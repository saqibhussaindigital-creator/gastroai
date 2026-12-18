# GastroAI — Streamlit app

Frontend for the gastric-disease-detection project. It uploads an endoscopy
image, runs the best trained model (EfficientNet-B0 frozen features +
logistic-regression head, 85.8% accuracy on 600 held-out Kvasir v2 images),
and shows the predicted class, its confidence, and a bar chart of all 8
class probabilities.

## Run it

From the project folder (`gastric-disease-detection/`):

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Then open the address Streamlit prints (usually http://localhost:8501)
and upload a JPG or PNG endoscopy image.

## How it works

`app/app.py` reuses `src/predict.py` exactly — it reads
`models/best_model.json` to find the winning model, rebuilds the frozen
EfficientNet-B0 backbone, applies the saved logistic-regression head
(`models/efficientnet_b0_lr.pkl`), and returns softmax probabilities for
the 8 classes. Images are resized to 128×128 and normalised with the
ImageNet mean/std, exactly as in training.

## Disclaimer

Research / screening aid only — **not a medical diagnosis**. The model was
trained on the public Kvasir v2 dataset (Norwegian endoscopy images, not
Pakistani patients). Any result must be checked by a doctor.
