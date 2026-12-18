"""GastroAI — Gastric Disease Detection (Streamlit frontend).

Rebuilt frontend for the gastric-disease-detection project. It reuses the
exact inference pipeline from src/predict.py: the best trained model
(EfficientNet-B0 frozen features + logistic-regression head, 85.8% accuracy
on 600 held-out Kvasir v2 images) classifies an uploaded endoscopy image
into one of 8 classes.

Run with:
    streamlit run app/app.py

This is a research/screening demo only — it is NOT a medical diagnosis.
"""
import sys
import tempfile
from pathlib import Path

import streamlit as st

# Make src/ importable so we can reuse src/predict.py exactly as-is.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import predict  # noqa: E402  (uses models/best_model.json)

CLASSES = [
    "dyed_lifted_polyps",
    "dyed_resection_margins",
    "esophagitis",
    "normal_cecum",
    "normal_pylorus",
    "normal_z_line",
    "polyps",
    "ulcerative_colitis",
]

st.set_page_config(page_title="GastroAI — Gastric Disease Detection",
                   page_icon="🩺")

st.title("GastroAI — Gastric Disease Detection")
st.write(
    "Upload an endoscopy image and the trained model will classify it "
    "into one of 8 Kvasir v2 classes. Best model: EfficientNet-B0 + "
    "logistic-regression head (85.8% accuracy on 600 held-out images)."
)

uploaded = st.file_uploader(
    "Choose an endoscopy image (JPG or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:
    st.image(uploaded, caption="Uploaded image", use_column_width=True)

    if st.button("Predict"):
        with st.spinner("Running the model..."):
            # predict() takes a file path, so save the upload to a temp file.
            suffix = Path(uploaded.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            try:
                result = predict(tmp_path)
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        st.subheader("Prediction")
        st.success(
            f"**{result['predicted_class']}** — "
            f"confidence {result['confidence']:.1%}"
        )

        st.subheader("Class probabilities")
        probs = result["all_probabilities"]
        chart_data = {c: probs[c] for c in CLASSES}
        st.bar_chart(chart_data)

        st.subheader("Top 3")
        for cls, p in result["top3"]:
            st.write(f"- {cls}: {p:.1%}")

        st.caption(f"Model used: {result['model']}")

st.warning(
    "Disclaimer: this is a research / screening aid, not a medical "
    "diagnosis. The model was trained on the public Kvasir v2 dataset "
    "(Norwegian endoscopy images, not Pakistani patients). Any result "
    "must be checked by a doctor."
)
