"""Predict on a new endoscopy image with the best trained model.

Loads models/best_model.json to find the winning model, rebuilds the
frozen backbone, applies the saved logistic-regression head (or the CNN
checkpoint) and prints the predicted class with a confidence score.

Usage:
    python src/predict.py <image_path>
    python src/predict.py ~/workspace/user/media_library/image/temp_img_0.jpg

This is a research demo only — it is NOT a medical diagnosis.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models as tv_models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGENET_MEAN, IMAGENET_STD, MODELS_DIR, load_image
from train import SmallCNN


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def load_backbone(name):
    if name == "mobilenetv2":
        m = tv_models.mobilenet_v2(
            weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1)
        return nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1))
    if name == "efficientnet_b0":
        m = tv_models.efficientnet_b0(
            weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        return nn.Sequential(m.features, m.avgpool)
    raise ValueError(name)


def predict(image_path):
    with open(MODELS_DIR / "best_model.json") as fh:
        best = json.load(fh)
    name = best["best_model"]
    classes = best["classes"]

    if name == "cnn_scratch":
        ckpt = torch.load(MODELS_DIR / "cnn_scratch.pt", map_location="cpu",
                          weights_only=False)
        model = SmallCNN(len(classes))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        x = load_image(image_path)
        x = (x - 0.5) / 0.5
        x = torch.from_numpy(np.transpose(x, (2, 0, 1))[None])
        with torch.no_grad():
            logits = model(x).numpy()[0]
        probs = softmax(logits)
    else:
        with open(MODELS_DIR / f"{name}_lr.pkl", "rb") as fh:
            head = pickle.load(fh)
        backbone = load_backbone(name)
        backbone.eval()
        x = load_image(image_path)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        x = (x - mean) / std
        x = torch.from_numpy(np.transpose(x, (2, 0, 1))[None])
        with torch.no_grad():
            feat = backbone(x).flatten(1).numpy()
        logits = feat @ head["coef"].T + head["intercept"]
        probs = softmax(logits[0])

    order = np.argsort(probs)[::-1]
    return {
        "model": name,
        "predicted_class": classes[int(order[0])],
        "confidence": float(probs[int(order[0])]),
        "top3": [(classes[int(i)], float(probs[int(i)])) for i in order[:3]],
        "all_probabilities": {c: float(p) for c, p in zip(classes, probs)},
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python src/predict.py <image_path>")
        sys.exit(1)
    result = predict(sys.argv[1])
    print(f"model: {result['model']}")
    print(f"prediction: {result['predicted_class']} "
          f"(confidence {result['confidence']:.2%})")
    print("top 3:")
    for cls, p in result["top3"]:
        print(f"  {cls}: {p:.2%}")
    print("\nNOTE: research demo only — not a medical diagnosis.")
