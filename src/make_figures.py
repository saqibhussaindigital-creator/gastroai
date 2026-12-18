"""Generate the three report figures from results/metrics.json.

1. class_balance.png      — bar chart of images per class
2. model_comparison.png   — grouped bar chart of accuracy / macro F1
3. confusion_matrix_best.png — confusion matrix of the best model
"""
import json

import matplotlib
# Only force the headless Agg backend when running as a plain script.
# Inside a notebook (%matplotlib inline) the backend is already the
# inline one — switching it here would silently kill plt.show() output.
if "inline" not in matplotlib.get_backend():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from common import FIGURES_DIR, RESULTS_DIR

plt.rcParams.update({"font.size": 10})


def main():
    with open(RESULTS_DIR / "metrics.json") as fh:
        data = json.load(fh)
    classes = data["classes"]
    counts = data["class_counts"]
    models = data["models"]
    best = data["best_model"]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. class balance ------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vals = [counts[c] for c in classes]
    ax.bar(range(len(classes)), vals, color="#2e6f9e")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=8)
    ax.set_ylabel("Number of images")
    ax.set_title("Kvasir v2 — images per class (total "
                 f"{sum(vals):,})")
    for i, v in enumerate(vals):
        ax.text(i, v + 8, str(v), ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_balance.png", dpi=150)
    plt.close(fig)

    # 2. model comparison ---------------------------------------------
    names = {"mobilenetv2": "MobileNetV2 + LR",
             "efficientnet_b0": "EfficientNet-B0 + LR",
             "cnn_scratch": "CNN from scratch"}
    order = ["mobilenetv2", "efficientnet_b0", "cnn_scratch"]
    labels = [names[k] for k in order]
    acc = [models[k]["accuracy"] for k in order]
    f1 = [models[k]["macro_f1"] for k in order]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b1 = ax.bar(x - w / 2, acc, w, label="Test accuracy", color="#2e6f9e")
    b2 = ax.bar(x + w / 2, f1, w, label="Macro F1", color="#e08a2e")
    ax.bar_label(b1, fmt="%.3f", fontsize=9)
    ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Model comparison on the held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 3. confusion matrix of the best model ---------------------------
    cm = np.array(models[best]["confusion_matrix"])
    short = [c.replace("_", "\n") for c in classes]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=short)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d",
              xticks_rotation=45)
    ax.set_title(f"Confusion matrix — best model "
                 f"({names.get(best, best)}, test set)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)
    print("figures written to", FIGURES_DIR)


if __name__ == "__main__":
    main()
