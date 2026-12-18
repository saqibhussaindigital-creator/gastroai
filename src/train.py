"""Train three image classifiers on Kvasir v2 endoscopy images.

Models
------
1. MobileNetV2 (ImageNet-pretrained, frozen) features + multinomial
   logistic-regression head.
2. EfficientNet-B0 (ImageNet-pretrained, frozen) features + multinomial
   logistic-regression head.
3. Small CNN trained from scratch (baseline, PyTorch, CPU).

Images are resized to 128x128. The split is stratified 70/15/15 with
seed 42. Only real, measured numbers are written to results/metrics.json.

Usage:  python src/train.py        (run from the project root)
"""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from common import (DATA_DIR, FIGURES_DIR, IMAGE_SIZE, IMAGENET_MEAN,
                    IMAGENET_STD, MODELS_DIR, RESULTS_DIR, SEED,
                    load_file_list, load_image, stratified_split)

torch.set_num_threads(4)

BATCH = 64
CNN_EPOCHS = 10
CNN_LR = 1e-3


# ---------------------------------------------------------------- dataset
class ImgDataset(Dataset):
    def __init__(self, items, mean, std):
        self.items = items
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        x = load_image(path)
        x = (x - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x), y


def extract_features(backbone, loader):
    """Run a frozen backbone over a loader, return (features, labels)."""
    backbone.eval()
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            f = backbone(x).flatten(1)
            feats.append(f.numpy())
            labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


# ------------------------------------------------------- frozen backbones
def get_backbone(name, n_classes):
    if name == "mobilenetv2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        # torchvision MobileNetV2 has no .avgpool attribute; the classifier
        # starts with a dropout then a linear layer, so pool explicitly.
        return nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1)), 1280
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        return nn.Sequential(m.features, m.avgpool), 1280
    raise ValueError(name)


def train_lr_head(name, train_items, val_items, test_items, classes):
    """Frozen backbone + logistic regression. Returns metrics dict."""
    print(f"\n=== {name} + LogisticRegression ===", flush=True)
    backbone, _ = get_backbone(name, len(classes))

    def make_loader(items):
        ds = ImgDataset(items, IMAGENET_MEAN, IMAGENET_STD)
        return DataLoader(ds, batch_size=BATCH, num_workers=0)

    t0 = time.time()
    cache_dir = RESULTS_DIR / "features_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{name}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        Xtr, ytr, Xva, yva, Xte, yte = (z["Xtr"], z["ytr"], z["Xva"],
                                        z["yva"], z["Xte"], z["yte"])
        print(f"loaded cached features from {cache_path}", flush=True)
    else:
        Xtr, ytr = extract_features(backbone, make_loader(train_items))
        Xva, yva = extract_features(backbone, make_loader(val_items))
        Xte, yte = extract_features(backbone, make_loader(test_items))
        np.savez_compressed(cache_path, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva,
                            Xte=Xte, yte=yte)
    print(f"features: train {Xtr.shape}, val {Xva.shape}, test {Xte.shape} "
          f"({time.time() - t0:.0f}s)", flush=True)

    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf.fit(Xtr, ytr)
    print(f"val acc: {clf.score(Xva, yva):.4f}", flush=True)

    y_pred = clf.predict(Xte)
    metrics = evaluate(name, yte, y_pred, classes)

    # save the head so predict.py can reuse it
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / f"{name}_lr.pkl", "wb") as fh:
        pickle.dump({"backbone": name, "classes": classes,
                     "coef": clf.coef_, "intercept": clf.intercept_},
                    fh)
    return metrics


# ------------------------------------------------------------- CNN baseline
class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 64
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 32
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 16
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


class InMemoryDataset(Dataset):
    """All images preloaded as uint8 (4000 x 128 x 128 x 3 = ~200 MB).

    The on-disk DataLoader was the bottleneck on this 4-CPU box
    (435 s/epoch); preloading cuts an epoch to roughly a minute.
    """

    def __init__(self, items):
        imgs, labels = [], []
        for path, y in items:
            img = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
            imgs.append(np.asarray(img, dtype=np.uint8))
            labels.append(y)
        self.imgs = np.stack(imgs)
        self.labels = np.array(labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.imgs[i].astype(np.float32) / 255.0)
        x = (x - 0.5) / 0.5
        x = x.permute(2, 0, 1)
        return x, int(self.labels[i])


def train_cnn(train_items, val_items, test_items, classes):
    print("\n=== Small CNN (from scratch) ===", flush=True)
    n_classes = len(classes)
    model = SmallCNN(n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=CNN_LR)
    crit = nn.CrossEntropyLoss()
    ckpt_path = MODELS_DIR / "cnn_checkpoint.pt"
    start_epoch = 0
    if ckpt_path.exists():
        # Resume after an interruption (this box restarts background jobs):
        # weights + optimizer state are restored, training continues.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1
        print(f"resuming CNN from checkpoint (epoch {start_epoch + 1}/"
              f"{CNN_EPOCHS})", flush=True)

    print("preloading images into memory ...", flush=True)
    tr_loader = DataLoader(InMemoryDataset(train_items), batch_size=64,
                           shuffle=True, num_workers=0)
    va_loader = DataLoader(InMemoryDataset(val_items), batch_size=64,
                           shuffle=False, num_workers=0)
    te_loader = DataLoader(InMemoryDataset(test_items), batch_size=64,
                           shuffle=False, num_workers=0)

    def accuracy(loader):
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                correct += (model(x).argmax(1) == y).sum().item()
                total += len(y)
        return correct / total

    for epoch in range(start_epoch, CNN_EPOCHS):
        model.train()
        t0 = time.time()
        for x, y in tr_loader:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        va = accuracy(va_loader)
        print(f"epoch {epoch + 1:2d}/{CNN_EPOCHS}  val acc {va:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"state_dict": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "epoch": epoch},
                   MODELS_DIR / "cnn_checkpoint.pt")

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in te_loader:
            preds.append(model(x).argmax(1).numpy())
            trues.append(y.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    metrics = evaluate("cnn_scratch", y_true, y_pred, classes)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes},
               MODELS_DIR / "cnn_scratch.pt")
    return metrics


# ------------------------------------------------------------------ metrics
def evaluate(model_name, y_true, y_pred, classes):
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    rep = classification_report(y_true, y_pred, target_names=classes,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    print(f"{model_name}: acc={acc:.4f} bal_acc={bal:.4f} "
          f"macro P={macro_p:.4f} R={macro_r:.4f} F1={macro_f1:.4f}", flush=True)
    return {
        "model": model_name,
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "n_test": int(len(y_true)),
        "per_class": {
            c: {"precision": round(float(rep[c]["precision"]), 4),
                "recall": round(float(rep[c]["recall"]), 4),
                "f1-score": round(float(rep[c]["f1-score"]), 4),
                "support": int(rep[c]["support"])}
            for c in classes
        },
        "confusion_matrix": cm,
    }


def main():
    files, classes = load_file_list()
    print(f"classes ({len(classes)}): {classes}")
    from collections import Counter
    print("counts:", dict(Counter(y for _, y in files)))
    train, val, test = stratified_split(files)
    print(f"split: train {len(train)}, val {len(val)}, test {len(test)}")

    results = {}
    results["mobilenetv2"] = train_lr_head("mobilenetv2", train, val, test, classes)
    results["efficientnet_b0"] = train_lr_head("efficientnet_b0", train, val, test, classes)
    results["cnn_scratch"] = train_cnn(train, val, test, classes)

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\nBEST (by test accuracy): {best_name} "
          f"({results[best_name]['accuracy']:.4f})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "Kvasir v2 (Hugging Face TahaKoleilat/BiomedCoOp)",
        "classes": classes,
        "class_counts": {c: int(sum(1 for _, y in files if classes[y] == c))
                         for c in classes},
        "split": {"train": len(train), "val": len(val), "test": len(test),
                  "seed": SEED, "image_size": IMAGE_SIZE},
        "models": results,
        "best_model": best_name,
    }
    with open(RESULTS_DIR / "metrics.json", "w") as fh:
        json.dump(payload, fh, indent=2)
    with open(MODELS_DIR / "best_model.json", "w") as fh:
        json.dump({"best_model": best_name, "classes": classes}, fh, indent=2)
    print("wrote results/metrics.json")


if __name__ == "__main__":
    main()
