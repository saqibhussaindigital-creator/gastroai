"""Fill the placeholder tokens in the Markdown report with real numbers
from results/metrics.json and the demo prediction, then build DOCX + PDF.

Placeholders in the .md: CNN_ACC, CNN_BAL, CNN_P, CNN_R, CNN_F1,
EFF_P0..7 / EFF_R0..7 / EFF_F0..7, MOB_P0..7 / MOB_R0..7 / MOB_F0..7,
EFF_CM, DEMO_PREDICTION, DEMO_CONF.
The demo prediction is re-run live here via src/predict.py so the report
never carries a stale number.

Usage: python report/fill_report.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MD_PATH = ROOT / "report" / "Gastric_Disease_Detection_Report.md"
DEMO_IMAGE = Path("/home/hatch/workspace/user/media_library/image/temp_img_0.jpg")


def fmt(v):
    return f"{v:.4f}"


def main():
    with open(ROOT / "results" / "metrics.json") as fh:
        data = json.load(fh)
    models = data["models"]
    classes = data["classes"]

    text = MD_PATH.read_text()

    cnn = models["cnn_scratch"]
    for token, value in [
        ("CNN_ACC", fmt(cnn["accuracy"])),
        ("CNN_BAL", fmt(cnn["balanced_accuracy"])),
        ("CNN_P", fmt(cnn["macro_precision"])),
        ("CNN_R", fmt(cnn["macro_recall"])),
        ("CNN_F1", fmt(cnn["macro_f1"])),
    ]:
        text = text.replace(token, value)

    for prefix, key in [("EFF", "efficientnet_b0"), ("MOB", "mobilenetv2")]:
        m = models[key]
        for i, c in enumerate(classes):
            pc = m["per_class"][c]
            text = text.replace(f"{prefix}_P{i}", fmt(pc["precision"]))
            text = text.replace(f"{prefix}_R{i}", fmt(pc["recall"]))
            text = text.replace(f"{prefix}_F{i}", fmt(pc["f1-score"]))

    cm = models["efficientnet_b0"]["confusion_matrix"]
    header = "true \\ pred | " + " | ".join(f"{i}" for i in range(8))
    rows = []
    for i, c in enumerate(classes):
        rows.append(f"{c:28s} | " + " | ".join(f"{v:3d}" for v in cm[i]))
    text = text.replace("EFF_CM", header + "\n" + "\n".join(rows))

    # demo prediction, run live
    from predict import predict
    out = predict(str(DEMO_IMAGE))
    text = text.replace("DEMO_PREDICTION",
                        f"**{out['predicted_class']}**")
    text = text.replace("DEMO_CONF", f"{out['confidence']:.1%}")
    with open(ROOT / "results" / "demo_prediction.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("demo:", out["predicted_class"], f"{out['confidence']:.2%}")

    # safety: no placeholder token may survive
    leftover = re.findall(r"\b(?:CNN_ACC|CNN_BAL|CNN_[PRF]|EFF_[PRF]\d|"
                          r"MOB_[PRF]\d|EFF_CM|DEMO_PREDICTION|DEMO_CONF)\b",
                          text)
    assert not leftover, f"unfilled placeholders: {leftover}"

    MD_PATH.write_text(text)
    print("filled", MD_PATH)

    subprocess.run([sys.executable, str(ROOT / "report" / "build_report.py")],
                   check=True)


if __name__ == "__main__":
    main()
