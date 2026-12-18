"""Compare live traffic (logs/predictions.jsonl) with the test set the model was
evaluated on, and write an Evidently data-drift report to reports/drift.html.

Usage:  python -m monitoring.drift_report [--log logs/predictions.jsonl] [--tail 200] [--fail-on-drift]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.predictor import Predictor

COLS = ["text_length", "word_count", "confidence", "queue"]


def reference_frame(model_dir="models") -> pd.DataFrame:
    test = pd.read_csv("data/prepared/test.csv")
    p = Predictor(model_dir)
    probs = p.predict_proba(test["text"].tolist())
    return pd.DataFrame({
        "text_length": test["text"].str.len(),
        "word_count": test["text"].str.split().str.len(),
        "confidence": probs.max(axis=1).round(4),
        "queue": [p.labels[i] for i in probs.argmax(1).tolist()],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--tail", type=int, default=0, help="only the last N predictions")
    ap.add_argument("--fail-on-drift", action="store_true", help="exit 1 if dataset drift is detected")
    args = ap.parse_args()
    current = pd.DataFrame([json.loads(line) for line in open(args.log)])[COLS]
    if args.tail:
        current = current.tail(args.tail)
    reference = reference_frame()[COLS]

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    Path("reports").mkdir(exist_ok=True)
    snapshot.save_html("reports/drift.html")
    print(f"compared {len(current)} live predictions with {len(reference)} reference rows")
    drifted = None
    for m in snapshot.dict()["metrics"]:
        name, value = str(m.get("metric_name")), m.get("value")
        if name.startswith("DriftedColumnsCount"):
            drifted = value
            print(f"drifted columns: {int(value['count'])} of {len(COLS)} (share {value['share']:.2f})")
        elif name.startswith("ValueDrift"):
            print(f"  {name.split('column=')[1].split(',')[0]:<12} p-value {value:.4f}"
                  + ("  DRIFT" if value < 0.05 else ""))
    print("wrote reports/drift.html")
    if args.fail_on_drift and drifted and drifted["share"] >= 0.5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
