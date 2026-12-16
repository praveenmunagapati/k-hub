"""Compare live prediction telemetry (logs/predictions.jsonl) against tox_test.csv
and write an Evidently data-drift report to reports/drift.html.

Usage: python -m monitoring.drift_report [--log logs/predictions.jsonl] [--tail 150] [--fail-on-drift]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features import peptide_stats
from src.predictor import Predictor

COLS = [
    "seq_length",
    "molecular_weight",
    "charge_at_ph7",
    "gravy",
    "toxicity_probability",
    "toxicity_status",
]


def reference_frame(model_dir="models") -> pd.DataFrame:
    test = pd.read_csv("data/prepared/tox_test.csv")
    seqs = test["sequence"].astype(str).tolist()
    p = Predictor(model_dir)
    probs, _ = p.predict_toxicity_batch(seqs, validate=False)
    stats = [peptide_stats(s) for s in seqs]
    return pd.DataFrame(
        {
            "seq_length": [s["seq_length"] for s in stats],
            "molecular_weight": [s["molecular_weight"] for s in stats],
            "charge_at_ph7": [s["charge_at_ph7"] for s in stats],
            "gravy": [s["gravy"] for s in stats],
            "toxicity_probability": [round(float(x), 4) for x in probs],
            "toxicity_status": ["Toxic" if x >= p.tox_threshold else "Non-toxic" for x in probs],
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--tail", type=int, default=0, help="only the last N predictions")
    ap.add_argument("--fail-on-drift", action="store_true", help="exit 1 if >=50% of columns drift")
    args = ap.parse_args()

    current = pd.DataFrame([json.loads(line) for line in open(args.log, encoding="utf-8")])[COLS]
    if args.tail:
        current = current.tail(args.tail)
    reference = reference_frame()[COLS]

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    Path("reports").mkdir(exist_ok=True)
    snapshot.save_html("reports/drift.html")
    print(f"compared {len(current)} live predictions with {len(reference)} reference peptides")

    drifted = None
    for m in snapshot.dict()["metrics"]:
        name, value = str(m.get("metric_name")), m.get("value")
        if name.startswith("DriftedColumnsCount"):
            drifted = value
            print(f"drifted columns: {int(value['count'])} of {len(COLS)} (share {value['share']:.2f})")
        elif name.startswith("ValueDrift"):
            col_name = name.split("column=")[1].split(",")[0]
            print(f"  {col_name:<22} p-value {value:.4f}" + ("  DRIFT" if value < 0.05 else ""))
    print("wrote reports/drift.html")

    if args.fail_on_drift and drifted and drifted["share"] >= 0.5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
