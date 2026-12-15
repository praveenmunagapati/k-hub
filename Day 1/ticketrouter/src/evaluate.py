"""Stage 4: evaluate the saved model on the held-out test set.

Writes metrics/eval.json (tracked by DVC) and a per-queue report. The release
gate in CI reads eval.json and fails the build if the model is worse than
the baseline or below the accuracy floor in params.yaml.
"""
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.predictor import Predictor


def main():
    test = pd.read_csv("data/prepared/test.csv")
    p = Predictor()
    t0 = time.time()
    probs = p.predict_proba(test["text"].tolist())
    ms_per_ticket = (time.time() - t0) * 1000 / len(test)
    pred = [p.labels[i] for i in probs.argmax(1).tolist()]

    m = {
        "accuracy": accuracy_score(test["label"], pred),
        "macro_f1": f1_score(test["label"], pred, average="macro"),
        "ms_per_ticket": ms_per_ticket,
        "n_test": len(test),
    }
    Path("metrics").mkdir(exist_ok=True)
    json.dump(m, open("metrics/eval.json", "w"), indent=2)
    report = classification_report(test["label"], pred, digits=3, zero_division=0)
    Path("metrics/per_queue.txt").write_text(report)
    print(json.dumps(m, indent=2))
    print(report)


if __name__ == "__main__":
    main()
