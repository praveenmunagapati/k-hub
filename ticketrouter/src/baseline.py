"""Stage 2: a simple, strong baseline (TF-IDF + logistic regression).

An FDE always asks "does the paper's method beat the obvious thing?"
The paper itself compares against BoW / n-gram + TF-IDF baselines (Table 1).
"""
import json
import time
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from src.tracking import setup_mlflow


def main():
    train = pd.read_csv("data/prepared/train.csv")
    test = pd.read_csv("data/prepared/test.csv")
    setup_mlflow()
    with mlflow.start_run(run_name="baseline-tfidf-logreg"):
        t0 = time.time()
        clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=1000))
        clf.fit(train["text"], train["label"])
        pred = clf.predict(test["text"])
        m = {
            "accuracy": accuracy_score(test["label"], pred),
            "macro_f1": f1_score(test["label"], pred, average="macro"),
            "train_seconds": time.time() - t0,
        }
        mlflow.log_params({"model": "tfidf+logreg", "ngram_range": "1-2"})
        mlflow.log_metrics(m)
    Path("metrics").mkdir(exist_ok=True)
    json.dump(m, open("metrics/baseline.json", "w"), indent=2)
    print(m)


if __name__ == "__main__":
    main()
