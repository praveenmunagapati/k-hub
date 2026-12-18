"""Send tickets to a running API so there is traffic to monitor.

  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 200
  python -m monitoring.simulate_traffic --url ... --n 200 --drift   # shifted traffic

--drift sends longer tickets with off-topic text, the kind of change that
happens when a new product launches or a new customer region goes live.
"""
import argparse
import random

import httpx
import pandas as pd

OFF_TOPIC = ["Our warehouse scanners stopped reading barcodes after the firmware update.",
             "Die Rechnung für den letzten Monat ist doppelt abgebucht worden, bitte prüfen.",
             "We need a compliance certificate for the audit before the end of the quarter."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()
    rng = random.Random(0)
    texts = pd.read_csv("data/prepared/test.csv")["text"].tolist()
    with httpx.Client(base_url=args.url, timeout=10) as c:
        for i in range(args.n):
            body = rng.choice(texts)
            if args.drift:
                body = " ".join(rng.choice(OFF_TOPIC) for _ in range(rng.randint(3, 6))) + " " + body
            r = c.post("/predict", json={"subject": "", "body": body})
            r.raise_for_status()
    print(f"sent {args.n} {'drifted ' if args.drift else ''}tickets to {args.url}")


if __name__ == "__main__":
    main()
