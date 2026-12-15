"""Generate data/sample_tickets.csv: synthetic support tickets for offline runs and CI.

These are template-made, NOT real tickets. Use them to check the pipeline runs;
use params.yaml data.source=tickets for real results.
"""
import random
from pathlib import Path

import pandas as pd

QUEUES = {
    "Technical Support": (
        ["App crashes on startup", "Error 500 when saving", "Login button not responding", "Sync failing"],
        ["the application crashes every time I open the dashboard",
         "I get an internal server error after the update",
         "the mobile app freezes when uploading files", "our integration returns a timeout error since yesterday"],
    ),
    "Billing and Payments": (
        ["Charged twice", "Invoice question", "Refund for last month", "Payment declined"],
        ["my credit card was charged twice for the same subscription", "the invoice amount does not match our plan",
         "please refund the payment for the cancelled month", "the payment failed although my card is valid"],
    ),
    "Customer Service": (
        ["Change my account email", "Feedback on support", "Need help with my order", "Account update"],
        ["I would like to update the contact details on my account", "I want to share feedback about my last call",
         "can someone help me understand the status of my request", "please change the owner of our account"],
    ),
    "Product Support": (
        ["How to export reports", "Feature question", "Setting up dashboards", "Using the API"],
        ["how do I export the monthly report to excel", "is it possible to schedule reports automatically",
         "what is the best way to configure user roles",
         "where can I find the documentation for the reporting feature"],
    ),
    "IT Support": (
        ["VPN not connecting", "Laptop setup", "Password reset", "Printer offline"],
        ["the company vpn disconnects every few minutes", "I need my new laptop configured with office software",
         "please reset my network password I am locked out", "the office printer shows offline for all users"],
    ),
    "Sales and Pre-Sales": (
        ["Pricing for enterprise", "Request a demo", "Volume discount", "Upgrade options"],
        ["we are evaluating your product for 200 users and need pricing",
         "could we schedule a demo for our team next week",
         "do you offer discounts for annual contracts", "what does the premium plan include compared to standard"],
    ),
}
OPENERS = ["Hello,", "Hi team,", "Dear support,", "Good morning,", ""]
CLOSERS = ["Thanks.", "Regards.", "Please advise.", "This is urgent.", ""]


def main(n_per_queue=200, seed=7):
    rng = random.Random(seed)
    rows = []
    for queue, (subjects, bodies) in QUEUES.items():
        for _ in range(n_per_queue):
            text = " ".join(x for x in [rng.choice(subjects), rng.choice(OPENERS), rng.choice(bodies),
                                        rng.choice(bodies) if rng.random() < 0.3 else "", rng.choice(CLOSERS)] if x)
            rows.append({"text": text, "label": queue})
    Path("data").mkdir(exist_ok=True)
    pd.DataFrame(rows).sample(frac=1, random_state=seed).to_csv("data/sample_tickets.csv", index=False)
    print(f"wrote {len(rows)} synthetic tickets to data/sample_tickets.csv")


if __name__ == "__main__":
    main()
