# Paper card — fill in on Day 1, keep updated all week

**Paper:** Bag of Tricks for Efficient Text Classification (Joulin et al., 2016) — https://arxiv.org/abs/1607.01759

## 1. Problem (one sentence, in the customer's words)
_e.g. "We need to sort incoming tickets into queues quickly and cheaply."_

## 2. Input → output
| | |
|---|---|
| Input | |
| Output | |
| Label set | |

## 3. Method (draw it, then write it)
- Representation of a text:
- Hidden layer:
- Output layer + loss:
- Tricks that make it fast (section 2.1 / 2.2):

## 4. Training recipe
| Setting | Paper value | Our value | Why different? |
|---|---|---|---|
| Hidden size h | 10 | | |
| Epochs | 5 | | |
| Learning rate | tuned from {0.05, 0.1, 0.25, 0.5}, linear decay | | |
| Optimiser | SGD | | |
| N-grams | unigrams + bigrams | | |
| Hash buckets | 10M (bigrams) | | |

## 5. Number to reproduce
| Dataset | Paper (Table 1) | Our result | Gap | Explained by |
|---|---|---|---|---|
| AG News, h=10 | 91.5 | | | |
| AG News, h=10 + bigrams | 92.5 | | | |

## 6. What the paper does NOT tell us (assumptions we made)
-

## 7. Domain adaptation plan
- Customer data:
- Baseline we must beat:
- Metric the customer cares about (and why):
- Risks (class imbalance, language, label noise):
