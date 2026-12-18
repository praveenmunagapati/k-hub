"""Text -> integer ids, as described in fastText section 2.

Each text becomes a bag of ids:
  * one id per known word (vocabulary built from the training set only), and
  * one id per word bigram, hashed into a fixed number of buckets
    (the "hashing trick", section 2.2), placed after the vocabulary ids.
"""
import json
import re
import zlib
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def stable_hash(s: str) -> int:
    # Python's built-in hash() changes between processes, so a model trained
    # today would map bigrams to different rows tomorrow. crc32 is stable.
    return zlib.crc32(s.encode("utf-8"))


class Featurizer:
    UNK = 0  # id 0 is reserved for unknown words

    def __init__(self, vocab: dict[str, int], ngrams: int = 2, buckets: int = 200_000):
        self.vocab = vocab
        self.ngrams = ngrams
        self.buckets = buckets

    @classmethod
    def fit(cls, texts, ngrams=2, min_count=2, buckets=200_000):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = sorted(w for w, c in counts.items() if c >= min_count)
        vocab = {w: i + 1 for i, w in enumerate(words)}
        return cls(vocab, ngrams, buckets)

    @property
    def num_embeddings(self) -> int:
        extra = self.buckets if self.ngrams >= 2 else 0
        return len(self.vocab) + 1 + extra

    def transform_one(self, text: str) -> list[int]:
        toks = tokenize(text)
        ids = [self.vocab.get(t, self.UNK) for t in toks]
        if self.ngrams >= 2:
            offset = len(self.vocab) + 1
            ids += [offset + stable_hash(a + " " + b) % self.buckets for a, b in zip(toks, toks[1:])]
        return ids or [self.UNK]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab, "ngrams": self.ngrams, "buckets": self.buckets}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["vocab"], d["ngrams"], d["buckets"])
