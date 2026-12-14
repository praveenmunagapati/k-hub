import torch

from src.features import Featurizer, stable_hash, tokenize
from src.model import FastText, collate


def test_tokenize_lowercases_and_splits():
    assert tokenize("Charged TWICE, again!") == ["charged", "twice", "again"]


def test_hash_is_stable_across_processes():
    # Fixed value: if this changes, saved models silently break.
    assert stable_hash("charged twice") == 3877460733


def test_bigrams_are_added_after_vocab():
    f = Featurizer.fit(["refund my payment", "refund my order"], ngrams=2, min_count=1, buckets=100)
    ids = f.transform_one("refund my payment")
    assert len(ids) == 3 + 2  # 3 words + 2 bigrams
    assert all(i > len(f.vocab) for i in ids[3:])
    assert max(ids) < f.num_embeddings


def test_unknown_words_map_to_zero():
    f = Featurizer.fit(["hello world"], ngrams=1, min_count=1)
    assert f.transform_one("zzz") == [0]
    assert f.transform_one("") == [0]


def test_model_output_shape():
    m = FastText(num_embeddings=50, dim=10, num_classes=4)
    ids, offsets = collate([[1, 2, 3], [4], [5, 6]])
    assert m(ids, offsets).shape == (3, 4)


def test_collate_offsets():
    ids, offsets = collate([[1, 2, 3], [4], [5, 6]])
    assert offsets.tolist() == [0, 3, 4]
    assert torch.equal(ids, torch.tensor([1, 2, 3, 4, 5, 6]))
