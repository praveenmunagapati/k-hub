"""fastText classifier (Joulin et al., 2016, section 2, Figure 1).

Look up an embedding for every word / bigram id, average them into one
hidden vector of size h, then apply a linear layer and softmax.
That is the whole model: no convolution, no recurrence.
"""
import torch
from torch import nn


class FastText(nn.Module):
    def __init__(self, num_embeddings: int, dim: int, num_classes: int):
        super().__init__()
        self.embedding = nn.EmbeddingBag(num_embeddings, dim, mode="mean")
        self.fc = nn.Linear(dim, num_classes)
        r = 1.0 / dim
        self.embedding.weight.data.uniform_(-r, r)
        self.fc.weight.data.zero_()
        self.fc.bias.data.zero_()

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        # ids: all token ids of the batch, concatenated (1-D)
        # offsets: start position of each text inside `ids`
        return self.fc(self.embedding(ids, offsets))  # logits; softmax is in the loss


def collate(batch_ids: list[list[int]]):
    """Pack a list of id lists into the (ids, offsets) pair EmbeddingBag wants."""
    offsets = [0]
    for ids in batch_ids[:-1]:
        offsets.append(offsets[-1] + len(ids))
    flat = [i for ids in batch_ids for i in ids]
    return torch.tensor(flat, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)
