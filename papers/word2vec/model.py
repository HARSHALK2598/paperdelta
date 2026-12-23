"""Skip-gram word2vec, twice.

Shapes:  B = batch size, W = vocab size, D = embedding dim, K = negatives
Do not use Python loops over B, W or K anywhere in this file.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SkipGramSoftmax(nn.Module):
    """P(o | c) = softmax over the whole vocabulary of u_w . v_c"""

    def __init__(self, vocab_size, dim):
        super().__init__()
        # TODO(you): two nn.Embedding tables, each (W, D):
        #   self.V  center vectors     self.U  outside vectors
        raise NotImplementedError

    def logits(self, center):
        """center: (B,) long  ->  (B, W), the score u_w . v_c for every word w"""
        # TODO(you)
        raise NotImplementedError

    def loss(self, center, outside):
        """center, outside: (B,) long  ->  scalar, mean over the batch"""
        # TODO(you)
        raise NotImplementedError


class SkipGramNeg(SkipGramSoftmax):
    """Same parameters, different objective: only `loss` changes."""

    def loss(self, center, outside, negatives):
        """center, outside: (B,), negatives: (B, K)  ->  scalar

        Negative of the objective in Mikolov et al. 2013b, eq. 4:
        SUM over the K negatives, MEAN over the batch.
        """
        # TODO(you). Prefer F.logsigmoid to log(sigmoid(x)): why?
        raise NotImplementedError


def nearest(vectors, index, k):
    """Indices (k,) of the k rows of `vectors` (W, D) with the highest cosine
    similarity to row `index`, best first, excluding `index` itself."""
    # TODO(you)
    raise NotImplementedError
