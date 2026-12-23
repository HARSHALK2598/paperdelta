"""Run one at a time, in this order:  pytest papers/word2vec -x"""
import pytest
import torch
from torch import nn

from core.trainer import fit
from papers.word2vec.data import GROUPS
from papers.word2vec.model import SkipGramNeg, SkipGramSoftmax, nearest

C = torch.tensor([0, 3, 3])
O = torch.tensor([1, 4, 2])
NEG = torch.tensor([[2, 2], [0, 1], [4, 0]])


def fixed(cls):
    """A 5-word, 3-dim model with known weights."""
    m = cls(5, 3)
    with torch.no_grad():
        for k, p in ((1, m.V.weight), (2, m.U.weight)):
            p.copy_(torch.sin(torch.arange(p.numel()).float() * k + k).view_as(p))
    return m


def test_1_parameters():
    m = SkipGramSoftmax(7, 4)
    assert {n: tuple(p.shape) for n, p in m.named_parameters()} == {"V.weight": (7, 4), "U.weight": (7, 4)}


def test_2_logits():
    out = fixed(SkipGramSoftmax).logits(C)
    row0 = torch.tensor([0.0376, 0.2621, 0.4658, 0.6324, 0.7486])
    row1 = torch.tensor([0.4120, 0.2937, 0.1519, -0.0019, -0.1556])
    torch.testing.assert_close(out, torch.stack([row0, row1, row1]), atol=1e-4, rtol=0)


def test_3_softmax_loss():
    loss = fixed(SkipGramSoftmax).loss(C, O)
    assert loss.shape == ()
    assert loss.item() == pytest.approx(1.7837807, abs=1e-5)


def test_4_negative_sampling_loss():
    loss = fixed(SkipGramNeg).loss(C, O, NEG)
    assert loss.shape == ()
    assert loss.item() == pytest.approx(2.3933754, abs=1e-5)


def test_5_negative_sampling_is_stable():
    m = fixed(SkipGramNeg)
    with torch.no_grad():
        m.V.weight.mul_(1000)
    loss = m.loss(C, O, NEG)
    loss.backward()
    assert loss.isfinite() and m.V.weight.grad.isfinite().all()


class Quadratic(nn.Module):
    """loss = w^2, so one SGD step with lr 0.1 maps w to 0.8 w."""

    def __init__(self, w):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(w)))

    def loss(self, scale):
        return scale * self.w ** 2


def test_6_fit_takes_correct_steps():
    m = Quadratic(1.0)
    losses = fit(m, lambda: (1.0,), torch.optim.SGD(m.parameters(), lr=0.1), steps=3)
    assert all(isinstance(x, float) for x in losses)
    assert losses == pytest.approx([1.0, 0.64, 0.4096])
    assert m.w.item() == pytest.approx(0.512)


def test_7_fit_clips_gradients():
    m = Quadratic(10.0)  # gradient is 20, clipped to 1
    fit(m, lambda: (1.0,), torch.optim.SGD(m.parameters(), lr=0.1), steps=1, max_grad_norm=1.0)
    assert m.w.item() == pytest.approx(9.9, abs=1e-4)


def test_8_nearest_is_cosine():
    vecs = torch.tensor([[1.0, 0.0], [9.0, 9.0], [0.1, 0.01], [-1.0, 0.0]])
    assert nearest(vecs, 0, 2).tolist() == [2, 1]


@pytest.mark.parametrize("cls,n_neg", [(SkipGramSoftmax, None), (SkipGramNeg, 5)])
def test_9_learns_word_groups(cls, n_neg):
    from papers.word2vec.run import train

    model, stoi, losses = train(cls, n_neg)
    assert sum(losses[-50:]) / 50 < losses[0] / 2
    itos = {i: w for w, i in stoi.items()}
    for words in GROUPS.values():
        near = {itos[int(i)] for i in nearest(model.V.weight.detach(), stoi[words[0]], 3)}
        assert len(near & set(words)) >= 2, f"{words[0]} -> {near}"
