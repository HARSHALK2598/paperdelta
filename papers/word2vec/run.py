"""Train both models on the toy corpus:  python -m papers.word2vec.run"""
import torch
from core.trainer import fit
from papers.word2vec.data import GROUPS, batcher, build_vocab, make_corpus, make_pairs
from papers.word2vec.model import SkipGramNeg, SkipGramSoftmax, nearest


def train(cls, n_neg=None, steps=1500, dim=16, seed=0):
    torch.manual_seed(seed)
    corpus = make_corpus()
    stoi = build_vocab(corpus)
    c, o = make_pairs(corpus, stoi)
    model = cls(len(stoi), dim)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = fit(model, batcher(c, o, len(stoi), 256, n_neg), opt, steps)
    return model, stoi, losses


if __name__ == "__main__":
    for cls, n_neg in [(SkipGramSoftmax, None), (SkipGramNeg, 5)]:
        model, stoi, losses = train(cls, n_neg)
        itos = {i: w for w, i in stoi.items()}
        print(f"\n{cls.__name__}: loss {losses[0]:.2f} -> {sum(losses[-50:]) / 50:.2f}")
        for words in GROUPS.values():
            near = nearest(model.V.weight.detach(), stoi[words[0]], 3)
            print(f"  {words[0]:6s} -> {[itos[int(i)] for i in near]}")
