"""A tiny synthetic corpus (provided: nothing to implement here).

Words of the same kind appear in the same kinds of sentence, so a working
word2vec must place them near each other. No downloads, runs in seconds.
"""
import random
import torch

GROUPS = {
    "animal": ["cat", "dog", "horse", "rabbit"],
    "drink": ["tea", "coffee", "milk", "juice"],
    "city": ["paris", "tokyo", "delhi", "cairo"],
}
TEMPLATES = [
    "the {animal} chased another {animal} across the field",
    "a furry {animal} slept beside the {animal}",
    "she poured hot {drink} into a cup",
    "he ordered a glass of {drink} or {drink}",
    "they flew to {city} from {city} by plane",
    "the mayor of {city} opened an airport",
]


def make_corpus(n_sentences=3000, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n_sentences):
        words = rng.choice(TEMPLATES).split()
        out.append([rng.choice(GROUPS[w[1:-1]]) if w[0] == "{" else w for w in words])
    return out


def build_vocab(corpus):
    words = sorted({w for sent in corpus for w in sent})
    return {w: i for i, w in enumerate(words)}


def make_pairs(corpus, stoi, window=2):
    """All (center, outside) index pairs, as two LongTensors of shape (N,)."""
    c, o = [], []
    for sent in corpus:
        for i, w in enumerate(sent):
            for j in range(max(0, i - window), min(len(sent), i + window + 1)):
                if j != i:
                    c.append(stoi[w])
                    o.append(stoi[sent[j]])
    return torch.tensor(c), torch.tensor(o)


def batcher(centers, outsides, vocab_size, batch_size, n_neg=None, seed=0):
    """Return get_batch(). With n_neg set, each batch also has negatives (B, K).

    Negatives are drawn from unigram_count ** 0.75, as in the paper (sec 2.2).
    """
    g = torch.Generator().manual_seed(seed)
    probs = torch.bincount(outsides, minlength=vocab_size).float() ** 0.75

    def get_batch():
        ix = torch.randint(len(centers), (batch_size,), generator=g)
        batch = (centers[ix], outsides[ix])
        if n_neg is not None:
            neg = torch.multinomial(probs, batch_size * n_neg, replacement=True, generator=g)
            batch += (neg.view(batch_size, n_neg),)
        return batch

    return get_batch
