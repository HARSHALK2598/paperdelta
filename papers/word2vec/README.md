# word2vec

**What changes:** the loss. Softmax and negative sampling share the same parameters and the same training loop.

## Read

1. [CS224N word2vec notes](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf): the softmax model.
2. [Mikolov et al. 2013b](http://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality.pdf), sections 1–2.2. Eq. 2 is the first loss, eq. 4 the second.

## Build

- [ ] Shapes written out for both losses
- [ ] Test list: what each test checks, and the bug it would catch
- [ ] A small corpus and (center, outside) pairs
- [ ] Skip-gram with softmax loss
- [ ] Training loop in `core/`, with no word2vec-specific code in it
- [ ] Skip-gram with negative sampling, trained by the same loop
- [ ] Nearest neighbours, to see what was learned
- [ ] Planted bugs: every one is caught by a test

## Shapes

## Test list

| Test | Bug it catches |
|---|---|

## Results and notes
