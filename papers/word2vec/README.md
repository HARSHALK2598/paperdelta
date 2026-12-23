# word2vec

**What changes:** the loss. Both models share the same parameters and the same training loop.

**Goal:** write one training loop, then run two objectives through it unchanged.

## 1. Read

1. [CS224N word2vec notes](https://web.stanford.edu/class/cs224n/readings/cs224n_winter2023_lecture1_notes_draft.pdf): the softmax model.
2. [Mikolov et al. 2013b](http://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality.pdf), sections 1–2.2. Eq. 2 is the first loss, eq. 4 the second.

Question: what is expensive about eq. 2, and what does eq. 4 do instead?

## 2. Shapes, on paper, before any code

B = batch, W = vocab, D = dim, K = negatives.

- `V(center)`, `U.weight`, and the product that gives `(B, W)`
- `U(outside)`, `U(negatives)`, and the products that give `(B,)` and `(B, K)`

## 3. Implement

From the repo root, `pytest papers/word2vec -x`. The tests are ordered:

| Tests | Write | In |
|---|---|---|
| 1–3 | `SkipGramSoftmax` | `model.py` |
| 4–5 | `SkipGramNeg.loss` | `model.py` |
| 6–7 | `fit` | `core/trainer.py` |
| 8–9 | `nearest`, then everything end to end | `model.py` |

Then see what it learned: `python -m papers.word2vec.run`

## 4. Break it on purpose

Predict the result first, then try it:

1. Delete `optimizer.zero_grad()`. Which test catches it, and why does training not simply crash?
2. In `run.py`, change the number of negatives from 5 to 1, then 20. What happens to the neighbours?
3. Find neighbours with `U` instead of `V`. Are they the same kind of neighbour?

## 5. Next day

Rewrite `fit` and `SkipGramNeg.loss` from memory in an empty file.

## Notes and results

_To be written once the implementation passes._
