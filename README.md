# paperdelta

**A minimal PyTorch core where each research paper is a small, tested, measured change.**

Most papers change one part of a skeleton that otherwise stays the same:

**batch → model → loss → update loop**

This repo keeps the skeleton in `core/` and implements each paper as a delta on top of it. For every paper, the first question is: *which part changed?*

## Papers

| Paper | What changes | Status |
|---|---|---|
| [word2vec](papers/word2vec) (softmax, then negative sampling) | Loss | In progress |
| GPT-2 style transformer | Model | Planned: becomes the baseline |
| RoPE | Position encoding | Planned |
| RMSNorm | Normalization | Planned |
| SwiGLU | Feed-forward layer | Planned |
| LoRA | Model (low-rank updates) | Planned |
| DPO | Batch and loss | Planned |

## Planned study: what actually changed since GPT-2?

Start from one small GPT, swap one component at a time, and measure the effect.

- Parameter count and training budget matched across variants
- At least 3 random seeds per variant
- Loss, speed and memory reported, including changes that did not help

Results at this scale describe small models, not frontier ones.

## Layout

```
core/            the shared training loop
papers/<name>/   one folder per paper: model, data, tests, notes
PLAN.md          learning plan and reading list
```

## Run

```bash
pip install -r requirements.txt
pytest papers/word2vec -x
```

Tests fail until the corresponding code is written; the table above shows what is done.
