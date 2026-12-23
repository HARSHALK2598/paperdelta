# Learning plan: CS224N → CS336, implementation first

Extracted from the [Winter 2026 CS224N site](https://web.stanford.edu/class/cs224n/) and its assignment files.

**The idea.** Most papers change one slot in a skeleton that stays the same:

| Slot | Word2vec | GPT | LoRA | DPO |
|---|---|---|---|---|
| Batch | center, outside, negatives | token windows | token windows | chosen + rejected pairs |
| Model | two embedding tables | transformer | **transformer + low-rank deltas** | transformer (+ frozen copy) |
| Loss | **negative sampling** | cross-entropy | cross-entropy | **log-ratio preference loss** |
| Update loop | same | same | same | same |

So the loop is written once, in `core/`, and for each paper the first question is: *which slot changed?*

**Each unit:** skim the paper → name the slot that changed → write tensor shapes on paper →
list the tests and the bug each one catches → write the tests →
implement until they pass → plant bugs to check the tests → next day, rewrite the key part from a blank file.

Course assignment solutions stay in `private/`, which git ignores. Only my own implementations are published here.

## Units

| # | When | Build | Core papers | Official work |
|---|---|---|---|---|
| 1 | Dec 23 – Jan 1 | Training loop, word2vec twice | word2vec [1](http://arxiv.org/pdf/1301.3781.pdf), [2](http://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality.pdf); [GloVe](http://nlp.stanford.edu/pubs/glove.pdf) | [A1](https://web.stanford.edu/class/cs224n/assignments_w26/a1.zip); A2 Q1 |
| 2 | Jan 2 – 10 | Backprop by hand, Adam, dropout, dependency parser | [Backprop notes](https://web.stanford.edu/class/cs224n/readings/gradient-notes.pdf), [Adam](https://arxiv.org/pdf/1412.6980.pdf), [Chen & Manning](https://nlp.stanford.edu/pubs/emnlp2014-depparser.pdf) | A2 Q2–3: [handout](https://web.stanford.edu/class/cs224n/assignments_w26/a2.pdf), [code](https://web.stanford.edu/class/cs224n/assignments_w26/a2.zip) |
| 3 | Jan 11 – 24 | **GPT-2 style transformer** (most important unit) | [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [LayerNorm](https://arxiv.org/pdf/1607.06450.pdf), [vanishing gradients](https://arxiv.org/pdf/1211.5063.pdf) | A3: [handout](https://web.stanford.edu/class/cs224n/assignments_w26/a3.pdf), [code](https://web.stanford.edu/class/cs224n/assignments_w26/a3.zip) |
| 4 | Jan 25 – Feb 5 | Load real GPT-2 weights, fine-tune, write Adam | [BERT](https://arxiv.org/pdf/1810.04805.pdf), [Llama 3](https://arxiv.org/abs/2407.21783) (skim) | Default project, part 1: [handout](https://web.stanford.edu/class/cs224n/project/DFP_Instructions.pdf), [code](https://github.com/stanfordnlp/cs224n_gpt) |
| 5 | Feb 6 – 15 | **Papers as small diffs:** RoPE, LoRA, DPO on your own GPT | [RoPE](https://arxiv.org/abs/2104.09864), [LoRA](https://arxiv.org/abs/2106.09685), [DPO](https://arxiv.org/abs/2305.18290) | Default project, part 2 (extensions) |
| 6 | Feb 16 – 21 | Evaluation; sampling and self-consistency | [MMLU](https://arxiv.org/abs/2009.03300), [CoT](https://arxiv.org/abs/2201.11903), [Self-consistency](https://arxiv.org/abs/2203.11171), [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | A4: [handout](https://web.stanford.edu/class/cs224n/assignments_w26/a4.pdf), [code](https://web.stanford.edu/class/cs224n/assignments_w26/a4.zip) |
| 7 | Feb 22 – 28 | BPE tokenizer; rebuild the transformer without `nn.Linear` | [BPE](https://arxiv.org/pdf/1508.07909) | Start [CS336 A1](https://github.com/stanford-cs336/assignment1-basics) |

If time runs short, cut unit 6, then the A2 parser. Never cut unit 3.

## What each CS224N assignment asks you to code

- **A1** (notebook): co-occurrence matrix, SVD, exploring pretrained vectors. Little PyTorch.
- **A2**: `parser_transitions.py` (parse step, minibatching), `parser_model.py` (layers, embedding lookup, forward), `run.py` (optimizer, train step).
- **A3** `model_solution.py`: `MLP`, `CausalAttention`, `DecoderBlock`, `Transformer.forward`, `generate`, `get_loss_on_batch`. Has unit tests. Bonus: lower the 100-step loss.
- **A4**: GSM8K benchmarking, LLM-as-judge, red-teaming. It calls course-provided models billed to Google Cloud credits, so outside Stanford you will probably need to substitute your own models.
- **Default project**: attention, GPT-2 layer, Adam `step()`, sentiment classifier; then paraphrase detection and sonnet generation. Needs a GPU for training.

## Why this prepares you for CS336

CS336 A1 has you write the BPE tokenizer, Linear, Embedding, RMSNorm, SwiGLU, RoPE, attention, cross-entropy, AdamW,
LR schedule, gradient clipping, data loading and checkpointing yourself, with very little scaffolding.
CS336 A2 covers profiling, mixed precision, FlashAttention-2 and distributed training. Units 1–4 cover the
concepts behind most of A1; unit 7 removes the remaining PyTorch help.

## Lectures

Current videos are Stanford-only. Free: [Spring 2024 playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D).
2026 slides are linked from the course schedule.

## Optional reading, outside the implementation path

Agents and RAG (ReAct, RAG, Toolformer), interpretability, social impact, multimodality (Chameleon, Transfusion).
The full lists are in the course schedule.
