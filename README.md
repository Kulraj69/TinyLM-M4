# TinyLM-M4 v0.1

**A 105,472-parameter GPT-style language model pretrained from random weights on an Apple M4 Mac mini, using NumPy and hand-derived backpropagation.**

This is a learning and reproducibility experiment: how much can a miniature causal Transformer learn without a pretrained model, a rented GPU, or an external inference API? The repository includes the actual final checkpoint, optimizer state, training data, code, attempted runs and evaluation.

> **Scope:** v0.1 was trained on CPU. MLX was installed but Metal was unavailable in the execution session. The dataset is original synthetic astronomy-themed text; it is not a general-language corpus or a reliable astronomy source. Generated text is still visibly imperfect.

## Results

| Metric | Measured result |
|---|---:|
| Trainable parameters | 105,472 |
| Optimizer updates in selected run | 8,500 |
| Sampled character positions (including repetitions) | 6,528,000 |
| Initial sampled validation loss | 3.4866 |
| Final sampled validation loss | 1.0629 |
| Sampled validation loss reduction | 69.5% |
| Final non-overlapping validation loss | 1.0620 nats/character |
| Final validation perplexity | 2.8921 |
| Smoothed bigram baseline perplexity (same held-out tokens) | 5.7654 |
| Selected training phase timing | ~37.6 s |
| Rented GPU/API spend | 0 |

![Actual validation curves from selected training and alternative experiments](docs/validation-loss.svg)

The timing is the recorded phase-relative timing from two selected runs, not total wall-clock development time, a GPU throughput benchmark, or a claim about general-language performance.

## Quick start

Clone this repository, install NumPy, then run the included checkpoint.

```sh
git clone https://github.com/Kulraj69/TinyLM-M4.git
cd TinyLM-M4
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python train.py --out model --generate "The telescope " --temperature 0.6 --new 60
python evaluate.py model
python train.py --check-grad
```

If using the original Mac's installed environment, substitute `/opt/homebrew/bin/python3.14` for `python`.

An actual unedited generated sample at temperature 0.6:

```text
The telescope passears n the sky.
The te s tudine ne s the scon.
At It sth
```

It learns character patterns and local syntax, but not fluent English or factual reasoning.

## Architecture

```mermaid
flowchart TD
 A["Character IDs: batch × 48"] --> B["Token + learned position embeddings: width 64"]
 B --> C["Decoder block 1: pre-norm, 4-head causal attention, residual, ReLU MLP, residual"]
 C --> D["Decoder block 2: same structure"]
 D --> E["Final layer normalization"]
 E --> F["Linear output: 32 character logits"]
 F --> G["Next-character cross-entropy"]
 G --> H["Manual backpropagation + clipped AdamW update"]
 H -. updates weights .-> B
```

| Configuration | Value |
|---|---:|
| Vocabulary | 32 characters |
| Context | 48 characters |
| Hidden width | 64 |
| Blocks | 2 |
| Attention heads | 4 (16 dimensions each) |
| MLP width | 256 |
| Precision | FP32 |
| Batch (selected run) | 16 |
| Optimizer | AdamW |

## Reproduce training from scratch

```sh
python train.py --steps 3500 --batch 16 --lr .00015 --eval-every 350 --out reproduced
python train.py --steps 5000 --batch 16 --lr .00005 --eval-every 500 --out reproduced --resume
python evaluate.py reproduced
```

The continuation restores weights and AdamW moments, but starts a newly seeded sampling phase rather than exactly replaying an uninterrupted run. Floating-point results and timings may vary by platform.

## Repository guide

- [Training methodology](docs/TRAINING.md): data, forward pass, gradients, optimizer, schedules, experiment selection.
- [Model card](MODEL_CARD.md): intended use, evaluation, limitations and risks.
- [train.py](train.py), [evaluate.py](evaluate.py): complete implementation and evaluation.
- [model/checkpoint.npz](model/checkpoint.npz): selected weights, AdamW moments and update counter.
- [model/metrics.csv](model/metrics.csv), [model/evaluation.json](model/evaluation.json): observed selected-run metrics and final evaluation.
- [model/samples.json](model/samples.json): raw generated examples at four temperatures.
- [model/config.json](model/config.json), [model/train.txt](model/train.txt), [model/validation.txt](model/validation.txt): exact model config and data.
- [experiments/](experiments/): alternative experiments, including failed high-learning-rate continuation.
- [gradient-check.log](gradient-check.log): finite-difference numerical verification.
- [docs/CHECKSUMS.sha256](docs/CHECKSUMS.sha256): checkpoint and dataset integrity.

## What's next

The 10M-parameter MLX project is a separate, planned experiment on real text. It is not part of this model release, and no results from it are claimed here. Before renting GPU compute, benchmark native Metal execution, train on real text using BPE, and measure held-out language modeling performance and generation speed.

**Version:** v0.1 — January 2027.
