# How TinyLM-M4 v0.1 was trained

## 1. Environment

- Apple M4 Mac mini, 16 GB unified memory.
- Python 3.14 and NumPy 1.26.4; float32 matrices. CPU execution.
- MLX/Metal initialization failed in the execution session, so no GPU utilization is claimed.
- All parameters initialized randomly, normally distributed with standard deviation 0.02. No pretrained checkpoint, external API or fine-tuning.

## 2. Data and tokenizer

The corpus generator enumerates 5 original sentence templates × 10 objects × 10 verbs × 8 location phrases = 4,000 distinct sentences. It shuffles with NumPy seed 41, then splits 90/10 before concatenating. There are 3,600 training sentences (203,427 characters) and 400 held-out sentences (22,573 characters). The character vocabulary contains 32 symbols, including whitespace and punctuation; it was derived from the combined corpus. No held-out character sequence is used to update weights, but shared templates/vocabulary and use of combined vocabulary mean this is not a strict external-domain benchmark. Some combinations are nonsensical, and no factual knowledge should be inferred.

Each optimizer update selects 16 random starting positions from the train sequence. Inputs are 48 consecutive character IDs; targets are the same sequence shifted one position. Overlapping windows and repeated text are allowed. A character token is not comparable to a BPE token.

## 3. Forward computations

For input IDs x, the initial representation is token[x] + position[:T]. Both Transformer blocks use pre-normalization. For each head of width 16:

- Compute Q, K, V with one projection of the normalized input.
- Compute attention weights softmax(Q Kᵀ / sqrt(16) + causal mask).
- Combine heads, apply an output projection, and add the residual.
- Apply a normalized 64 → 256 → 64 ReLU feed-forward network and add the residual.

Final layer normalization and a separate linear projection produce 32 logits per input position. Mean negative log probability of the next character is the training objective. Layer normalization has no learned gain/bias; there are no linear biases. Parameter count:

| Component | Weights |
|---|---:|
| Token embedding | 2,048 |
| Learned position embedding | 3,072 |
| Output projection | 2,048 |
| QKV projection per block | 12,288 |
| Attention output projection per block | 4,096 |
| MLP up projection per block | 16,384 |
| MLP down projection per block | 16,384 |
| Total two blocks | 98,304 |
| Grand total | 105,472 |

## 4. Backpropagation and optimization

The derivatives of softmax, cross-entropy, layer normalization, attention Q/K/V, ReLU, linear projections and lookup embeddings are manually implemented in NumPy. Global gradient norm is clipped at 1. AdamW tracks first and second moments (beta1 0.9, beta2 0.999, epsilon 1e-8), bias correction and weight decay 0.01. A 20-step warmup applies for the beginning of training; a cosine schedule decays the learning rate toward 25% of its base within each phase.

Selected training schedule:

| Phase | Steps | Base LR | Batch | Sampled positions |
|---|---:|---:|---:|---:|
| Initial run | 3,500 | 0.00015 | 16 | 2,688,000 |
| Continued | 5,000 | 0.00005 | 16 | 3,840,000 |
| Total | 8,500 | — | — | 6,528,000 |

The model is initialized using seed 17. The training batch RNG is seeded with 123 + starting update count. Checkpoints store the model arrays, AdamW moments and optimizer step; they allow a deterministic new continuation phase, not an exact restart of mid-phase batching. Training and sampled validation losses are evaluated over 12 fixed-seed random batches; validation does not generate gradients.

## 5. Experiments and selection

| Experiment | Updates | Base LR | Batch | Final sampled validation loss |
|---|---:|---:|---:|---:|
| High LR initial | 400 | 0.002 | 8 | 1.9164 |
| Medium LR initial | 2,400 | 0.0007 | 8 | 1.6898 |
| Lower LR initial | 3,500 | 0.00015 | 16 | 1.2767 |
| Higher LR continuation from 3,500 | 4,000 more | 0.00025 | 16 | 2.4507 |
| Selected lower LR continuation from 3,500 | 5,000 more | 0.00005 | 16 | 1.0629 |

The high-LR continuation is retained in the records rather than omitted; it worsened validation despite more updates. These are exploratory runs, not a controlled hyperparameter ablation. Learning rate and batch size changed together in several comparisons. The same held-out set guided checkpoint/schedule selection; there is no independent test set.

## 6. Evaluation and numerical checks

The final evaluation walks 22,560 held-out characters in non-overlapping windows of 48, compared against a smoothed bigram estimated only from training data. Cross-entropy of 1.0620 corresponds to exp(1.0620) = 2.8921 perplexity, vs bigram 5.7654. Initial/final fixed-sample validation losses are 3.4866 and 1.0629.

Finite-difference checks cover all parameter groups of a small two-block model. A separate causality check confirms changing later input IDs has zero effect on earlier logits. Checkpoint arrays and optimizer moments are finite. The local Accelerate-backed NumPy build emitted matmul floating-point status warnings on finite values; representative matrix products matched einsum, and finite logits/gradients are explicitly checked.

The timing field is relative to each phase. Approx. 15.9 s for phase 1 and 21.7 s for phase 2, including sampled evaluations/checkpoints before the final report, excluding setup, other experiments and the final save. Not a comprehensive throughput benchmark.

## 7. Inference and transfer

Sampling uses temperature-scaled softmax with a seeded NumPy generator, a sliding context of 48, and no KV cache. The fixed outputs illustrate fluent fragments, broken words and repetitions. The NPZ uses numeric arrays without pickle. The fixed logits fixture enables a later backend-port parity check. A different-sized network cannot directly load these weights without an explicit transfer strategy.
