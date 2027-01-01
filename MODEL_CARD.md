# Model card: TinyLM-M4 v0.1

**Model:** 105,472-parameter decoder-only causal Transformer.  
**Owner:** Kulraj Singh Sabharwal / Kulraj69.  
**Version:** v0.1 (January 2027).  
**Training:** From random initialization; NumPy CPU on Apple M4, no external model API.  
**Artifacts:** Model weights, optimizer state, character vocabulary, data splits, logs and evaluation are in this repository.

## Intended use

Educational experiments in next-character modeling, manual backpropagation, causal attention, optimization and checkpoint transfer. It is not an instruction-tuned model or a production system.

## Evaluation

- Held-out validation: 400 distinct synthetic sentences, shared templates and vocabulary.
- Non-overlapping validation windows: 22,560 characters.
- Cross-entropy: 1.06198 nats/character.
- Perplexity: 2.89210.
- Smoothed bigram baseline perplexity: 5.76542 on the same windows.
- Validation guided experiment selection; no independent external test set.
- Causality check maximum earlier-logit difference: 0.0.
- Checkpoint finiteness: passed.

## Limitations and risks

- Experimental synthetic template corpus, not broad English or domain expertise.
- Character-level 32-symbol vocabulary and 48-character context; unsupported characters map to space during generation.
- Samples contain malformed words, incoherence and repetition; no truthfulness, safety or instruction-following evaluations.
- Repeated training windows, shared templates and vocabulary limit generalization claims.
- No independent test, no downstream benchmarks, no native GPU run or GPU benchmark.
- Do not use for medical, legal, financial, scientific or other consequential decisions.

The repository deliberately includes failed learning-rate experiments and actual unedited generated outputs.
