# HotpotQA RAG comparison (200 dev questions)

## Overall

| Model | EM | F1 | SP recall@ctx | Both SP@ctx | MRR | SP recall@pool | Latency (s) |
|---|---|---|---|---|---|---|---|
| M1: Hybrid (BM25 + dense) | 51.0 | 60.6 | 91.2 | 82.5 | 96.4 | 98.2 | 0.721 |
| M2: Hybrid + query rewriting | 48.0 | 58.7 | 89.0 | 78.0 | 96.3 | 98.5 | 1.574 |
| M3: Hybrid + reranking | 49.5 | 59.8 | 94.5 | 89.0 | 98.0 | 98.2 | 1.410 |
| M4: Hybrid + rewriting + reranking | 49.5 | 59.8 | 94.8 | 89.5 | 98.0 | 98.5 | 2.261 |

## bridge questions (n=164)

| Model | EM | F1 | Both SP@ctx |
|---|---|---|---|
| M1 | 48.8 | 59.9 | 78.7 |
| M2 | 43.9 | 56.1 | 73.2 |
| M3 | 47.6 | 59.1 | 86.6 |
| M4 | 48.2 | 59.8 | 87.2 |

## comparison questions (n=36)

| Model | EM | F1 | Both SP@ctx |
|---|---|---|---|
| M1 | 61.1 | 63.7 | 100.0 |
| M2 | 66.7 | 70.3 | 100.0 |
| M3 | 58.3 | 62.7 | 100.0 |
| M4 | 55.6 | 60.0 | 100.0 |

## Pairwise F1 differences (paired bootstrap, 10000 resamples)

| Comparison | Diff (pts) | 95% CI | p | p (Holm) | Significant |
|---|---|---|---|---|---|
| M2 vs M1 | -1.89 | [-6.84, +2.96] | 0.4518 | 1.0000 | no |
| M3 vs M1 | -0.77 | [-6.19, +4.58] | 0.7790 | 1.0000 | no |
| M4 vs M1 | -0.72 | [-6.03, +4.60] | 0.7880 | 1.0000 | no |
| M3 vs M2 | +1.12 | [-5.25, +7.42] | 0.7364 | 1.0000 | no |
| M4 vs M2 | +1.17 | [-5.12, +7.36] | 0.7180 | 1.0000 | no |
| M4 vs M3 | +0.05 | [-2.90, +3.00] | 0.9830 | 1.0000 | no |

## Pairwise EM differences (paired bootstrap, 10000 resamples)

| Comparison | Diff (pts) | 95% CI | p | p (Holm) | Significant |
|---|---|---|---|---|---|
| M2 vs M1 | -3.00 | [-8.00, +2.00] | 0.2854 | 1.0000 | no |
| M3 vs M1 | -1.50 | [-7.00, +4.00] | 0.6512 | 1.0000 | no |
| M4 vs M1 | -1.50 | [-7.00, +4.00] | 0.6446 | 1.0000 | no |
| M3 vs M2 | +1.50 | [-5.00, +8.00] | 0.7096 | 1.0000 | no |
| M4 vs M2 | +1.50 | [-5.00, +7.50] | 0.7024 | 1.0000 | no |
| M4 vs M3 | +0.00 | [-3.00, +3.00] | 1.0000 | 1.0000 | no |

**Highest F1: M1 (Hybrid (BM25 + dense)).** Treat a difference as real only if its Holm-adjusted p < 0.05; otherwise the variants are statistically tied on this sample.

SP = supporting paragraphs. `Both SP@ctx` = both gold paragraphs were in the passages the reader saw; `SP recall@pool` = recall in the candidate pool before the final cut. Latency includes every LLM call (rewriting + answering), retrieval and reranking.