# Which RAG variant works best on HotpotQA?

A controlled comparison of four retrieval-augmented QA pipelines built only from open-source models.

| ID | Pipeline |
|----|----------|
| M1 | Hybrid retrieval: BM25 + dense (bge-base-en-v1.5) |
| M2 | Hybrid + LLM query rewriting (multi-hop decomposition into sub-queries) |
| M3 | Hybrid + cross-encoder reranking (bge-reranker-base) |
| M4 | Hybrid + rewriting + reranking |

Reader LLM (same for all four): any open chat model, e.g. Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct.

## How train and test are used

HotpotQA's official test answers are hidden, so:

- **Train split** is used for training/tuning only:
  1. `tune_on_train.py` chooses the BM25/dense fusion (method + weight alpha) and picks the reader's few-shot examples.
  2. `train_reranker.py` (optional) fine-tunes the cross-encoder on train questions, using the 8 distractor paragraphs as hard negatives.
- **Dev split** (7,405 questions, distractor setting) is the held-out **test set**. Nothing is tuned on it.

**Corpus.** The retrieval corpus is all paragraphs (2 gold + 8 distractors each) pooled from every evaluated dev question. With `--n_dev 1000` that's about 10,000 passages, so each question has to find its 2 gold paragraphs among roughly 10,000. That's much harder than the per-question distractor setting and much cheaper than the 5M-paragraph fullwiki corpus. Keep `n_dev` the same across runs you compare, because corpus size changes difficulty.

## Keeping the comparison fair

- Same corpus, retriever, reader model, prompt and few-shot examples for all four variants.
- Same number of passages given to the reader (`k_context`, default 5). Reranking and rewriting change *which* passages are passed, not *how many*.
- M2 and M4 use the **identical** rewrites per question: they're generated once and shared.
- M3 and M4 rerank a candidate pool of the same size (`k_candidates`, default 30). The reranker always scores against the original question.
- Rewriting always keeps the original question as one of the queries. Sub-query results are merged round-robin, which guarantees the second-hop paragraph found by a single sub-query isn't drowned out. `--rewrite_merge rrf` is available as an ablation.
- Greedy decoding (temperature 0), so runs are reproducible.

## Setup

```bash
pip install -r requirements.txt
python tests/test_smoke.py           # 5-second check with stub models, no downloads
```

A GPU is strongly recommended. The fastest route is serving the reader with vLLM:

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192     # separate terminal
```

For a quick CPU/Mac run, use Ollama (`ollama serve`, then `--llm_backend openai --llm_base_url http://localhost:11434/v1 --llm_model qwen2.5:7b-instruct`). You can also use `--llm_backend hf` to load the model directly with transformers.

## Running the experiment

```bash
# 1. "Training": tune fusion + choose few-shot examples on train (no LLM needed)
python tune_on_train.py --n_train 500

# 1b. optional: fine-tune the reranker on train (~30-60 min on one GPU for 20k questions)
python train_reranker.py --n_train 20000 --out_dir outputs/reranker-hotpot

# 2. Test all four variants on dev
python run_eval.py --n_dev 1000 --llm_backend openai --llm_model Qwen/Qwen2.5-7B-Instruct \
    --workers 8 --out_dir outputs/qwen7b

# 3. Compare, with significance tests
python compare.py --out_dir outputs/qwen7b
```

`run_eval.py` resumes automatically if it's interrupted. Every setting in `rag/config.py` is a flag (for example `--k_context 3`, `--dense_model intfloat/e5-base-v2 --query_prefix "query: " --doc_prefix "passage: "`, `--models M1,M3`).

**Cost.** Each question needs 1 rewrite call (shared by M2 and M4) plus 4 reader calls. 1,000 questions means about 5,000 LLM calls: roughly 10–20 minutes with vLLM on one A100/4090 for a 7B model, and hours on CPU.

## Output

`outputs/<run>/M1.jsonl` … `M4.jsonl` contain one record per question: prediction, gold answer, EM/F1, retrieved titles, rewrites, retrieval metrics and latency.

`compare.py` writes `summary.md` and `summary.json` with:

- **Answer quality:** EM and F1 (official HotpotQA normalisation, overall and split into bridge vs comparison questions).
- **Retrieval quality:** supporting-paragraph recall in the reader's context, the share of questions with *both* gold paragraphs in context (the key multi-hop number), MRR, and recall in the candidate pool.
- **Cost:** mean end-to-end latency per question.
- **Significance:** a paired bootstrap for each of the 6 model pairs on F1 and EM, giving a 95% CI and a Holm-corrected p-value. With 1,000 questions, F1 differences below about 1.5–2 points are usually *not* significant. Don't declare a winner on those.

## Suggested write-up

1. Main table (overall EM/F1, Both-SP@ctx, latency) for M1–M4.
2. Bridge vs comparison breakdown. Rewriting usually helps bridge questions most, because decomposition surfaces the second-hop paragraph.
3. Pairwise significance table.
4. Ablations worth running: the fine-tuned vs off-the-shelf reranker; `k_context` 3/5/10; `--rewrite_merge rrf`; a second reader LLM (e.g. Llama-3.1-8B) to check that the ranking of M1–M4 holds across readers.
5. Error analysis: sample questions where M4 is right and M1 is wrong (and vice versa) from the JSONL files.

## Project layout

```
rag/data.py        HotpotQA loading (HF hub or official JSON), pooled corpus
rag/retrievers.py  BM25, dense, hybrid fusion (weighted / RRF), multi-query merging
rag/rewriter.py    LLM query decomposition (M2, M4)
rag/reranker.py    cross-encoder reranking (M3, M4)
rag/reader.py      answer generation prompt + answer cleaning
rag/llm.py         transformers and OpenAI-compatible (vLLM/Ollama) backends
rag/pipeline.py    the four variants + resumable experiment runner
rag/metrics.py     official EM/F1, retrieval metrics
tune_on_train.py   fusion tuning + few-shot selection on train
train_reranker.py  reranker fine-tuning on train
run_eval.py        run M1-M4 on dev
compare.py         tables + paired bootstrap significance tests
```

If the Hugging Face dataset fails to load, download the official files (`hotpot_dev_distractor_v1.json`, `hotpot_train_v1.1.json`) from the HotpotQA website and pass `--dev_path` / `--train_path`.
