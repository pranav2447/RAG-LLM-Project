"""Use the TRAIN split to tune the hybrid retriever and pick reader few-shot examples.

No dev data is touched here, so the dev comparison stays clean.
  * grid-searches fusion method + alpha (alpha=0 is BM25-only, alpha=1 is dense-only)
    on "both supporting paragraphs in top-k_context" - retrieval only, no LLM needed
  * stores the best setting + a few train examples for the reader prompt in tuned.json

    python tune_on_train.py --n_train 500
"""
import json
import os

import numpy as np

from rag.build import build_retrievers
from rag.config import parse_config
from rag.data import build_corpus, load_hotpot
from rag.metrics import retrieval_metrics
from rag.retrievers import HybridRetriever, _topk


def pick_fewshot(examples, n, rng):
    """One comparison + bridge examples, gold paragraphs only, short answers."""
    shots, want = [], ["comparison", "bridge", "bridge", "comparison"]
    pool = [e for e in examples if len(e.answer.split()) <= 5]
    rng.shuffle(pool)
    for typ in want[:n]:
        ex = next((e for e in pool if e.qtype == typ and e not in [s[0] for s in shots]), None)
        if ex:
            ctx = {t: " ".join(s) for t, s in ex.context}
            shots.append((ex, [[t, ctx[t]] for t in ex.gold_titles if t in ctx]))
    return [{"question": e.question, "answer": e.answer, "passages": p} for e, p in shots]


def main():
    cfg = parse_config(description=__doc__)
    train = load_hotpot("train", cfg.n_train, cfg.seed, cfg.train_path or None)
    passages = build_corpus(train)
    titles = [p.title for p in passages]
    print(f"Train tuning set: {len(train)} questions, {len(passages)} passages")
    bm25, dense = build_retrievers(cfg, passages)
    scores = [(bm25.scores(e.question), dense.scores(e.question)) for e in train]

    grid = [("weighted", a) for a in np.round(np.linspace(0, 1, 11), 2)] + [("rrf", None)]
    results = []
    for method, alpha in grid:
        agg = {"ctx_sp_all": [], "ctx_sp_recall": [], "pool_sp_recall": []}
        for e, (b, d) in zip(train, scores):
            s = HybridRetriever.fuse(b, d, method, alpha or 0.0, cfg.rrf_k)
            ranked = [titles[i] for i, _ in _topk(s, cfg.k_candidates)]
            m1 = retrieval_metrics(ranked[: cfg.k_context], e.gold_titles, "ctx_")
            m2 = retrieval_metrics(ranked, e.gold_titles, "pool_")
            for k in agg:
                agg[k].append({**m1, **m2}[k])
        row = {"fusion": method, "alpha": alpha, **{k: float(np.mean(v)) for k, v in agg.items()}}
        results.append(row)
        label = f"{method:8s} alpha={alpha}" if alpha is not None else f"{method:8s} k={cfg.rrf_k}"
        print(f"{label:22s} both-gold@{cfg.k_context}={row['ctx_sp_all']:.3f}  "
              f"recall@{cfg.k_context}={row['ctx_sp_recall']:.3f}  "
              f"recall@{cfg.k_candidates}={row['pool_sp_recall']:.3f}")

    best = max(results, key=lambda r: (r["ctx_sp_all"], r["pool_sp_recall"]))
    rng = np.random.default_rng(cfg.seed)
    tuned = {"fusion": best["fusion"], "alpha": best["alpha"] if best["alpha"] is not None else cfg.alpha,
             "rrf_k": cfg.rrf_k, "grid": results,
             "reader_fewshot": pick_fewshot(train, 4, rng)}
    os.makedirs(os.path.dirname(cfg.tuned_path) or ".", exist_ok=True)
    with open(cfg.tuned_path, "w") as fh:
        json.dump(tuned, fh, indent=2)
    print(f"\nBest: fusion={tuned['fusion']} alpha={tuned['alpha']} -> saved to {cfg.tuned_path}")


if __name__ == "__main__":
    main()
