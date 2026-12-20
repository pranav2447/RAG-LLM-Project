"""The four RAG variants and the controlled experiment that runs them.

  M1  hybrid retrieval (BM25 + dense)
  M2  hybrid + query rewriting
  M3  hybrid + cross-encoder reranking
  M4  hybrid + query rewriting + reranking

Fairness controls: all four share the same corpus, retriever, reader LLM, prompt and
k_context (number of passages the reader sees). M2 and M4 use the *same* rewrites for each
question (generated once), and M3/M4 rerank the same k_candidates pool size. So differences
between variants come only from the component being tested.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .data import Example, Passage
from .metrics import exact_match, f1_score, retrieval_metrics
from .reader import Reader
from .reranker import Reranker
from .retrievers import HybridRetriever, interleave_merge, rrf_merge
from .rewriter import QueryRewriter

VARIANTS = {
    "M1": {"rewrite": False, "rerank": False, "desc": "Hybrid (BM25 + dense)"},
    "M2": {"rewrite": True, "rerank": False, "desc": "Hybrid + query rewriting"},
    "M3": {"rewrite": False, "rerank": True, "desc": "Hybrid + reranking"},
    "M4": {"rewrite": True, "rerank": True, "desc": "Hybrid + rewriting + reranking"},
}


@dataclass
class Components:
    passages: list[Passage]
    hybrid: HybridRetriever
    reader: Reader
    rewriter: QueryRewriter | None = None
    reranker: Reranker | None = None


class Experiment:
    def __init__(self, comps: Components, models: list[str], k_candidates: int,
                 k_context: int, rrf_k: int = 60, rewrite_merge: str = "interleave"):
        unknown = set(models) - set(VARIANTS)
        if unknown:
            raise ValueError(f"unknown models {unknown}")
        self.c, self.models = comps, models
        self.k_cand, self.k_ctx, self.rrf_k = k_candidates, k_context, rrf_k
        self.rewrite_merge = rewrite_merge
        self.texts = [p.full for p in comps.passages]
        if any(VARIANTS[m]["rewrite"] for m in models) and comps.rewriter is None:
            raise ValueError("M2/M4 need a rewriter")
        if any(VARIANTS[m]["rerank"] for m in models) and comps.reranker is None:
            raise ValueError("M3/M4 need a reranker")

    def _titles(self, ranked):
        return [self.c.passages[i].title for i, _ in ranked]

    def run_question(self, ex: Example) -> dict[str, dict]:
        t = {}
        need_rw = any(VARIANTS[m]["rewrite"] for m in self.models)
        need_plain = any(not VARIANTS[m]["rewrite"] for m in self.models)

        # shared stage 1: hybrid retrieval with the original question
        t0 = time.perf_counter()
        base = self.c.hybrid.search(ex.question, self.k_cand)
        t["retrieve"] = time.perf_counter() - t0

        # shared stage 2: rewriting (once per question, reused by M2 and M4)
        rewrites, rw_cands = [], None
        if need_rw:
            t0 = time.perf_counter()
            rewrites = self.c.rewriter.rewrite(ex.question)
            t["rewrite"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            lists = [base] + [self.c.hybrid.search(q, self.k_cand) for q in rewrites]
            if not rewrites:
                rw_cands = base
            elif self.rewrite_merge == "rrf":
                rw_cands = rrf_merge(lists, self.rrf_k, self.k_cand)
            else:
                rw_cands = interleave_merge(lists, self.k_cand)
            t["retrieve_rw"] = time.perf_counter() - t0

        # shared stage 3: reranking of each candidate pool that is needed
        reranked = {}
        for key, pool, needed in (("plain", base, need_plain), ("rw", rw_cands, need_rw)):
            if needed and any(VARIANTS[m]["rerank"] and VARIANTS[m]["rewrite"] == (key == "rw")
                              for m in self.models):
                t0 = time.perf_counter()
                reranked[key] = self.c.reranker.rerank(ex.question, pool, self.texts)
                t[f"rerank_{key}"] = time.perf_counter() - t0

        out = {}
        for m in self.models:
            v = VARIANTS[m]
            key = "rw" if v["rewrite"] else "plain"
            pool = rw_cands if v["rewrite"] else base
            ranked = reranked[key] if v["rerank"] else pool
            ctx = ranked[: self.k_ctx]
            t0 = time.perf_counter()
            pred, raw = self.c.reader.answer(
                ex.question, [(self.c.passages[i].title, self.c.passages[i].text) for i, _ in ctx])
            t_gen = time.perf_counter() - t0
            latency = t["retrieve"] + t_gen
            if v["rewrite"]:
                latency += t["rewrite"] + t["retrieve_rw"]
            if v["rerank"]:
                latency += t[f"rerank_{key}"]
            rec = {
                "qid": ex.qid, "model": m, "question": ex.question, "type": ex.qtype,
                "level": ex.level, "gold": ex.answer, "pred": pred, "raw": raw,
                "em": exact_match(pred, ex.answer), "f1": f1_score(pred, ex.answer),
                "gold_titles": ex.gold_titles, "ctx_titles": self._titles(ctx),
                "rewrites": rewrites if v["rewrite"] else [], "latency_s": latency,
            }
            rec.update(retrieval_metrics(self._titles(ctx), ex.gold_titles, prefix="ctx_"))
            rec.update(retrieval_metrics(self._titles(pool), ex.gold_titles, prefix="pool_"))
            out[m] = rec
        return out

    def run(self, examples: list[Example], out_dir: str, workers: int = 1, log_every: int = 25):
        """Writes one JSONL per model to out_dir; resumes if files already exist."""
        os.makedirs(out_dir, exist_ok=True)
        paths = {m: os.path.join(out_dir, f"{m}.jsonl") for m in self.models}
        done = None
        for p in paths.values():
            ids = set()
            if os.path.exists(p):
                with open(p) as fh:
                    ids = {json.loads(ln)["qid"] for ln in fh if ln.strip()}
            done = ids if done is None else done & ids
        todo = [ex for ex in examples if ex.qid not in (done or set())]
        print(f"{len(examples) - len(todo)} questions already done, {len(todo)} to run")

        lock = threading.Lock()
        handles = {m: open(p, "a") for m, p in paths.items()}
        counter = {"n": 0}

        def work(ex):
            res = self.run_question(ex)
            with lock:
                for m, rec in res.items():
                    handles[m].write(json.dumps(rec) + "\n")
                    handles[m].flush()
                counter["n"] += 1
                if counter["n"] % log_every == 0:
                    print(f"  {counter['n']}/{len(todo)}", flush=True)

        try:
            if workers > 1:
                with ThreadPoolExecutor(workers) as pool:
                    list(pool.map(work, todo))
            else:
                for ex in todo:
                    work(ex)
        finally:
            for h in handles.values():
                h.close()
        return paths
