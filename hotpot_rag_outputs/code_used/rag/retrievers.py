"""BM25, dense, and hybrid retrieval over an in-memory corpus."""
from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from typing import Callable

import numpy as np

_TOKEN = re.compile(r"\w+")
_STOP = set(
    "a an the of in on at to for and or is was were are be been by with from as that this "
    "which who whom whose what when where how did does do it its their his her than both".split()
)


def tokenize(s: str) -> list[str]:
    return [t for t in _TOKEN.findall(s.lower()) if t not in _STOP]


def _topk(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=np.float32)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class BM25Retriever:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(d) or ["_empty_"] for d in docs], k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        toks = tokenize(query)
        if not toks:
            return np.zeros(self.bm25.corpus_size, dtype=np.float32)
        return np.asarray(self.bm25.get_scores(toks), dtype=np.float32)


class DenseRetriever:
    """Cosine similarity over normalised embeddings. `encode` maps list[str] -> (n, d) array."""

    def __init__(self, docs: list[str], encode: Callable[[list[str]], np.ndarray],
                 query_prefix: str = "", doc_prefix: str = "", cache_path: str | None = None):
        self.encode, self.query_prefix = encode, query_prefix
        if cache_path and os.path.exists(cache_path):
            self.emb = np.load(cache_path)
        else:
            self.emb = encode([doc_prefix + d for d in docs]).astype(np.float32)
            if cache_path:
                os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
                np.save(cache_path, self.emb)

    def scores(self, query: str) -> np.ndarray:
        q = self.encode([self.query_prefix + query])[0].astype(np.float32)
        return self.emb @ q


def sentence_transformer_encoder(model_name: str, device: str | None = None, batch_size: int = 64):
    from sentence_transformers import SentenceTransformer
    import threading
    model = SentenceTransformer(model_name, device=device)
    lock = threading.Lock()

    def encode(texts: list[str]) -> np.ndarray:
        with lock:
            return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=len(texts) > 1000)
    return encode


def embedding_cache_path(cache_dir: str, model_name: str, docs: list[str]) -> str:
    h = hashlib.sha1(("\n".join(docs) + model_name).encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"emb_{model_name.replace('/', '_')}_{h}.npy")


class HybridRetriever:
    """BM25 + dense fusion.

    method="weighted": alpha * minmax(dense) + (1 - alpha) * minmax(bm25)
    method="rrf":      1/(rrf_k + rank_bm25) + 1/(rrf_k + rank_dense)
    """

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever,
                 method: str = "weighted", alpha: float = 0.5, rrf_k: int = 60):
        self.bm25, self.dense = bm25, dense
        self.method, self.alpha, self.rrf_k = method, alpha, rrf_k

    @staticmethod
    def fuse(b: np.ndarray, d: np.ndarray, method: str, alpha: float, rrf_k: int) -> np.ndarray:
        if method == "weighted":
            return alpha * _minmax(d) + (1 - alpha) * _minmax(b)
        if method == "rrf":
            return 1.0 / (rrf_k + _ranks(b)) + 1.0 / (rrf_k + _ranks(d))
        raise ValueError(f"unknown fusion method {method}")

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.fuse(self.bm25.scores(query), self.dense.scores(query),
                      self.method, self.alpha, self.rrf_k)
        return _topk(s, k)


def interleave_merge(ranked_lists: list[list[tuple[int, float]]],
                     k: int | None = None) -> list[tuple[int, float]]:
    """Round-robin merge: rank-1 of every query, then rank-2 of every query, ... (deduped).

    Guarantees each sub-query's best hits make the cut. This matters for multi-hop
    questions, where the second-hop paragraph is often found by only one sub-query and
    plain RRF would push it below passages that all queries rank moderately.
    """
    out, seen = [], set()
    for r in range(max((len(x) for x in ranked_lists), default=0)):
        for lst in ranked_lists:
            if r < len(lst) and lst[r][0] not in seen:
                seen.add(lst[r][0])
                out.append((lst[r][0], 1.0 / (r + 1)))
                if k and len(out) >= k:
                    return out
    return out


def rrf_merge(ranked_lists: list[list[tuple[int, float]]], rrf_k: int = 60,
              k: int | None = None) -> list[tuple[int, float]]:
    """Reciprocal-rank fusion of several ranked lists (used to merge rewritten queries)."""
    agg: dict[int, float] = defaultdict(float)
    first_seen: dict[int, int] = {}
    pos = 0
    for lst in ranked_lists:
        for r, (i, _) in enumerate(lst):
            agg[i] += 1.0 / (rrf_k + r + 1)
            if i not in first_seen:
                first_seen[i] = pos
                pos += 1
    out = sorted(agg.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
    return out[:k] if k else out
