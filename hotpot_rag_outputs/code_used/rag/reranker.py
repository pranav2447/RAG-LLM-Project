"""Cross-encoder reranking (used by M3 and M4)."""
from __future__ import annotations

from typing import Callable

import numpy as np

ScoreFn = Callable[[str, list[str]], np.ndarray]


def cross_encoder_scorer(model_name: str, device: str | None = None,
                         batch_size: int = 32, max_length: int = 512) -> ScoreFn:
    from sentence_transformers import CrossEncoder
    import threading
    model = CrossEncoder(model_name, device=device, max_length=max_length)
    lock = threading.Lock()

    def score(query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        with lock:
            return np.asarray(model.predict([(query, p) for p in passages], batch_size=batch_size,
                                        show_progress_bar=False), dtype=np.float32).reshape(-1)
    return score


class Reranker:
    def __init__(self, score_fn: ScoreFn):
        self.score_fn = score_fn

    def rerank(self, query: str, candidates: list[tuple[int, float]],
               texts: list[str]) -> list[tuple[int, float]]:
        """Re-order candidate (pid, score) pairs; `texts[pid]` is the passage text.

        The reranker always scores against the ORIGINAL question - it contains every
        constraint of the multi-hop question, whereas sub-queries only describe one hop.
        """
        if not candidates:
            return []
        s = self.score_fn(query, [texts[i] for i, _ in candidates])
        order = np.argsort(-s, kind="stable")
        return [(candidates[j][0], float(s[j])) for j in order]
