"""Builds real components (models) from a Config."""
from __future__ import annotations

import json
import os

from .config import Config
from .data import Passage
from .llm import build_llm
from .pipeline import VARIANTS, Components
from .reader import Reader
from .reranker import Reranker, cross_encoder_scorer
from .retrievers import (BM25Retriever, DenseRetriever, HybridRetriever,
                         embedding_cache_path, sentence_transformer_encoder)
from .rewriter import QueryRewriter


def build_retrievers(cfg: Config, passages: list[Passage]):
    docs = [p.full for p in passages]
    bm25 = BM25Retriever(docs)
    enc = sentence_transformer_encoder(cfg.dense_model, device=cfg.device or None)
    dense = DenseRetriever(docs, enc, cfg.query_prefix, cfg.doc_prefix,
                           cache_path=embedding_cache_path(cfg.cache_dir, cfg.dense_model, docs))
    return bm25, dense


def load_fewshot(cfg: Config) -> list[dict]:
    if cfg.reader_shots <= 0 or not os.path.exists(cfg.tuned_path):
        return []
    with open(cfg.tuned_path) as fh:
        return json.load(fh).get("reader_fewshot", [])[: cfg.reader_shots]


def build_components(cfg: Config, passages: list[Passage]) -> Components:
    models = [m.strip() for m in cfg.models.split(",") if m.strip()]
    bm25, dense = build_retrievers(cfg, passages)
    hybrid = HybridRetriever(bm25, dense, cfg.fusion, cfg.alpha, cfg.rrf_k)
    llm = build_llm(cfg.llm_backend, cfg.llm_model, cfg.llm_base_url, cfg.llm_api_key)
    reranker = rewriter = None
    if any(VARIANTS[m]["rerank"] for m in models):
        reranker = Reranker(cross_encoder_scorer(cfg.reranker_model, device=cfg.device or None))
    if any(VARIANTS[m]["rewrite"] for m in models):
        rewriter = QueryRewriter(llm, cfg.max_rewrites)
    return Components(passages, hybrid, Reader(llm, load_fewshot(cfg)), rewriter, reranker)
