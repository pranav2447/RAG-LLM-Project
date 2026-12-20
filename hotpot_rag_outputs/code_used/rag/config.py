"""Experiment configuration. Every field is also a command-line flag (--field_name value)."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # data
    n_dev: int = 1000                 # dev questions to evaluate (corpus is pooled from these)
    n_train: int = 500                # train questions used by tune_on_train.py
    seed: int = 42
    dev_path: str = ""                # optional official JSON, e.g. hotpot_dev_distractor_v1.json
    train_path: str = ""              # optional official JSON, e.g. hotpot_train_v1.1.json
    # retrieval
    dense_model: str = "BAAI/bge-base-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    doc_prefix: str = ""
    fusion: str = "weighted"          # "weighted" or "rrf"
    alpha: float = 0.5                # dense weight for weighted fusion (tuned on train)
    rrf_k: int = 60
    k_candidates: int = 30            # passages fetched before reranking / fusion cut
    k_context: int = 5                # passages given to the reader - SAME for M1-M4
    # rewriting
    max_rewrites: int = 3
    rewrite_merge: str = "interleave"  # how sub-query results are merged: "interleave" or "rrf"
    # reranking
    reranker_model: str = "BAAI/bge-reranker-base"
    # generation
    llm_backend: str = "hf"           # "hf" (transformers) or "openai" (vLLM / Ollama server)
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    reader_shots: int = 2             # few-shot examples taken from the TRAIN split
    workers: int = 1                  # parallel questions (useful with the openai backend)
    # io
    device: str = ""                  # "" = auto
    tuned_path: str = "outputs/tuned.json"
    out_dir: str = "outputs/run"
    cache_dir: str = "outputs/cache"
    models: str = "M1,M2,M3,M4"


def _parse_bool(s: str) -> bool:
    return str(s).lower() in ("1", "true", "yes", "y")


def parse_config(argv=None, description: str = "") -> Config:
    p = argparse.ArgumentParser(description=description)
    for f in fields(Config):
        t = {bool: _parse_bool}.get(type(f.default), type(f.default))
        p.add_argument(f"--{f.name}", type=t, default=None)
    p.add_argument("--no_tuned", action="store_true", help="ignore tuned.json")
    args = p.parse_args(argv)
    cfg = Config()
    # values from tune_on_train.py, then explicit CLI flags override them
    if not args.no_tuned and os.path.exists(args.tuned_path or cfg.tuned_path):
        with open(args.tuned_path or cfg.tuned_path) as fh:
            tuned = json.load(fh)
        for k in ("fusion", "alpha", "rrf_k"):
            if k in tuned:
                setattr(cfg, k, tuned[k])
    for f in fields(Config):
        v = getattr(args, f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


def save_config(cfg: Config, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)
