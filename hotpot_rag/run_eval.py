"""Run M1-M4 on HotpotQA dev questions and write per-question results.

    python run_eval.py --n_dev 1000 --llm_backend openai --llm_model Qwen/Qwen2.5-7B-Instruct
    python compare.py --out_dir outputs/run
"""
import os

from rag.build import build_components
from rag.config import parse_config, save_config
from rag.data import build_corpus, load_hotpot
from rag.pipeline import Experiment


def main():
    cfg = parse_config(description=__doc__)
    models = [m.strip() for m in cfg.models.split(",") if m.strip()]
    print(f"Loading {cfg.n_dev} dev questions ...")
    dev = load_hotpot("dev", cfg.n_dev, cfg.seed, cfg.dev_path or None)
    passages = build_corpus(dev)
    print(f"Corpus: {len(passages)} passages pooled from {len(dev)} questions")
    print(f"Fusion={cfg.fusion} alpha={cfg.alpha} k_candidates={cfg.k_candidates} "
          f"k_context={cfg.k_context} reader={cfg.llm_model} reranker={cfg.reranker_model}")
    save_config(cfg, os.path.join(cfg.out_dir, "config.json"))
    comps = build_components(cfg, passages)
    exp = Experiment(comps, models, cfg.k_candidates, cfg.k_context, cfg.rrf_k,
                     cfg.rewrite_merge)
    exp.run(dev, cfg.out_dir, workers=cfg.workers)
    print(f"Done. Now run:  python compare.py --out_dir {cfg.out_dir}")


if __name__ == "__main__":
    main()
