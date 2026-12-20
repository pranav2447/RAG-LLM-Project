"""Summarise M1-M4 results and test whether the differences are statistically real.

    python compare.py --out_dir outputs/run

Writes summary.md and summary.json into out_dir.
  * overall and per-question-type (bridge / comparison) EM, F1, retrieval and latency
  * paired bootstrap on F1 and EM for every pair of models (same questions), with a
    Holm-Bonferroni correction for the 6 pairwise comparisons
"""
import argparse
import itertools
import json
import os

import numpy as np

from rag.pipeline import VARIANTS

METRICS = [("em", "EM"), ("f1", "F1"), ("ctx_sp_recall", "SP recall@ctx"),
           ("ctx_sp_all", "Both SP@ctx"), ("ctx_mrr", "MRR"), ("pool_sp_recall", "SP recall@pool"),
           ("latency_s", "Latency (s)")]


def load(out_dir):
    res = {}
    for m in VARIANTS:
        p = os.path.join(out_dir, f"{m}.jsonl")
        if os.path.exists(p):
            with open(p) as fh:
                recs = [json.loads(ln) for ln in fh if ln.strip()]
            res[m] = {r["qid"]: r for r in recs}
    common = set.intersection(*(set(v) for v in res.values())) if res else set()
    return res, sorted(common)


def paired_bootstrap(a, b, n_boot=10000, seed=0, chunk=500):
    """Mean difference a-b, 95% CI and two-sided p-value from a paired bootstrap."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = []
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, len(d), (min(chunk, n_boot - s), len(d)))
        means.append(d[idx].mean(1))
    means = np.concatenate(means)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), np.percentile(means, [2.5, 97.5]).tolist(), float(min(1.0, p))


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="outputs/run")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    res, qids = load(args.out_dir)
    if not qids:
        raise SystemExit(f"no results found in {args.out_dir}")
    models = list(res)
    types = sorted({res[models[0]][q]["type"] for q in qids})
    summary = {"n_questions": len(qids), "overall": {}, "by_type": {}, "pairwise": []}
    md = [f"# HotpotQA RAG comparison ({len(qids)} dev questions)\n"]

    rows = []
    for m in models:
        vals = {k: float(np.mean([res[m][q][k] for q in qids])) for k, _ in METRICS}
        summary["overall"][m] = vals
        rows.append([f"{m}: {VARIANTS[m]['desc']}"] + [
            f"{vals[k]:.3f}" if k == "latency_s" else f"{100 * vals[k]:.1f}" for k, _ in METRICS])
    md += ["## Overall\n", table(rows, ["Model"] + [n for _, n in METRICS]), ""]
    best = max(models, key=lambda m: summary["overall"][m]["f1"])

    for t in types:
        tq = [q for q in qids if res[models[0]][q]["type"] == t]
        rows = []
        for m in models:
            vals = {k: float(np.mean([res[m][q][k] for q in tq])) for k in ("em", "f1", "ctx_sp_all")}
            summary["by_type"].setdefault(t, {})[m] = vals
            rows.append([m, f"{100 * vals['em']:.1f}", f"{100 * vals['f1']:.1f}",
                         f"{100 * vals['ctx_sp_all']:.1f}"])
        md += [f"## {t} questions (n={len(tq)})\n", table(rows, ["Model", "EM", "F1", "Both SP@ctx"]), ""]

    for metric in ("f1", "em"):
        pairs = list(itertools.combinations(models, 2))
        stats = []
        for a, b in pairs:
            diff, ci, p = paired_bootstrap([res[b][q][metric] for q in qids],
                                           [res[a][q][metric] for q in qids], args.n_boot)
            stats.append((a, b, diff, ci, p))
        adj = holm([s[4] for s in stats])
        rows = []
        for (a, b, diff, ci, p), pa in zip(stats, adj):
            summary["pairwise"].append({"metric": metric, "a": a, "b": b, "b_minus_a": diff,
                                        "ci95": ci, "p": p, "p_holm": pa})
            rows.append([f"{b} vs {a}", f"{100 * diff:+.2f}",
                         f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]", f"{p:.4f}", f"{pa:.4f}",
                         "yes" if pa < 0.05 else "no"])
        md += [f"## Pairwise {metric.upper()} differences (paired bootstrap, {args.n_boot} resamples)\n",
               table(rows, ["Comparison", "Diff (pts)", "95% CI", "p", "p (Holm)", "Significant"]), ""]

    md += [f"**Highest F1: {best} ({VARIANTS[best]['desc']}).** Treat a difference as real only "
           "if its Holm-adjusted p < 0.05; otherwise the variants are statistically tied on "
           "this sample.\n",
           "SP = supporting paragraphs. `Both SP@ctx` = both gold paragraphs were in the passages "
           "the reader saw; `SP recall@pool` = recall in the candidate pool before the final cut. "
           "Latency includes every LLM call (rewriting + answering), retrieval and reranking."]
    with open(os.path.join(args.out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    main()
