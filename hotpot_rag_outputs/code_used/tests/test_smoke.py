"""End-to-end smoke test with stub models (no downloads, runs on CPU in seconds).

    python -m pytest tests/  or  python tests/test_smoke.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.data import _from_raw, build_corpus                       # noqa: E402
from rag.metrics import exact_match, f1_score, retrieval_metrics   # noqa: E402
from rag.pipeline import Components, Experiment                    # noqa: E402
from rag.reader import Reader, clean_answer                        # noqa: E402
from rag.reranker import Reranker                                  # noqa: E402
from rag.retrievers import (BM25Retriever, DenseRetriever, HybridRetriever,  # noqa: E402
                            rrf_merge, tokenize)
from rag.rewriter import QueryRewriter, parse_queries              # noqa: E402


def make_examples(n=40, seed=0):
    rng = np.random.default_rng(seed)
    raw = []
    for i in range(n):
        person, city, film = f"Person{i}", f"City{i}", f"Film{i}"
        ctx = [[film, [f"{film} is a movie directed by {person}."]],
               [person, [f"{person} is a filmmaker.", f"{person} was born in {city}."]]]
        for j in range(8):
            r = int(rng.integers(0, 10_000))
            ctx.append([f"Distractor{i}_{j}", [f"Topic{r} is unrelated to anything, word{r}."]])
        raw.append({"_id": f"q{i}", "question": f"Where was the director of {film} born?",
                    "answer": city, "type": "bridge" if i % 2 else "comparison", "level": "hard",
                    "supporting_facts": [[film, 0], [person, 1]], "context": ctx})
    return [_from_raw(d) for d in raw]


def hash_encoder(dim=256):
    def enc(texts):
        out = np.zeros((len(texts), dim), np.float32)
        for r, t in enumerate(texts):
            for tok in tokenize(t):
                out[r, hash(tok) % dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return enc


class StubLLM:
    """Rewrites into per-hop queries; answers with the city named in the passages."""
    def generate(self, messages, max_new_tokens=64):
        last = messages[-1]["content"]
        if "Passages:" in last:
            import re
            q = last.split("Question:")[-1]
            film = re.search(r"Film\d+", q).group(0)
            person = re.search(rf"{film} is a movie directed by (Person\d+)", last)
            if person:
                city = re.search(rf"{person.group(1)} was born in (City\d+)", last)
                if city:
                    return f"Answer: {city.group(1)}."
            return "unknown"
        film = last.split("of ")[-1].rstrip("?")
        person = film.replace("Film", "Person")  # the stub "knows" the bridge entity
        return f"1. {film} director\n2. {person} birthplace\n- {film} director"


def overlap_scorer(query, passages):
    q = set(tokenize(query))
    return np.array([len(q & set(tokenize(p))) for p in passages], np.float32)


def test_metrics():
    assert exact_match("The Beatles", "beatles") == 1.0
    assert f1_score("yes", "no") == 0.0
    assert abs(f1_score("New York City", "New York") - 0.8) < 1e-9
    m = retrieval_metrics(["a", "x", "b"], ["a", "b"])
    assert m["sp_all"] == 1.0 and m["mrr"] == 1.0
    assert clean_answer("<think>hmm</think>\nAnswer: Paris.\nbecause") == "Paris"
    assert parse_queries("1. foo bar\n2) baz qux\n- foo bar", 3) == ["foo bar", "baz qux"]


def test_fusion():
    merged = rrf_merge([[(1, 0), (2, 0)], [(2, 0), (3, 0)]], k=3)
    assert merged[0][0] == 2
    b, d = np.array([3.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.5])
    assert HybridRetriever.fuse(b, d, "weighted", 0.0, 60).argmax() == 0
    assert HybridRetriever.fuse(b, d, "weighted", 1.0, 60).argmax() == 1


def test_end_to_end():
    exs = make_examples()
    passages = build_corpus(exs)
    assert len(passages) == 10 * len(exs)
    docs = [p.full for p in passages]
    hybrid = HybridRetriever(BM25Retriever(docs), DenseRetriever(docs, hash_encoder()), "weighted", 0.5)
    llm = StubLLM()
    comps = Components(passages, hybrid, Reader(llm), QueryRewriter(llm, 3), Reranker(overlap_scorer))
    exp = Experiment(comps, ["M1", "M2", "M3", "M4"], k_candidates=20, k_context=3)
    with tempfile.TemporaryDirectory() as tmp:
        exp.run(exs, tmp)
        exp.run(exs, tmp)  # resume: should do nothing
        score = {}
        for m in ("M1", "M2", "M3", "M4"):
            with open(os.path.join(tmp, f"{m}.jsonl")) as fh:
                recs = [json.loads(ln) for ln in fh]
            assert len(recs) == len(exs), m
            if m in ("M2", "M4"):
                assert recs[0]["rewrites"] and len(recs[0]["rewrites"]) == 2
            score[m] = (np.mean([r["ctx_sp_all"] for r in recs]), np.mean([r["em"] for r in recs]))
        print(score)
        # rewriting surfaces the bridge paragraph, so M2 must beat M1 on retrieval and answers
        assert score["M2"][0] > score["M1"][0] and score["M2"][1] > score["M1"][1]
        out = subprocess.run([sys.executable, os.path.join(ROOT, "compare.py"), "--out_dir", tmp,
                              "--n_boot", "2000"], capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, out.stderr
        print(out.stdout)


if __name__ == "__main__":
    test_metrics()
    test_fusion()
    test_end_to_end()
    print("all tests passed")
