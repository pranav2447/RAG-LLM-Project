"""HotpotQA loading and corpus construction.

HotpotQA's official test set has no public answers, so we use:
  * train split      -> tuning / fine-tuning ("training")
  * dev (validation) -> held-out test set for comparing M1-M4
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass


@dataclass
class Example:
    qid: str
    question: str
    answer: str
    qtype: str                 # "bridge" or "comparison"
    level: str                 # "easy" / "medium" / "hard"
    gold_titles: list[str]     # titles of the supporting paragraphs
    context: list[tuple[str, list[str]]]  # (title, sentences) - 2 gold + 8 distractors


@dataclass
class Passage:
    pid: int
    title: str
    text: str

    @property
    def full(self) -> str:
        return f"{self.title}: {self.text}"


def _dedupe(xs):
    return list(dict.fromkeys(xs))


def _from_raw(d: dict) -> Example:
    """Original HotpotQA JSON format (hotpot_dev_distractor_v1.json etc.)."""
    return Example(
        qid=d["_id"], question=d["question"], answer=d["answer"],
        qtype=d.get("type", ""), level=d.get("level", ""),
        gold_titles=_dedupe(t for t, _ in d["supporting_facts"]),
        context=[(t, list(s)) for t, s in d["context"]],
    )


def _from_hf(d: dict) -> Example:
    """Hugging Face `hotpotqa/hotpot_qa` format."""
    return Example(
        qid=d["id"], question=d["question"], answer=d["answer"],
        qtype=d.get("type", ""), level=d.get("level", ""),
        gold_titles=_dedupe(d["supporting_facts"]["title"]),
        context=[(t, list(s)) for t, s in zip(d["context"]["title"], d["context"]["sentences"])],
    )


def load_hotpot(split: str, n: int | None = None, seed: int = 0,
                data_path: str | None = None, setting: str = "distractor",
                exclude_ids: set[str] | None = None) -> list[Example]:
    """Load a random sample of `n` HotpotQA questions.

    split: "train" or "dev"/"validation".
    data_path: optional path to an official HotpotQA JSON file (skips Hugging Face).
    """
    rng = random.Random(seed)
    exclude_ids = exclude_ids or set()
    if data_path:
        with open(data_path, encoding="utf-8") as f:
            raw = json.load(f)
        idx = list(range(len(raw)))
        rng.shuffle(idx)
        out = []
        for i in idx:
            ex = _from_raw(raw[i])
            if ex.qid in exclude_ids:
                continue
            out.append(ex)
            if n and len(out) >= n:
                break
        return out

    from datasets import load_dataset
    hf_split = "validation" if split in ("dev", "validation") else split
    ds = load_dataset("hotpotqa/hotpot_qa", setting, split=hf_split)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    if n:
        idx = idx[: n + len(exclude_ids)]
    out = [ex for ex in (_from_hf(ds[i]) for i in idx) if ex.qid not in exclude_ids]
    return out[:n] if n else out


def build_corpus(examples: list[Example]) -> list[Passage]:
    """Pool every context paragraph (gold + distractors) of all questions into one corpus.

    With N questions this gives ~10N passages, and every question must find its 2 gold
    paragraphs among all of them - much harder than the per-question distractor setting,
    and far cheaper than the 5M-paragraph fullwiki corpus.
    """
    seen: dict[str, int] = {}
    passages: list[Passage] = []
    for ex in examples:
        for title, sents in ex.context:
            if title in seen:
                continue
            seen[title] = len(passages)
            passages.append(Passage(len(passages), title, " ".join(s.strip() for s in sents)))
    return passages
