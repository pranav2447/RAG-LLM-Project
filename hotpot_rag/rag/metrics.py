"""Answer metrics (official HotpotQA EM/F1) and retrieval metrics on supporting paragraphs."""
from __future__ import annotations

import re
import string
from collections import Counter

_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = ("yes", "no", "noanswer")
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def retrieval_metrics(ranked_titles: list[str], gold_titles: list[str], prefix: str = "") -> dict:
    gold = set(gold_titles)
    hit = gold & set(ranked_titles)
    mrr = next((1.0 / r for r, t in enumerate(ranked_titles, 1) if t in gold), 0.0)
    return {
        f"{prefix}sp_recall": len(hit) / len(gold) if gold else 0.0,   # share of gold paragraphs found
        f"{prefix}sp_all": float(hit == gold),                          # both gold paragraphs found
        f"{prefix}mrr": mrr,
    }
