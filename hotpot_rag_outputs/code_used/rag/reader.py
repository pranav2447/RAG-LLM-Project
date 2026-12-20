"""Answer generation from retrieved passages."""
from __future__ import annotations

import re

from .llm import LLM, strip_thinking

SYSTEM = (
    "You answer questions using only the given Wikipedia passages. The answer may need facts "
    "from two passages combined. Reply with the shortest possible answer: an entity name, "
    "date, number or short phrase, copied from the passages where possible. For yes/no "
    "questions reply exactly 'yes' or 'no'. Do not explain."
)


def format_user(question: str, passages: list[tuple[str, str]]) -> str:
    ctx = "\n".join(f"[{i}] {t}: {txt}" for i, (t, txt) in enumerate(passages, 1))
    return f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"


def clean_answer(s: str) -> str:
    s = strip_thinking(s)
    lines = [ln for ln in s.splitlines() if ln.strip()]
    s = lines[0] if lines else ""
    s = re.sub(r"^\s*(final\s+)?answer\s*[:\-]\s*", "", s, flags=re.I)
    return s.strip().strip('"\'*').rstrip(".").strip()


class Reader:
    def __init__(self, llm: LLM, fewshot: list[dict] | None = None, max_passage_chars: int = 1200):
        """fewshot: list of {"question", "answer", "passages": [[title, text], ...]} from TRAIN."""
        self.llm, self.fewshot, self.max_chars = llm, fewshot or [], max_passage_chars

    def _trim(self, passages):
        return [(t, txt[: self.max_chars]) for t, txt in passages]

    def messages(self, question: str, passages: list[tuple[str, str]]) -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEM}]
        for ex in self.fewshot:
            msgs += [{"role": "user", "content": format_user(ex["question"], self._trim(ex["passages"]))},
                     {"role": "assistant", "content": ex["answer"]}]
        msgs.append({"role": "user", "content": format_user(question, self._trim(passages))})
        return msgs

    def answer(self, question: str, passages: list[tuple[str, str]]) -> tuple[str, str]:
        raw = self.llm.generate(self.messages(question, passages), max_new_tokens=48)
        return clean_answer(raw), raw
