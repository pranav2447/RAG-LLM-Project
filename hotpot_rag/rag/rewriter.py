"""LLM query rewriting for multi-hop questions (used by M2 and M4).

The rewriter decomposes the question into short, keyword-style search queries, one per hop
or per compared entity. Each query is retrieved separately with the hybrid retriever and the
lists are merged round-robin (or with RRF, see --rewrite_merge); the original question is always kept as one of
the queries so rewriting can add recall but never replaces the original.
"""
from __future__ import annotations

import re

from .llm import LLM, strip_thinking

SYSTEM = (
    "You write search queries for a Wikipedia search engine. Break the user's question into "
    "the separate facts that must be looked up, and write one short keyword-style search "
    "query per fact. Name every entity explicitly. Output only the queries, one per line, "
    "no numbering and no explanations. Write at most {n} queries."
)

# Hand-written illustrations (not taken from HotpotQA).
FEWSHOT = [
    ("In which city was the director of the 1975 film Jaws born?",
     "Jaws 1975 film director\nbirthplace of the director of Jaws"),
    ("Are Lake Baikal and Lake Tanganyika both deeper than 1,000 metres?",
     "Lake Baikal maximum depth\nLake Tanganyika maximum depth"),
    ("Which company that makes the Model S electric car was co-founded by an engineer from South Africa?",
     "Tesla Model S manufacturer\nTesla co-founders\nSouth African engineer co-founder"),
]

_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)]|q\d*[:.)]|query\s*\d*[:.)])\s*", re.I)


def parse_queries(text: str, max_n: int) -> list[str]:
    out = []
    for line in strip_thinking(text).splitlines():
        q = _BULLET.sub("", line).strip().strip('"').strip()
        if q and len(q) > 2 and q.lower() not in (x.lower() for x in out):
            out.append(q)
    return out[:max_n]


class QueryRewriter:
    def __init__(self, llm: LLM, max_queries: int = 3):
        self.llm, self.max_queries = llm, max_queries

    def messages(self, question: str) -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEM.format(n=self.max_queries)}]
        for q, a in FEWSHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": question})
        return msgs

    def rewrite(self, question: str) -> list[str]:
        out = self.llm.generate(self.messages(question), max_new_tokens=96)
        return [q for q in parse_queries(out, self.max_queries) if q.lower() != question.lower()]
