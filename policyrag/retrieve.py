"""Search, then work out which version of each clause was in force on the date asked about."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from rank_bm25 import BM25Okapi

CLAUSE = re.compile(r"clause (\d+\.\d+)")
EFFECTIVE = re.compile(r"(?:Effective|With effect from) (\d{4}-\d{2}-\d{2})")
AS_OF = re.compile(r"[Aa]s of (\d{4}-\d{2}-\d{2})")


@dataclass(frozen=True)
class Chunk:
    """Clause number, effective date and draft status are read from the text, not from the generator."""
    id: str
    text: str

    @cached_property
    def clause(self) -> str:
        return CLAUSE.search(self.text)[1]

    @cached_property
    def effective(self) -> str:
        return EFFECTIVE.search(self.text)[1]

    @cached_property
    def draft(self) -> bool:
        return "NOT APPROVED" in self.text


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9.]+", text.lower())


class Index:
    def __init__(self, documents: list[dict], embed=None):
        self.chunks = [Chunk(d["id"], d["text"]) for d in documents]
        self.bm25 = BM25Okapi([tokens(c.text) for c in self.chunks])
        self.embed = embed or _fastembed()
        self.vectors = self.embed([c.text for c in self.chunks])
        self.by_clause: dict[str, list[Chunk]] = {}
        for chunk in self.chunks:
            self.by_clause.setdefault(chunk.clause, []).append(chunk)

    def _keyword(self, query: str) -> list[int]:
        return list(np.argsort(-self.bm25.get_scores(tokens(query)), kind="stable"))

    def _vector(self, query: str) -> list[int]:
        return list(np.argsort(-(self.vectors @ self.embed([query])[0]), kind="stable"))

    def search(self, query: str, mode: str, k: int = 6) -> list[Chunk]:
        if mode == "keyword":
            order = self._keyword(query)
        elif mode == "vector":
            order = self._vector(query)
        else:   # hybrid: reciprocal rank fusion
            score = np.zeros(len(self.chunks))
            for ranking in (self._keyword(query), self._vector(query)):
                for rank, i in enumerate(ranking):
                    score[i] += 1 / (60 + rank)
            order = list(np.argsort(-score, kind="stable"))
        if mode != "dated":
            return [self.chunks[i] for i in order[:k]]
        found: dict[str, Chunk] = {}
        as_of = AS_OF.search(query)[1]
        for i in order:
            clause = self.chunks[i].clause
            if clause not in found and (current := self.in_force(clause, as_of)):
                found[clause] = current
            if len(found) == k:
                break
        return list(found.values())

    def in_force(self, clause: str, as_of: str) -> Chunk | None:
        valid = [c for c in self.by_clause[clause] if not c.draft and c.effective <= as_of]
        return max(valid, key=lambda c: c.effective, default=None)


def _fastembed():
    from fastembed import TextEmbedding
    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    return lambda texts: np.array(list(model.embed(texts)))
