"""Keep the clause vectors in a database instead of in memory. Two databases, the same three steps:

    save      put each clause in, with its vector and the dates it was in force
    nearest   give back the clauses whose vectors are closest to the question's vector
    as_of     only look at clauses in force on that day: the database skips the rest before it ranks

Both compare every vector (exact search). An approximate index is faster on millions of rows and can miss some.
"""
from __future__ import annotations

import os
from datetime import date

import psycopg
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, Range, SearchParams, VectorParams

from policyrag.retrieve import Index

FOREVER = "9999-12-31"


def rows(index: Index) -> list[dict]:
    """One row per clause version. It is in force from `starts` until the day before `ends`."""
    out = []
    for chunk, vector in zip(index.chunks, index.vectors, strict=True):
        later = [c.effective for c in index.by_clause[chunk.clause] if not c.draft and c.effective > chunk.effective]
        out.append(dict(id=chunk.id, draft=chunk.draft, starts=chunk.effective, ends=min(later, default=FOREVER), vector=vector.tolist()))
    return out


class PgVector:
    """PostgreSQL with the pgvector add-on. Vectors are one more column in a normal table."""

    def __init__(self, url: str | None = None):
        self.db = psycopg.connect(url or os.environ.get("PGVECTOR_URL", "postgresql://postgres:local-only@127.0.0.1:5433/postgres"), autocommit=True)

    def save(self, items: list[dict]) -> None:
        self.db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.db.execute("DROP TABLE IF EXISTS clauses")
        self.db.execute(f"CREATE TABLE clauses (id text PRIMARY KEY, draft boolean, starts date, ends date, vector vector({len(items[0]['vector'])}))")
        with self.db.cursor() as cursor:
            cursor.executemany("INSERT INTO clauses VALUES (%s, %s, %s, %s, %s::vector)",
                               [(i["id"], i["draft"], i["starts"], i["ends"], str(i["vector"])) for i in items])

    def nearest(self, vector: list[float], k: int = 6, as_of: str | None = None) -> list[str]:
        where = "WHERE NOT draft AND starts <= %(day)s::date AND %(day)s::date < ends" if as_of else ""
        found = self.db.execute(f"SELECT id FROM clauses {where} ORDER BY vector <=> %(vector)s::vector LIMIT %(k)s",       # <=> is the distance
                                dict(day=as_of, vector=str(vector), k=k))
        return [row[0] for row in found]


class Qdrant:
    """A database made only for vectors. Everything else about a clause goes in its "payload"."""

    def __init__(self, url: str | None = None):
        self.db = QdrantClient(url=url or os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"))

    def save(self, items: list[dict]) -> None:
        self.db.delete_collection("clauses")
        self.db.create_collection("clauses", vectors_config=VectorParams(size=len(items[0]["vector"]), distance=Distance.COSINE))
        self.db.upsert("clauses", wait=True, points=[
            PointStruct(id=n, vector=i["vector"], payload=dict(id=i["id"], draft=i["draft"], starts=_day(i["starts"]), ends=_day(i["ends"])))
            for n, i in enumerate(items)])

    def nearest(self, vector: list[float], k: int = 6, as_of: str | None = None) -> list[str]:
        only = Filter(must=[FieldCondition(key="draft", match=MatchValue(value=False)), FieldCondition(key="starts", range=Range(lte=_day(as_of))),
                            FieldCondition(key="ends", range=Range(gt=_day(as_of)))]) if as_of else None
        found = self.db.query_points("clauses", query=vector, query_filter=only, limit=k, search_params=SearchParams(exact=True))
        return [point.payload["id"] for point in found.points]


def _day(text: str) -> int:
    return date.fromisoformat(text).toordinal()
