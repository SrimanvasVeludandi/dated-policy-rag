"""Needs the two databases: docker compose up -d --wait. Skipped when they are not running."""
import pytest

pytest.importorskip("psycopg")
pytest.importorskip("qdrant_client")

from psycopg import OperationalError
from qdrant_client.http.exceptions import ResponseHandlingException

from policyrag.compare_stores import Memory
from policyrag.stores import PgVector, Qdrant, rows
from tests.test_policyrag import INDEX, QUESTIONS


@pytest.fixture(params=[Memory, PgVector, Qdrant], ids=lambda s: s.__name__)
def store(request):
    try:
        found = request.param()
        found.save(rows(INDEX))
    except (OperationalError, ResponseHandlingException):
        pytest.skip("database not running")
    return found


def test_date_filter_returns_only_rules_in_force(store):
    by_id = {c.id: c for c in INDEX.chunks}
    for q in QUESTIONS:
        found = [by_id[i] for i in store.nearest(INDEX.embed([q["question"]])[0].tolist(), as_of=q["as_of"])]
        assert len(found) == 6 and all(INDEX.in_force(c.clause, q["as_of"]) == c for c in found)


def test_a_clause_is_nearest_to_itself(store):
    for item in rows(INDEX)[:10]:
        assert item["id"] in store.nearest(item["vector"], k=3)
