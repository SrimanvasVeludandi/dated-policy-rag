import re

import numpy as np

from policyrag.answer import PROMPT, check, parse
from policyrag.corpus import build
from policyrag.evaluate import outcome
from policyrag.retrieve import Chunk, Index


def bag(texts):   # stand-in embedding, so tests need no download
    out = np.zeros((len(texts), 256))
    for row, text in zip(out, texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            row[sum(map(ord, word)) % 256] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


DOCS, QUESTIONS = build()
INDEX = Index(DOCS, embed=bag)


def test_in_force_rule_matches_the_answer_key():
    clause = {c.id: c.clause for c in INDEX.chunks}
    for q in QUESTIONS:
        if q["source"]:
            assert INDEX.in_force(clause[q["source"]], q["as_of"]).id == q["source"], q


def test_missing_clauses_really_are_missing():
    stated = {tuple(re.search(r"(.+?) Policy, clause \d+\.\d+\. (.+?)\. Effective", d["text"]).groups()) for d in DOCS if d["id"].startswith("POL")}
    assert len(stated) == 54 and sum(q["value"] is None for q in QUESTIONS) == 10


def test_dated_search_never_returns_a_draft_future_or_replaced_rule():
    for q in QUESTIONS:
        chunks = INDEX.search(q["question"], "dated")
        assert len({c.clause for c in chunks}) == len(chunks)
        assert all(not c.draft and c.effective <= q["as_of"] for c in chunks)


def test_effective_date_is_not_the_issue_date():
    c = Chunk("CIR-1", 'Circular CIR-1 dated 2025-07-01. With effect from 2025-08-01, clause 1.2 of the Gold Loan Policy shall read: "x"')
    assert (c.clause, c.effective, c.draft) == ("1.2", "2025-08-01", False)


def test_citation_check():
    chunks = [Chunk("POL-1.1", "the ratio shall not exceed 75%."), Chunk("POL-1.5", "A processing fee of 1.75% applies.")]
    assert check(dict(value="75%", source="POL-1.1"), chunks)["value"] == "75%"
    assert check(dict(value="75%", source="POL-1.5"), chunks)["refused"]      # 75% is only the tail of 1.75%
    assert check(dict(value="75%", source="POL-9.9"), chunks)["refused"]
    assert check(dict(value=None, source=None), chunks) == dict(value=None, source=None, refused=None)


def test_reply_parsing_and_outcomes():
    assert parse('Sure!\n```json\n{"value": "75%", "source": "[POL-1.1]"}\n```') == dict(value="75%", source="POL-1.1")
    assert parse("no idea")["value"] is None and parse('{"value": null, "source": null}')["value"] is None
    assert [parse('{"value": "%s", "source": "X"}' % v)["value"] for v in ("Rs 26 lakh", "36 months", "1.75 percent", "null")] == ["26", "36", "1.75%", None]
    q = dict(value="75%", other_versions=["80%"])
    assert [outcome(q, v) for v in ("75%", "80%", "60%", None)] == ["correct", "outdated", "wrong", "refused"]
    assert "{" in PROMPT % ("a", "b")
