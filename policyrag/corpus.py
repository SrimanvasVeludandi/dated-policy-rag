"""Write a synthetic lending policy that changes over time, and questions with exact answers.

    python -m policyrag.corpus      # writes data/<set>/documents.json and questions.json
The bank, its rules and its circulars are invented.
"""
from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path

DATA = Path("data")
START = dt.date(2025, 4, 1)
PRODUCTS = ["Gold Loan", "Home Loan", "Loan Against Property", "Two-Wheeler Loan",
            "Personal Loan", "Tractor Loan", "MSME Term Loan", "Education Loan"]
# key: (clause title, clause sentence, possible values, question in policy words, question in plain words)
RULES = {
    "ltv": ("Loan to value ratio", "The loan to value ratio shall not exceed {v}.", [f"{n}%" for n in range(50, 91, 5)],
            "what is the maximum loan to value ratio", "how much of the asset's worth can we lend against, at most"),
    "foir": ("Fixed obligation to income ratio", "The fixed obligation to income ratio (FOIR) of the applicant shall not exceed {v}.",
             [f"{n}%" for n in range(35, 71, 5)], "what is the FOIR cap", "what share of a customer's salary may go towards EMIs"),
    "score": ("Minimum bureau score", "Applicants shall have a credit bureau score of at least {v}.", [str(n) for n in range(640, 781, 10)],
              "what is the minimum bureau score", "how good does a borrower's credit history number have to be"),
    "tenure": ("Maximum tenure", "The repayment tenure shall not exceed {v} months.", [str(n) for n in range(24, 241, 12)],
               "what is the maximum tenure in months", "over how many months can the borrower spread repayment"),
    "fee": ("Processing fee", "A processing fee of {v} of the sanctioned amount shall be charged.", [f"{n / 4:g}%" for n in range(1, 13)],
            "what is the processing fee", "what do we charge upfront for handling the application"),
    "prepay": ("Foreclosure charges", "Foreclosure charges of {v} of the outstanding principal shall apply.", [f"{n / 2:g}%" for n in range(1, 11)],
               "what are the foreclosure charges", "what does it cost a customer to close the loan early"),
    "age": ("Maximum age at maturity", "The applicant shall not be older than {v} years at loan maturity.", [str(n) for n in range(58, 76)],
            "what is the maximum age at maturity", "how old can the borrower be when the last instalment falls due"),
    "authority": ("Branch sanction limit", "Branch managers may sanction up to Rs {v} lakh.", [str(n) for n in range(2, 41, 2)],
                  "what is the branch sanction limit in lakh", "up to how many lakh can a branch manager approve alone"),
}
MISSING = 10   # clauses the policy never states
PER_TYPE = 16


def build(seed: int = 7, revisions: int | None = None) -> tuple[list[dict], list[dict]]:
    """By default a changed clause is revised once or twice. `revisions` sets an exact number, about a month apart."""
    rng = random.Random(seed)
    keys = [(p, r) for p in PRODUCTS for r in RULES]
    rng.shuffle(keys)
    missing, stated = keys[:MISSING], keys[MISSING:]
    docs, versions, serial = [], {}, 0

    def circular(key, value, effective, draft=False):
        nonlocal serial
        serial += 1
        product, rule = key
        number, title, sentence, _ = _clause(product, rule)
        issued = effective - dt.timedelta(days=rng.randint(20, 45))
        head = "DISCUSSION DRAFT, NOT APPROVED. " if draft else ""
        docs.append(dict(id=f"CIR-{serial:03d}", text=(
            f"{head}Circular CIR-{serial:03d} dated {issued}. Subject: {product} Policy, {title.lower()}. "
            f"With effect from {effective}, clause {number} of the {product} Policy shall read: \"{sentence.format(v=value)}\"")))
        if not draft:
            versions[key].append(dict(id=f"CIR-{serial:03d}", value=value, effective=effective, issued=issued))

    for key in sorted(stated, key=lambda k: (PRODUCTS.index(k[0]), list(RULES).index(k[1]))):
        number, title, sentence, slug = _clause(*key)
        value = rng.choice(RULES[key[1]][2])
        docs.append(dict(id=slug, text=f"{key[0]} Policy, clause {number}. {title}. Effective {START}. {sentence.format(v=value)}"))
        versions[key] = [dict(id=slug, value=value, effective=START, issued=START)]
    changed, fixed = stated[:36], stated[36:]
    for i, key in enumerate(changed):
        when = dt.date(2025, 8, 1) + dt.timedelta(days=rng.randrange(150))
        for _ in range(revisions or (2 if i % 3 == 0 else 1)):
            used = {v["value"] for v in versions[key]}
            circular(key, rng.choice([v for v in RULES[key[1]][2] if v not in used]), when)
            when += dt.timedelta(days=rng.randint(25, 35) if revisions else rng.randint(100, 160))
    for key in rng.sample(stated, 10):
        used = {v["value"] for v in versions[key]}
        circular(key, rng.choice([v for v in RULES[key[1]][2] if v not in used]), dt.date(2025, 9, 1), draft=True)

    questions = []

    def ask(kind, key, day, answer):
        plain = len(questions) % 2
        wording = RULES[key[1]][3 + plain]
        others = [v["value"] for v in versions.get(key, []) if not answer or v["id"] != answer["id"]]
        questions.append(dict(id=f"Q{len(questions) + 1:03d}", kind=kind, wording="plain" if plain else "policy", as_of=str(day),
                              question=f"As of {day}, for a {key[0]}, {wording}?", value=answer and answer["value"],
                              source=answer and answer["id"], other_versions=others))

    pick = lambda pool: rng.sample(pool, PER_TYPE)  # noqa: E731
    for key in pick(fixed):
        ask("never changed", key, dt.date(2026, 6, 1), versions[key][0])
    for key in pick(changed):
        ask("changed since", key, versions[key][-1]["effective"] + dt.timedelta(days=20), versions[key][-1])
    for key in pick(changed):   # asked about a date before the first change
        ask("past date", key, versions[key][1]["issued"] - dt.timedelta(days=10), versions[key][0])
    for key in pick(changed):   # announced, not yet effective
        ask("announced only", key, versions[key][1]["effective"] - dt.timedelta(days=5), versions[key][0])
    for key in missing:
        ask("not in policy", key, dt.date(2026, 6, 1), None)
    rng.shuffle(docs)
    return docs, questions


def _clause(product: str, rule: str) -> tuple[str, str, str, str]:
    p, r = PRODUCTS.index(product) + 1, list(RULES).index(rule) + 1
    return f"{p}.{r}", RULES[rule][0], RULES[rule][1], f"POL-{p}.{r}"


SETS = {"few-revisions": None, "seven-revisions": 7}


if __name__ == "__main__":
    for name, revisions in SETS.items():
        documents, questions = build(revisions=revisions)
        (DATA / name).mkdir(parents=True, exist_ok=True)
        for file, content in (("documents.json", documents), ("questions.json", questions)):
            (DATA / name / file).write_text(json.dumps(content, indent=1), encoding="utf-8", newline="\n")
        print(name, len(documents), "documents,", len(questions), "questions")
