"""Same questions, same vectors, three places to keep them.     docker compose up -d --wait && python -m policyrag.compare_stores"""
import json
import time
from statistics import median

import numpy as np

from policyrag.corpus import DATA, SETS
from policyrag.retrieve import Index
from policyrag.stores import PgVector, Qdrant, rows


class Memory:
    """What the project did before: a list in the program."""

    def save(self, items: list[dict]) -> None:
        self.items, self.vectors = items, np.array([i["vector"] for i in items])

    def nearest(self, vector, k: int = 6, as_of: str | None = None) -> list[str]:
        order = [self.items[i] for i in np.argsort(-(self.vectors @ np.array(vector)), kind="stable")]
        return [i["id"] for i in order if not as_of or (not i["draft"] and i["starts"] <= as_of < i["ends"])][:k]


def compare(index: Index, questions: list[dict], stores: list) -> list[str]:
    asked = [(q, v.tolist()) for q, v in zip(questions, index.embed([q["question"] for q in questions]), strict=True)]
    lines = ["| Kept in | Date filter | Right clause found | Same six clauses as memory | Typical search time |", "|---|---|---:|---:|---:|"]
    for dated in (False, True):
        expected = None
        for store in stores:
            store.save(rows(index))
            store.nearest(asked[0][1])                      # first call opens the connection; do not time it
            times, answers = [], []
            for q, vector in asked:
                start = time.perf_counter()
                answers.append(store.nearest(vector, as_of=q["as_of"] if dated else None))
                times.append(time.perf_counter() - start)
            expected = expected or answers
            scored = [(q, a) for (q, _), a in zip(asked, answers) if q["source"]]
            lines.append(f"| {type(store).__name__} | {'yes' if dated else 'no'} | {sum(q['source'] in a for q, a in scored) / len(scored):.0%} | "
                         f"{sum(set(a) == set(e) for a, e in zip(answers, expected))}/{len(answers)} | {median(times) * 1000:.1f} ms |")
    return lines


if __name__ == "__main__":
    for name in SETS:
        questions = json.loads((DATA / name / "questions.json").read_text(encoding="utf-8"))
        index = Index(json.loads((DATA / name / "documents.json").read_text(encoding="utf-8")))
        print(f"\n## {name}: {len(index.chunks)} clause versions\n\n" + "\n".join(compare(index, questions, [Memory(), PgVector(), Qdrant()])))
