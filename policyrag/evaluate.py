"""Compare search methods, with and without a model.

    python -m policyrag.evaluate                              # search only: free, no key
    python -m policyrag.evaluate --model deepseek/deepseek-v4.1-flash-1214    # full pipeline, saved to runs/
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from policyrag.answer import ask, check, parse
from policyrag.corpus import DATA, SETS
from policyrag.retrieve import Index

MODES = ("keyword", "vector", "hybrid", "dated")
OUTCOMES = ("correct", "outdated", "wrong", "refused")


def outcome(q: dict, value: str | None) -> str:
    """'outdated' is a real figure for this clause that was not in force on the date asked."""
    if value == q["value"]:
        return "correct"
    if value is None:
        return "refused"
    return "outdated" if value in q["other_versions"] else "wrong"


def search_table(index: Index, questions: list[dict]) -> list[str]:
    lines = ["| Search | Right clause found | Found, plain wording | Out-of-force text of that clause also returned |", "|---|---:|---:|---:|"]
    answerable = [q for q in questions if q["source"]]
    for mode in MODES:
        hits = {q["id"]: index.search(q["question"], mode) for q in answerable}
        clause = {c.id: c.clause for c in index.chunks}
        found = lambda q: q["source"] in [c.id for c in hits[q["id"]]]  # noqa: E731
        noise = lambda q: any(c.id != q["source"] and c.clause == clause[q["source"]] for c in hits[q["id"]])  # noqa: E731
        plain = [q for q in answerable if q["wording"] == "plain"]
        lines.append(f"| {mode} | {sum(map(found, answerable)) / len(answerable):.0%} | "
                     f"{sum(map(found, plain)) / len(plain):.0%} | {sum(map(noise, answerable)) / len(answerable):.0%} |")
    return lines


def run_model(folder: Path, index: Index, questions: list[dict], model: str, modes, workers: int, budget: float) -> None:
    path = Path(folder, model.replace("/", "_").replace(":", "_") + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["mode"], r["id"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()

    spent = [0.0]

    def one(job):
        mode, q = job
        if spent[0] >= budget:
            return None
        chunks = index.search(q["question"], mode)
        try:
            reply = ask(model, q["question"], chunks)
        except RuntimeError as exc:
            print(mode, q["id"], exc, flush=True)
            return None
        spent[0] += reply["cost"] or 0
        return dict(mode=mode, id=q["id"], given=[c.id for c in chunks], **reply)

    jobs = [(m, q) for m in modes for q in questions if (m, q["id"]) not in done]
    with ThreadPoolExecutor(workers) as pool, path.open("a", encoding="utf-8", newline="\n") as out:
        for row in filter(None, pool.map(one, jobs)):
            out.write(json.dumps(row) + "\n")
            out.flush()
    print(f"{model}: ${spent[0]:.4f} this run")


def answer_table(index: Index, questions: list[dict], path: Path) -> list[str]:
    chunk, by_id = {c.id: c for c in index.chunks}, {q["id"]: q for q in questions}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    kinds = list(dict.fromkeys(q["kind"] for q in questions))
    lines = [f"### {path.stem}", "", "| Search | Citation check | Correct | Outdated rule | Wrong | Refused | " + " | ".join(kinds) + " |",
             "|---|---|" + "---:|" * (4 + len(kinds))]
    for mode in MODES:
        mine = [r for r in rows if r["mode"] == mode]
        if len(mine) != len(questions):
            continue
        for checked in (False, True):
            total, right = Counter(), Counter()
            for r in mine:
                q, reply = by_id[r["id"]], parse(r["text"])
                if checked:
                    reply = check(reply, [chunk[i] for i in r["given"]])
                result = outcome(q, reply["value"])
                total[result] += 1
                right[q["kind"]] += result == "correct"
            size = Counter(q["kind"] for q in questions)
            lines.append(f"| {mode} | {'on' if checked else 'off'} | {total['correct'] / len(mine):.0%} | "
                         + " | ".join(str(total[o]) for o in OUTCOMES[1:]) + " | "
                         + " | ".join(f"{right[k]}/{size[k]}" for k in kinds) + " |")
    return lines + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=["vector", "hybrid", "dated"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.5, help="stop starting calls after this many dollars")
    ap.add_argument("--set", choices=SETS, default="few-revisions", help="which policy to run the model on")
    args = ap.parse_args()
    lines = []
    for name in SETS:
        questions = json.loads((DATA / name / "questions.json").read_text(encoding="utf-8"))
        index = Index(json.loads((DATA / name / "documents.json").read_text(encoding="utf-8")))
        folder = Path("runs", name)
        if args.model and args.set == name:
            run_model(folder, index, questions, args.model, args.modes, args.workers, args.budget)
        lines += [f"# {name}", "", *search_table(index, questions), ""]
        for path in sorted(folder.glob("*.jsonl")):
            lines += answer_table(index, questions, path)
    Path("results.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
