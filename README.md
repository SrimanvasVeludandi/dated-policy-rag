# dated-policy-rag

Question answering over a lending policy that keeps changing: **which rule was in force on the date you are asking about?**

A bank's policy is a base document plus circulars that replace single clauses from a given date. Old text, drafts and announced-but-not-yet-effective text all stay in the index and all look relevant.

## Result

74 questions per policy, 64 with an answer and 10 the policy never answers. Six clauses are given to the model. December 2026, one run each.

| Search | Clauses revised 1-2 times | Clauses revised 7 times |
|---|---:|---:|
| Vector | 99% | 80% |
| Hybrid (keyword + vector) | 88% | 73% |
| **Dated** (this repo) | 99% | **97%** |

Percent of questions answered correctly. Three models, DeepSeek v4.1 Flash, Mistral 5 Nano and GPT-6.2 Sol, scored the same in every cell they ran (GPT-6.2 Sol was not run on hybrid).

What I took from it:

1. **With few revisions, date handling in search bought nothing.** I expected ordinary RAG to quote outdated rules. It did so once in 74 questions, because the models read the effective dates and chose correctly.
2. **With many revisions it matters.** Seven near-identical versions of a clause crowd each other out of the top six results. Vector search then supplied the right clause for 77% of answerable questions, dated search for 97%. The model mostly refused, and gave an outdated rule three times.
3. **The search decided the outcome, not the model.** Every time the right clause was supplied, every model answered correctly and cited it (909 of 909). GPT-6.2 Sol cost about 28 times more per question than Mistral 5 Nano, for the same score.
4. **Hybrid search was worse than vector alone here.** Clauses share so much boilerplate that keyword ranking adds noise.
5. **The citation check never fired.** It is kept as a cheap guard; these runs do not show that it helps.

Full tables: [results.md](results.md). Every model reply: [`runs/`](runs).

## How it works

1. `retrieve.py` reads the clause number, effective date and draft status out of each document's text.
2. Hybrid search ranks documents. Each hit is then swapped for the version of that clause in force on the date asked, and repeats are dropped, so six results mean six different clauses.
3. `answer.py` asks the model for a figure and the id of the clause it used, or null.
4. The answer is refused if the cited clause was not supplied or does not contain the figure.

## Vector databases

The project keeps its vectors in memory, and at this size that is enough. To see what a database changes, the same vectors were also put in **pgvector** (an add-on for PostgreSQL) and **Qdrant** (a database made only for vectors).

| Vectors kept in | Right clause found | Right clause found, with a date filter | Typical search time |
|---|---:|---:|---:|
| Memory | 77% | 100% | 0.2 ms |
| pgvector | 77% | 100% | 2 ms |
| Qdrant | 77% | 100% | 6 ms |

The policy with seven revisions, 316 clause versions, 64 answerable questions, vector search only, databases on the same laptop.

- **The database did not change the answers.** All three returned the same six clauses for every question.
- **The date filter did.** Each version is stored with the dates it was in force, so the database skips old, future and draft text before it ranks. This is simpler than the "dated" search above, which found 97%.
- **The times are not a speed contest.** They are mostly the cost of asking another program. Databases pay off with far more text, frequent changes or many users.
- I would pick pgvector if the company already runs PostgreSQL, and Qdrant if vector search is the main workload.
- Exact search only. Approximate indexes, which large collections need, were not tested. Neither was the full question-to-answer pipeline with the date filter.

```sh
uv pip install -r pyproject.toml --extra dev --extra databases
docker compose up -d --wait
python -m policyrag.compare_stores
docker compose down
```

## Limits

- The policy is synthetic, and its circulars are tidy: each names one clause and one effective date in a fixed form. Real circulars need a more forgiving parser, and that is where I would expect this to break first.
- The date is written in the question as `As of YYYY-MM-DD`.
- Answers are single figures. This says nothing about longer answers.
- Seven monthly revisions of one clause is a stress test, closer to a fee or rate schedule than to a typical credit policy.
- The second policy was added after the first showed no difference. Both are reported.

## Run it

```sh
uv venv --python 3.12 && uv pip install -r pyproject.toml --extra dev
python -m pytest               # no key, no download
python -m policyrag.evaluate   # search scores, and regrades the saved replies
python -m policyrag.evaluate --set seven-revisions --model mistralai/mistral-5-nano   # needs OPENROUTER_API_KEY
```

Saved replies are not asked for again; delete a file in `runs/` to repeat it. `--budget` stops new calls after a dollar amount. Built with AI coding tools. MIT licence.
