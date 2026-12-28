"""Ask a model to answer from the retrieved clauses only, then check its citation before trusting it."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

PROMPT = """You answer questions about a bank's lending policy using ONLY the clauses below.
Rules:
- Use the rule that was in force on the date in the question. A circular replaces a clause only from its effective date.
- Ignore discussion drafts.
- If no clause states the rule for that exact loan product, set "value" to null. Never use another product's rule.
Reply with JSON only: {"value": "<the figure exactly as written, with %% if present, or null>", "source": "<id of the clause used, or null>"}

Clauses:
%s

Question: %s"""


def ask(model: str, question: str, chunks) -> dict:
    prompt = PROMPT % ("\n".join(f"[{c.id}] {c.text}" for c in chunks), question)
    body = json.dumps(dict(model=model, temperature=0, max_tokens=4000, reasoning={"effort": "low"}, usage={"include": True},
                           messages=[{"role": "user", "content": prompt}])).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", body, {
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as res:
                data = json.load(res)
            text = data["choices"][0]["message"].get("content") or ""
            return dict(text=text, cost=data.get("usage", {}).get("cost", 0))
        except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError) as exc:
            error = exc
            time.sleep(min(4 * 2 ** attempt, 40))
    raise RuntimeError(f"model unavailable: {error!r}")


def parse(text: str) -> dict:
    match = re.search(r"\{[^{}]*\}", text)
    try:
        out = json.loads(match[0]) if match else {}
    except json.JSONDecodeError:
        out = {}
    value, source = out.get("value"), out.get("source")
    figure = re.search(r"(\d+(?:\.\d+)?)\s*(%|per ?cent)?", str(value or ""))   # "Rs 26 lakh" and "26" are the same answer
    return dict(value=figure and figure[1] + ("%" if figure[2] else ""), source=source and str(source).strip("[] "))


def check(reply: dict, chunks) -> dict:
    """Refuse an answer whose cited clause was not retrieved or does not contain the figure."""
    if reply["value"] is None:
        return {**reply, "refused": None}
    cited = next((c for c in chunks if c.id == reply["source"]), None)
    if cited is None:
        return dict(value=None, source=None, refused="cited a clause it was not given")
    if not re.search(rf"(?<![\d.]){re.escape(reply['value'])}(?![\d%]|\.\d)", cited.text):
        return dict(value=None, source=None, refused="figure is not in the cited clause")
    return {**reply, "refused": None}
