"""Evaluation harness: retrieval quality (hit@k, MRR) and answer checks (grounded, cited, expected facts)."""
import json
from pathlib import Path

from .agent import Agent
from .retriever import BM25Retriever


def evaluate_retrieval(retriever: BM25Retriever, cases: list[dict], k: int = 3) -> dict:
    hits, rr = 0, 0.0
    for case in cases:
        ranked = [c.chunk_id for c, _ in retriever.search(case["question"], k)]
        if case["expected_chunk"] in ranked:
            hits += 1
            rr += 1.0 / (ranked.index(case["expected_chunk"]) + 1)
    n = max(len(cases), 1)
    return {"cases": len(cases), f"hit@{k}": round(hits / n, 3), "mrr": round(rr / n, 3)}


def evaluate_answers(agent: Agent, cases: list[dict], chunk_text: dict[str, str]) -> dict:
    """An answer passes when it contains every expected fact, cites a chunk, and the cited chunk
    contains the sentence the answer is built from (grounded)."""
    rows, passed = [], 0
    for case in cases:
        res = agent.run(case["question"])
        facts_ok = all(f.lower() in res.answer.lower() for f in case.get("expected_facts", []))
        cited = bool(res.citations)
        grounded = cited and all(
            any(part.strip() and part.strip() in chunk_text.get(cid, "") for part in res.answer.split("(Ticket"))
            for cid in res.citations
        )
        ok = facts_ok and cited and grounded
        passed += ok
        rows.append({"question": case["question"], "facts_ok": facts_ok, "cited": cited, "grounded": grounded, "pass": ok})
    return {"cases": len(cases), "passed": passed, "rows": rows}


def load_cases(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
