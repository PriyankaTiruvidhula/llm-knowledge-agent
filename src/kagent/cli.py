"""Command line: ask a question, run the evaluation, or print a register entry."""
import argparse
import json
import os
import sys
from pathlib import Path

from .agent import Agent
from .chunking import load_directory
from .evaluate import evaluate_answers, evaluate_retrieval, load_cases
from .governance import UseCase, register_entry
from .llm import OfflineLLM, OpenAICompatibleLLM
from .retriever import BM25Retriever
from .tools import Toolbox

ROOT = Path(__file__).resolve().parents[2]


def build(llm_name: str, tickets: str):
    chunks = load_directory(ROOT / "data" / "docs")
    retriever = BM25Retriever(chunks)
    llm = OpenAICompatibleLLM() if llm_name == "openai" else OfflineLLM()
    return Agent(llm, Toolbox(retriever, tickets)), retriever, chunks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kagent")
    p.add_argument("--llm", choices=["offline", "openai"], default="offline")
    p.add_argument("--tickets", default=str(ROOT / "tickets.jsonl"))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question")
    sub.add_parser("eval")
    r = sub.add_parser("register")
    r.add_argument("--name", required=True); r.add_argument("--owner", required=True)
    r.add_argument("--purpose", required=True); r.add_argument("--area", required=True)
    r.add_argument("--personal-data", action="store_true"); r.add_argument("--external-model", action="store_true")
    args = p.parse_args(argv)

    agent, retriever, chunks = build(args.llm, args.tickets)
    if args.cmd == "ask":
        res = agent.run(args.question)
        print(res.answer); print("Sources:", ", ".join(res.citations) or "none")
    elif args.cmd == "eval":
        cases = load_cases(ROOT / "eval" / "cases.json")
        text = {c.chunk_id: c.text for c in chunks}
        print(json.dumps({"retrieval": evaluate_retrieval(retriever, cases),
                          "answers": evaluate_answers(agent, cases, text)}, indent=2))
    else:
        print(register_entry(UseCase(args.name, args.owner, args.purpose, args.area,
                                     args.personal_data, args.external_model)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
