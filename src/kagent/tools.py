"""Tools the agent can call. The ticket tool writes a local JSON-lines file in a Jira-like shape.
It does not talk to a real Jira, Confluence or Microsoft 365 system."""
import json
import time
from pathlib import Path

from .retriever import BM25Retriever


class Toolbox:
    def __init__(self, retriever: BM25Retriever, ticket_file: str | Path):
        self.retriever = retriever
        self.ticket_file = Path(ticket_file)

    def search_knowledge(self, query: str, k: int = 3) -> list[dict]:
        return [
            {"chunk_id": c.chunk_id, "source": c.source, "title": c.title, "text": c.text, "score": round(s, 3)}
            for c, s in self.retriever.search(query, k)
        ]

    def create_ticket(self, title: str, body: str, project: str = "KB") -> dict:
        n = 1
        if self.ticket_file.exists():
            n = sum(1 for _ in self.ticket_file.open(encoding="utf-8")) + 1
        ticket = {"ticket_id": f"{project}-{n}", "title": title, "body": body,
                  "status": "Open", "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.ticket_file.parent.mkdir(parents=True, exist_ok=True)
        with self.ticket_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket) + "\n")
        return ticket

    def call(self, name: str, args: dict):
        if name not in ("search_knowledge", "create_ticket"):
            raise ValueError(f"unknown tool: {name}")
        return getattr(self, name)(**args)
