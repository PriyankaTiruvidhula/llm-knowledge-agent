"""LLM backends.

An LLM backend turns the conversation so far into one decision: call a tool or give a final answer.
  {"tool": "search_knowledge", "args": {"query": "..."}}
  {"final": "answer text"}

OfflineLLM is deterministic and needs no network or key. It is the default and what the tests use.
OpenAICompatibleLLM talks to any chat-completions endpoint when OPENAI_API_KEY is set. That class
has NOT been run against a live endpoint in this repository; only its request/response parsing is
tested with a fake HTTP function.
"""
import json
import os
import re
import urllib.request
from typing import Callable, Protocol


class LLM(Protocol):
    def decide(self, question: str, history: list[dict]) -> dict: ...


_TICKET = re.compile(r"\b(open|create|file|raise)\b.*\b(ticket|request)\b", re.I)
_TICKET_WORDS = re.compile(r"\b(please|open|create|file|raise|a|an|the|ticket|request)\b", re.I)


class OfflineLLM:
    """Rule-based stand-in: search first, open a ticket when asked, then answer from the best passages."""

    def decide(self, question: str, history: list[dict]) -> dict:
        searched = [h for h in history if h["tool"] == "search_knowledge"]
        ticketed = [h for h in history if h["tool"] == "create_ticket"]
        if not searched:
            # Ticket wording ("open a ticket") would otherwise dominate the search, so drop it.
            query = _TICKET_WORDS.sub(" ", question) if _TICKET.search(question) else question
            return {"tool": "search_knowledge", "args": {"query": query.strip() or question}}
        if _TICKET.search(question) and not ticketed:
            return {"tool": "create_ticket", "args": {"title": question[:80], "body": question}}
        hits = searched[-1]["result"]
        if not hits:
            return {"final": "I could not find this in the knowledge base.", "citations": []}
        best = hits[0]
        answer = best["text"]
        if ticketed:
            answer += f" (Ticket {ticketed[-1]['result']['ticket_id']} was created.)"
        return {"final": answer, "citations": [best["chunk_id"]]}


class OpenAICompatibleLLM:
    SYSTEM = (
        "You answer only from the knowledge base. Reply with JSON only: "
        '{"tool": "search_knowledge", "args": {"query": "..."}} or '
        '{"tool": "create_ticket", "args": {"title": "...", "body": "..."}} or '
        '{"final": "answer", "citations": ["chunk_id"]}. '
        "Search before answering. If the passages do not contain the answer, say so."
    )

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None,
                 api_key: str | None = None, http: Callable[[dict], dict] | None = None):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._http = http or self._post
        if http is None and not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; use OfflineLLM or set a key in the environment.")

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)

    def decide(self, question: str, history: list[dict]) -> dict:
        messages = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": question}]
        for h in history:
            messages.append({"role": "assistant", "content": json.dumps({"tool": h["tool"], "args": h["args"]})})
            messages.append({"role": "user", "content": "Tool result: " + json.dumps(h["result"])})
        data = self._http({"model": self.model, "messages": messages, "temperature": 0})
        return parse_decision(data["choices"][0]["message"]["content"])


def parse_decision(text: str) -> dict:
    """Accept JSON, optionally wrapped in a code fence. Anything else becomes a plain final answer."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"final": text.strip(), "citations": []}
    if isinstance(obj, dict) and ("tool" in obj or "final" in obj):
        return obj
    return {"final": text.strip(), "citations": []}
