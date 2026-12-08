# LLM Knowledge Agent

A small Python project that shows the building blocks of an LLM-based assistant for internal knowledge questions: retrieval over documents (RAG), an agent loop with tool calls, an evaluation harness, and a helper for documenting AI use cases.

**Status: AI-assisted learning prototype.** It was built with AI assistance (Instinct) as a personal learning project. It is not production software and it is not prior professional work. The sample documents are fictional.

## What it does

- **Retrieval (RAG):** splits markdown documents into paragraph chunks and ranks them with BM25 (standard library only, no external packages).
- **Agent loop with tools:** the LLM decides in each step to call a tool or give a final answer. Tools: `search_knowledge` (retrieval) and `create_ticket` (writes a Jira-style record to a local `tickets.jsonl`; it does not connect to a real Jira, Confluence or Microsoft 365).
- **Two LLM backends:**
  - `OfflineLLM` is a deterministic rule-based stand-in. It needs no network and no key, and it is what the tests and the evaluation use.
  - `OpenAICompatibleLLM` calls a chat-completions endpoint when `OPENAI_API_KEY` is set (prompting with a JSON decision format). **It has not been run against a live endpoint here.** Only its request building and response parsing are tested, with a fake HTTP function.
- **Evaluation harness:** retrieval hit@3 and MRR, plus answer checks: expected facts present, a citation given, and the answer text found in the cited chunk (grounding).
- **Use case register helper:** creates a markdown register entry with a simplified risk tier (EU AI Act style). It is a documentation aid, not legal advice and not a full implementation of the Act.

## Run it

Python 3.10 or newer. No dependencies.

```bash
export PYTHONPATH=src
python -m kagent.cli ask "How many days of annual leave do employees get?"
python -m kagent.cli ask "Please open a ticket, my VPN account is missing"
python -m kagent.cli eval
python -m kagent.cli register --name "CV ranking" --owner HR --purpose "rank CVs" --area recruiting --personal-data
python -m unittest discover -s tests -v
```

To try a real model, set `OPENAI_API_KEY` in your environment (never commit it) and add `--llm openai`.

## Results (offline backend, 4 sample documents)

- Tests: 23 pass (`TEST_RESULTS.txt`).
- Evaluation on 10 hand-written questions: hit@3 = 1.0, MRR = 1.0, 10 of 10 answers pass the fact, citation and grounding checks.

## Limits

- The sample knowledge base is tiny, so these scores are easy to reach and say little about real-world quality. The cases were written by the author of the code.
- BM25 matches words, not meaning. It misses paraphrases that share no words with a document.
- `OfflineLLM` returns the best passage as the answer. It does not write or reason.
- Ticket creation is a local file, not an integration.
- The risk checklist is simplified and needs legal review for real use.

## Layout

```
src/kagent/    chunking, retriever, llm, tools, agent, evaluate, governance, cli
data/docs/     fictional sample documents
eval/          evaluation cases
tests/         unit tests (unittest)
```
