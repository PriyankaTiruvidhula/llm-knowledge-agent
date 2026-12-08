import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kagent.agent import Agent
from kagent.chunking import chunk_markdown, load_directory
from kagent.cli import main as cli_main
from kagent.evaluate import evaluate_answers, evaluate_retrieval, load_cases
from kagent.governance import UseCase, classify, register_entry
from kagent.llm import OfflineLLM, OpenAICompatibleLLM, parse_decision
from kagent.retriever import BM25Retriever
from kagent.tools import Toolbox

CHUNKS = load_directory(ROOT / "data" / "docs")
RETRIEVER = BM25Retriever(CHUNKS)


def make_agent(tmp):
    return Agent(OfflineLLM(), Toolbox(RETRIEVER, Path(tmp) / "tickets.jsonl"))


class ChunkingTests(unittest.TestCase):
    def test_title_and_paragraphs(self):
        chunks = chunk_markdown("a.md", "# Title\n\nFirst para.\n\nSecond para.")
        self.assertEqual([c.text for c in chunks], ["First para.", "Second para."])
        self.assertEqual(chunks[0].title, "Title")
        self.assertEqual(chunks[1].chunk_id, "a.md#1")

    def test_heading_with_text_in_same_block(self):
        chunks = chunk_markdown("a.md", "# T\nbody line")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "body line")

    def test_sample_documents_load(self):
        self.assertGreaterEqual(len(CHUNKS), 10)


class RetrieverTests(unittest.TestCase):
    def test_leave_question_finds_leave_chunk(self):
        top = RETRIEVER.search("How many days of annual leave do I get?", 1)[0][0]
        self.assertEqual(top.chunk_id, "leave-policy.md#0")

    def test_no_match_returns_empty(self):
        self.assertEqual(RETRIEVER.search("zzzz qqqq", 3), [])

    def test_scores_sorted(self):
        scores = [s for _, s in RETRIEVER.search("ticket service desk laptop", 5)]
        self.assertEqual(scores, sorted(scores, reverse=True))


class AgentTests(unittest.TestCase):
    def test_answer_has_citation_and_fact(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = make_agent(tmp).run("Until when can unused leave be carried over?")
        self.assertIn("31 March", res.answer)
        self.assertEqual(res.citations, ["leave-policy.md#1"])
        self.assertEqual(res.trace[0]["tool"], "search_knowledge")

    def test_unknown_question_says_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = make_agent(tmp).run("zzzz qqqq")
        self.assertIn("could not find", res.answer)
        self.assertEqual(res.citations, [])

    def test_ticket_tool_is_called_and_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = make_agent(tmp).run("Please open a ticket: my laptop hardware is defective")
            lines = (Path(tmp) / "tickets.jsonl").read_text().splitlines()
        self.assertEqual([h["tool"] for h in res.trace], ["search_knowledge", "create_ticket"])
        self.assertEqual(json.loads(lines[0])["ticket_id"], "KB-1")
        self.assertIn("KB-1", res.answer)

    def test_ticket_wording_does_not_hijack_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = make_agent(tmp).run("Please open a ticket, my VPN account is missing")
        self.assertEqual(res.citations, ["it-support.md#2"])

    def test_unknown_tool_is_reported_not_crashing(self):
        class BadLLM:
            def __init__(self): self.n = 0
            def decide(self, q, h):
                self.n += 1
                return {"tool": "delete_everything", "args": {}} if self.n == 1 else {"final": "done", "citations": []}
        with tempfile.TemporaryDirectory() as tmp:
            res = Agent(BadLLM(), Toolbox(RETRIEVER, Path(tmp) / "t.jsonl")).run("x")
        self.assertIn("error", res.trace[0]["result"])

    def test_step_limit(self):
        class Loop:
            def decide(self, q, h): return {"tool": "search_knowledge", "args": {"query": q}}
        with tempfile.TemporaryDirectory() as tmp:
            res = Agent(Loop(), Toolbox(RETRIEVER, Path(tmp) / "t.jsonl"), max_steps=2).run("leave")
        self.assertIn("step limit", res.answer)


class LLMClientTests(unittest.TestCase):
    def test_parse_plain_json_and_fence(self):
        self.assertEqual(parse_decision('{"final": "x"}')["final"], "x")
        self.assertEqual(parse_decision('```json\n{"tool": "search_knowledge", "args": {"query": "q"}}\n```')["tool"], "search_knowledge")

    def test_parse_free_text_becomes_final(self):
        self.assertEqual(parse_decision("just text")["final"], "just text")

    def test_openai_client_parsing_with_fake_http(self):
        seen = {}
        def fake(payload):
            seen.update(payload)
            return {"choices": [{"message": {"content": '{"final": "ok", "citations": ["a#0"]}'}}]}
        llm = OpenAICompatibleLLM(http=fake)
        out = llm.decide("question", [{"tool": "search_knowledge", "args": {"query": "q"}, "result": []}])
        self.assertEqual(out["citations"], ["a#0"])
        self.assertEqual(seen["messages"][0]["role"], "system")
        self.assertEqual(len(seen["messages"]), 4)

    def test_openai_client_requires_key(self):
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                OpenAICompatibleLLM()
        finally:
            if old: os.environ["OPENAI_API_KEY"] = old


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases(ROOT / "eval" / "cases.json")
        self.text = {c.chunk_id: c.text for c in CHUNKS}

    def test_retrieval_metrics(self):
        m = evaluate_retrieval(RETRIEVER, self.cases)
        self.assertGreaterEqual(m["hit@3"], 0.9)
        self.assertGreaterEqual(m["mrr"], 0.8)

    def test_answers_pass_all_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = evaluate_answers(make_agent(tmp), self.cases, self.text)
        failed = [row["question"] for row in r["rows"] if not row["pass"]]
        self.assertEqual(failed, [])

    def test_grounding_check_catches_invented_answer(self):
        class Liar:
            def decide(self, q, h):
                return {"final": "Employees get 99 days.", "citations": ["leave-policy.md#0"]}
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(Liar(), Toolbox(RETRIEVER, Path(tmp) / "t.jsonl"))
            r = evaluate_answers(agent, self.cases[:1], self.text)
        self.assertFalse(r["rows"][0]["pass"])
        self.assertFalse(r["rows"][0]["grounded"])


class GovernanceTests(unittest.TestCase):
    def test_recruiting_is_high_risk(self):
        uc = UseCase("CV ranking", "HR", "rank CVs", "recruiting", True, False)
        self.assertTrue(classify(uc).startswith("high risk"))

    def test_personal_data_external_model_flagged(self):
        uc = UseCase("Summaries", "IT", "summarize", "internal documents", True, True)
        self.assertIn("data processing agreement", register_entry(uc))

    def test_plain_summary_is_limited(self):
        uc = UseCase("Summaries", "IT", "summarize", "internal documents", False, False)
        self.assertTrue(classify(uc).startswith("limited risk"))


class CliTests(unittest.TestCase):
    def test_ask_and_register(self):
        import contextlib, io
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_main(["--tickets", str(Path(tmp) / "t.jsonl"), "ask", "What is the meal allowance for a full travel day?"])
                cli_main(["register", "--name", "N", "--owner", "O", "--purpose", "P", "--area", "recruiting"])
        out = buf.getvalue()
        self.assertIn("28 EUR", out)
        self.assertIn("high risk", out)


if __name__ == "__main__":
    unittest.main()
