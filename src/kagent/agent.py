"""The agent loop: ask the LLM for a decision, run the tool it picks, repeat until a final answer."""
from dataclasses import dataclass, field

from .llm import LLM
from .tools import Toolbox


@dataclass
class AgentResult:
    answer: str
    citations: list[str]
    trace: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, llm: LLM, tools: Toolbox, max_steps: int = 4):
        self.llm, self.tools, self.max_steps = llm, tools, max_steps

    def run(self, question: str) -> AgentResult:
        history: list[dict] = []
        for _ in range(self.max_steps):
            decision = self.llm.decide(question, history)
            if "final" in decision:
                return AgentResult(decision["final"], list(decision.get("citations", [])), history)
            name, args = decision["tool"], decision.get("args", {})
            try:
                result = self.tools.call(name, args)
            except (ValueError, TypeError) as exc:
                result = {"error": str(exc)}
            history.append({"tool": name, "args": args, "result": result})
        return AgentResult("Stopped after the step limit without a final answer.", [], history)
