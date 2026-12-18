"""Graph nodes: each class is one box in the LangGraph diagram.

LangGraph's contract for a node is simple: it receives the current state and
returns a dict containing only the keys it wants to update. LangGraph merges
that dict into the state, using the reducers declared on the state class.

Patterns:
- Template Method: `BaseNode.__call__` is the fixed entry point LangGraph
  calls, and each subclass fills in `run()`.
- Strategy: `AgentNode` is a single class used twice, as the shopping agent
  and the support agent. Its behaviour comes from the prompt and toolset it
  is constructed with, not from subclassing.
- Dependency Injection: nodes receive the LLM and repositories in their
  constructors and never create them.
"""

import json
import logging
import time
from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from assistant.enums import Intent, NodeName
from assistant.models import Plan, SubTask
from assistant.prompts import COMPARE_PROMPT, PLANNER_PROMPT, SYNTHESIZER_PROMPT
from assistant.repositories import ProductRepository

log = logging.getLogger(__name__)


class BaseNode(ABC):
    """Shared skeleton for every node."""

    name: NodeName

    def __call__(self, state: dict) -> dict:
        # LangGraph calls the node like a function; the subclass supplies the logic.
        # Timing and error logging live here once, so every node gets them for free.
        start = time.perf_counter()
        try:
            update = self.run(state)
        except Exception:
            log.exception("Node %s failed after %.1fs", self.name, time.perf_counter() - start)
            raise  # LangGraph and the UI still see the error
        log.debug("Node %s done in %.2fs", self.name, time.perf_counter() - start)
        return update

    @abstractmethod
    def run(self, state: dict) -> dict: ...

    @staticmethod
    def recent(messages: list[AnyMessage], limit: int) -> list[AnyMessage]:
        """Last `limit` messages, widened back to the nearest human message.

        Cutting mid-turn could leave a tool result without the tool call
        that produced it, which LLM APIs reject.
        """
        start = max(0, len(messages) - limit)
        while start > 0 and not isinstance(messages[start], HumanMessage):
            start -= 1
        return messages[start:]

    @staticmethod
    def chat_only(messages: list[AnyMessage]) -> list[AnyMessage]:
        """Human messages and final AI answers only: no tool calls or results.

        Used by the planner. It only needs the conversation, and some
        providers reject tool messages when no tools are bound.
        """
        return [m for m in messages if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]

    @staticmethod
    def latest_question(messages: list[AnyMessage]) -> str:
        return next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))


# ---------------------------------------------------------------- main graph


class PlannerNode(BaseNode):
    """Splits the user's message into 1-4 sub-tasks, each tagged with a route.

    Uses structured output, so the plan comes back as a typed `Plan` object
    with no free-text parsing.
    """

    name = NodeName.PLANNER

    def __init__(self, llm: BaseChatModel, history_limit: int) -> None:
        # method="json_schema" uses the provider's native JSON mode. The default
        # (a forced tool call) is rejected by the LiteLLM/Bedrock gateway, and Gemini supports both.
        self.planner = llm.with_structured_output(Plan, method="json_schema")
        self.history_limit = history_limit

    def run(self, state: dict) -> dict:
        conversation = self.chat_only(self.recent(state["messages"], self.history_limit))
        plan = self.planner.invoke([SystemMessage(PLANNER_PROMPT), *conversation])
        if not plan or not plan.tasks:  # the model skipped the schema: treat it as one shopping task
            question = self.latest_question(state["messages"])
            plan = Plan(reasoning="Fallback plan.", tasks=[SubTask(intent=Intent.SHOPPING, request=question)])
            log.warning("Planner returned no tasks; falling back to one shopping task")
        log.info("Plan: %s | %s", " + ".join(t.intent for t in plan.tasks), plan.reasoning)
        return {"plan": plan}


class SynthesizerNode(BaseNode):
    """Joins the answers from the parallel routes into the final reply.

    It runs only after EVERY parallel route branch has finished. A single
    sub-task skips the LLM call and its answer is passed through unchanged,
    which saves a call and stops the reply from being rewritten.
    """

    name = NodeName.SYNTHESIZER

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def run(self, state: dict) -> dict:
        results = sorted(state["results"], key=lambda r: r.index)  # parallel branches finish in any order
        if len(results) == 1:
            return {"messages": [AIMessage(results[0].answer)]}
        answers = "\n\n".join(f"### Part {r.index + 1} ({r.intent}): {r.request}\n{r.answer}" for r in results)
        prompt = SYNTHESIZER_PROMPT.format(question=self.latest_question(state["messages"]), answers=answers)
        return {"messages": [AIMessage(self.llm.invoke([HumanMessage(prompt)]).text)]}


# ---------------------------------------------------------------- inside the route subgraphs


class AgentNode(BaseNode):
    """A tool-calling agent step (Strategy: same class, different prompt and tools).

    `bind_tools` tells the LLM which tools exist. The reply is an AIMessage that
    either answers the user or holds one or more `tool_calls`. If there are
    several, the following ToolNode runs them in parallel.
    """

    name = NodeName.AGENT

    def __init__(self, llm: BaseChatModel, tools: list[BaseTool], system_prompt: str, history_limit: int) -> None:
        self.llm = llm.bind_tools(tools)
        self.system_prompt = system_prompt
        self.history_limit = history_limit

    def run(self, state: dict) -> dict:
        messages = [SystemMessage(self.system_prompt), *self.recent(state["messages"], self.history_limit)]
        reply = self.llm.invoke(messages)
        for call in reply.tool_calls:
            log.info("Tool call: %s(%s)", call["name"], call["args"])
        # The `add_messages` reducer appends this reply to the subgraph's own message list.
        return {"messages": [reply]}


class FetchProductNode(BaseNode):
    """Looks up ONE product. The compare subgraph fans out one copy per product via `Send`.

    It receives the Send payload ({"query": ...}), not the full state. Its
    result goes into `compared_products`, whose `operator.add` reducer
    concatenates the outputs of all parallel copies.
    """

    name = NodeName.FETCH_PRODUCT

    def __init__(self, products: ProductRepository) -> None:
        self.products = products

    def run(self, state: dict) -> dict:
        product = self.products.find(state["query"])
        if product is None:
            log.warning("Compare: no product matches %r", state["query"])
        return {"compared_products": [product] if product else []}


class WriteComparisonNode(BaseNode):
    """Runs after all parallel fetches finish, and compares products from their descriptions and reviews."""

    name = NodeName.WRITE_COMPARISON

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def run(self, state: dict) -> dict:
        unique = {p.id: p for p in state["compared_products"]}.values()  # the same name twice -> one column
        prompt = COMPARE_PROMPT.format(
            question=state["request"],
            products=json.dumps([p.model_dump(exclude={"tags"}) for p in unique], indent=2),
        )
        return {"messages": [self.llm.invoke([HumanMessage(prompt)])]}
