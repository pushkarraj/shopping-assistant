"""Assemble the LangGraph graphs.

Main graph (multi-intent planner, map-reduce):

    START → planner ──Send per sub-task──┬→ shopping ─┐
                       (in parallel)     ├→ compare  ─┼→ synthesizer → END
                                         └→ support  ─┘

Each route is its own compiled subgraph:

    shopping:  agent ⇄ tools                    (parallel tool calls)
    compare:   Send × N → fetch_product → write_comparison   (parallel fetches)
    support:   agent ⇄ tools                    (parallel tool calls)

So a single question can run parallel work at three levels: routes, products, and tools.

Pattern: Builder / composition root. This is the ONLY place that creates the
LLM, repositories, tools and nodes, and wires them together. Every other
module just receives what it needs.
"""

import logging
import operator
from typing import Annotated, Callable, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send

from assistant.config import Settings, build_llm
from assistant.enums import Intent, NodeName
from assistant.models import Plan, Product, SubTask, TaskResult
from assistant.nodes import AgentNode, FetchProductNode, PlannerNode, SynthesizerNode, WriteComparisonNode
from assistant.prompts import SHOPPING_PROMPT, SUPPORT_PROMPT
from assistant.repositories import CustomerRepository, OrderRepository, ProductRepository, TicketRepository
from assistant.tools import build_catalog_tools, build_support_tools

log = logging.getLogger(__name__)


class ShoppingState(TypedDict):
    """State of the main graph.

    `Annotated[type, reducer]` tells LangGraph how to MERGE a node's update
    instead of overwriting the value:
    - add_messages: appends new messages to the chat history.
    - operator.add: concatenates lists, so parallel route branches each add
      their TaskResult without overwriting each other.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: str  # set by the UI; injected into tools, hidden from the LLM
    plan: Plan | None
    results: Annotated[list[TaskResult], operator.add]


class RouteState(TypedDict):
    """State of one route subgraph, i.e. one sub-task.

    Each parallel branch gets its own copy, so two support sub-tasks never
    see each other's tool calls.
    """

    messages: Annotated[list[AnyMessage], add_messages]  # history + this sub-task's request
    customer_id: str
    request: str
    product_queries: list[str]
    compared_products: Annotated[list[Product], operator.add]  # parallel fetch_product results


class ShoppingGraphBuilder:
    """Builds the compiled graph and keeps the repositories it created.

    The UI uses `builder.customers`, `builder.orders` and `builder.tickets` to
    show the "database".
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm = build_llm(settings)
        self.products = ProductRepository(settings.data_dir)
        self.customers = CustomerRepository(settings.data_dir)
        self.orders = OrderRepository(settings.data_dir)
        self.tickets = TicketRepository(settings.data_dir)

    # ------------------------------------------------------------ route subgraphs

    def _agent_route(self, tools: list, prompt: str) -> CompiledStateGraph:
        """The classic ReAct loop: the agent calls tools until it can answer."""
        g = StateGraph(RouteState)
        g.add_node(NodeName.AGENT, AgentNode(self.llm, tools, prompt, self.settings.max_conversation_history))
        g.add_node(NodeName.TOOLS, ToolNode(tools))  # prebuilt: runs all tool calls of one AI message in parallel
        g.add_edge(START, NodeName.AGENT)
        # tools_condition returns "tools" if the last AI message has tool calls, else END.
        g.add_conditional_edges(NodeName.AGENT, tools_condition, {"tools": NodeName.TOOLS, END: END})
        g.add_edge(NodeName.TOOLS, NodeName.AGENT)
        return g.compile()

    def _compare_route(self) -> CompiledStateGraph:
        """Map-reduce: fetch every product in parallel, then write one comparison."""

        def fan_out(state: RouteState) -> list[Send]:
            # One Send = one parallel fetch_product run with its own small input.
            return [Send(NodeName.FETCH_PRODUCT, {"query": q}) for q in state["product_queries"]]

        g = StateGraph(RouteState)
        g.add_node(NodeName.FETCH_PRODUCT, FetchProductNode(self.products))
        g.add_node(NodeName.WRITE_COMPARISON, WriteComparisonNode(self.llm))
        g.add_conditional_edges(START, fan_out, [NodeName.FETCH_PRODUCT])
        g.add_edge(NodeName.FETCH_PRODUCT, NodeName.WRITE_COMPARISON)  # waits for ALL fetches
        g.add_edge(NodeName.WRITE_COMPARISON, END)
        return g.compile()

    @staticmethod
    def _as_route_node(intent: Intent, subgraph: CompiledStateGraph) -> Callable[[dict], dict]:
        """Wrap a route subgraph so it returns ONE TaskResult to the main graph.

        The subgraph's working messages (tool calls and results) stay inside
        it; only the final answer flows back. Calling `.invoke` inside a node
        still streams the subgraph's own steps to the UI (stream with subgraphs=True).
        """

        def run_route(task: dict) -> dict:
            log.info("Route %s started: task %d %r", intent, task["index"] + 1, task["request"])
            out = subgraph.invoke(
                {
                    # This sub-task's request is the latest "user" message the route answers.
                    "messages": [*task["history"], HumanMessage(task["request"])],
                    "customer_id": task["customer_id"],
                    "request": task["request"],
                    "product_queries": task["product_queries"],
                    "compared_products": [],
                }
            )
            answer = out["messages"][-1].text
            return {"results": [TaskResult(index=task["index"], intent=intent, request=task["request"], answer=answer)]}

        return run_route

    # ------------------------------------------------------------ main graph

    @staticmethod
    def _dispatch(state: ShoppingState) -> list[Send]:
        """Conditional edge after the planner: one Send per sub-task, so all routes run IN PARALLEL.

        Each Send carries everything that route needs. A compare task without
        two named products is handed to shopping, which can search for them.
        """
        history = state["messages"][:-1]  # earlier turns; the route gets the rewritten request instead
        sends = []
        for i, task in enumerate(state["plan"].tasks):
            intent = task.intent
            if intent is Intent.COMPARE and len(task.product_queries) < 2:
                log.info("Task %d: compare with < 2 named products, handing to shopping", i + 1)
                intent = Intent.SHOPPING
            payload = {
                "index": i,
                "request": task.request,
                "product_queries": task.product_queries,
                "customer_id": state["customer_id"],
                "history": history,
            }
            sends.append(Send(ROUTE_NODES[intent], payload))
        return sends

    def build(self) -> CompiledStateGraph:
        s = self.settings
        catalog_tools = build_catalog_tools(self.products, self.orders)
        # Support can also browse the catalog (to pick exchange or alternative products).
        support_tools = (
            build_support_tools(self.products, self.orders, self.tickets, s.return_window_days)
            + catalog_tools[:2]  # search_products, get_product_details
        )
        routes = {
            Intent.SHOPPING: self._agent_route(catalog_tools, SHOPPING_PROMPT),
            Intent.COMPARE: self._compare_route(),
            Intent.SUPPORT: self._agent_route(support_tools, SUPPORT_PROMPT),
        }

        g = StateGraph(ShoppingState)
        g.add_node(NodeName.PLANNER, PlannerNode(self.llm, s.max_conversation_history))
        for intent, subgraph in routes.items():
            g.add_node(ROUTE_NODES[intent], self._as_route_node(intent, subgraph))
        g.add_node(NodeName.SYNTHESIZER, SynthesizerNode(self.llm))

        g.add_edge(START, NodeName.PLANNER)
        # The list of possible targets is only used to draw the graph correctly.
        g.add_conditional_edges(NodeName.PLANNER, self._dispatch, list(ROUTE_NODES.values()))
        for node in ROUTE_NODES.values():
            g.add_edge(node, NodeName.SYNTHESIZER)  # synthesizer waits for every dispatched route
        g.add_edge(NodeName.SYNTHESIZER, END)

        # The UI draws these subgraph diagrams in the graph panel.
        self.route_graphs = {ROUTE_NODES[i]: sg for i, sg in routes.items()}
        return g.compile()


# Which main-graph node runs each intent.
ROUTE_NODES: dict[Intent, NodeName] = {
    Intent.SHOPPING: NodeName.SHOPPING,
    Intent.COMPARE: NodeName.COMPARE,
    Intent.SUPPORT: NodeName.SUPPORT,
}
