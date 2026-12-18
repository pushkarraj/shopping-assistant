"""Assemble the LangGraph graphs.

Advanced graph (every technique, each one switchable from the RAG Lab):

    START → analyze_query ──Send per sub-question──┬→ lookup       ─┐
                            (in parallel)          ├→ procedure    ─┤
                                                   ├→ calculate    ─┼→ synthesize → verify_grounding ─→ END
                                                   └→ out_of_scope ─┘        ↑              │ unsupported (once)
                                                                             └──────────────┘

    lookup / procedure run the retrieval subgraph:
        hybrid_search → rerank → expand_context → grade_chunks ─none relevant (once)→ rewrite_query → hybrid_search
                                                               └→ write_answer
    calculate runs a tool agent:  agent ⇄ tools  (deterministic check tools)

Naive baseline (the RAG Lab's left column):

    START → dense_search → naive_answer → END

Pattern: Builder / composition root. The ONLY place that creates the LLM, the Pinecone
store, the registries, tools and nodes, and wires them together.
"""

import json
import logging
import operator
from typing import Annotated, Callable, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send

from assistant.config import Settings, build_llm, build_pinecone
from assistant.enums import NodeName, Route
from assistant.models import GroundingCheck, MetadataFilters, QueryPlan, RetrievalConfig, RetrievedChunk, TaskResult
from assistant.nodes import (
    AgentNode,
    AnalyzeQueryNode,
    DenseSearchNode,
    ExpandContextNode,
    GradeChunksNode,
    HybridSearchNode,
    NaiveAnswerNode,
    OutOfScopeNode,
    RerankNode,
    RewriteQueryNode,
    SynthesizeNode,
    VerifyGroundingNode,
    WriteAnswerNode,
)
from assistant.repositories import EvalRepository, ManualRepository, PineconeChunkStore
from assistant.tools import CheckTools

log = logging.getLogger(__name__)


class ManualState(TypedDict, total=False):
    """State of the advanced graph.

    `Annotated[type, reducer]` tells LangGraph how to MERGE updates instead of overwriting:
    - add_messages appends to the chat history;
    - operator.add concatenates lists, so parallel route branches each add their result.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    manual_id: str  # set by the UI; injected into tools and filters, never chosen by the LLM
    unit_id: str | None
    config: RetrievalConfig
    plan: QueryPlan | None
    results: Annotated[list[TaskResult], operator.add]
    draft: str
    grounding: GroundingCheck | None
    attempts: int
    needs_regeneration: bool
    steps: Annotated[list[str], operator.add]


class RetrievalState(TypedDict, total=False):
    """State of one retrieval run (one sub-question). Each parallel branch gets its own copy."""

    manual_id: str
    route: Route
    question: str  # the sub-question as planned
    query: str  # what is searched (may be rewritten)
    filters: MetadataFilters
    unit_filters: dict[str, str]
    config: RetrievalConfig
    candidates: list[RetrievedChunk]
    chunks: list[RetrievedChunk]
    pinecone_filter: dict
    retries: int
    answer: str
    steps: Annotated[list[str], operator.add]


class CalcState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    manual_id: str  # read by InjectedState("manual_id") inside the check tools
    steps: Annotated[list[str], operator.add]


class NaiveState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    manual_id: str
    config: RetrievalConfig
    chunks: list[RetrievedChunk]
    steps: Annotated[list[str], operator.add]


class ManualGraphBuilder:
    """Builds both compiled graphs and keeps the repositories the UI also needs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm = build_llm(settings)
        self.manuals = ManualRepository(settings.data_dir)
        self.questions = EvalRepository(settings.data_dir)
        self.store = PineconeChunkStore(build_pinecone(settings), settings)
        manifest_path = settings.data_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if not self.manifest:
            log.warning("No data/manifest.json: run `uv run python ingest.py` first; filters will be dropped")

    # ------------------------------------------------------------ subgraphs

    def _retrieval_graph(self) -> CompiledStateGraph:
        s = self.settings
        g = StateGraph(RetrievalState)
        g.add_node(NodeName.HYBRID_SEARCH, HybridSearchNode(self.store, self.manifest, s.top_k))
        g.add_node(NodeName.RERANK, RerankNode(self.store, s.rerank_top_n))
        g.add_node(NodeName.EXPAND_CONTEXT, ExpandContextNode(self.store))
        g.add_node(NodeName.GRADE_CHUNKS, GradeChunksNode(self.llm))
        g.add_node(NodeName.REWRITE_QUERY, RewriteQueryNode(self.llm, self.manuals))
        g.add_node(NodeName.WRITE_ANSWER, WriteAnswerNode(self.llm, self.manuals))
        g.add_edge(START, NodeName.HYBRID_SEARCH)
        g.add_edge(NodeName.HYBRID_SEARCH, NodeName.RERANK)
        g.add_edge(NodeName.RERANK, NodeName.EXPAND_CONTEXT)
        g.add_edge(NodeName.EXPAND_CONTEXT, NodeName.GRADE_CHUNKS)

        def after_grading(state: RetrievalState) -> str:
            # Corrective RAG: nothing relevant → rewrite the query and search once more.
            retry = not state["chunks"] and state["config"].grade_chunks and state.get("retries", 0) < 1
            return NodeName.REWRITE_QUERY if retry else NodeName.WRITE_ANSWER

        g.add_conditional_edges(NodeName.GRADE_CHUNKS, after_grading, [NodeName.REWRITE_QUERY, NodeName.WRITE_ANSWER])
        g.add_edge(NodeName.REWRITE_QUERY, NodeName.HYBRID_SEARCH)
        g.add_edge(NodeName.WRITE_ANSWER, END)
        return g.compile()

    def _calculate_graph(self) -> CompiledStateGraph:
        tools = CheckTools(self.manuals).build()
        g = StateGraph(CalcState)
        g.add_node(NodeName.AGENT, AgentNode(self.llm, tools, self.manuals))
        g.add_node(NodeName.TOOLS, ToolNode(tools))  # prebuilt: runs all tool calls of one AI message in parallel
        g.add_edge(START, NodeName.AGENT)
        # tools_condition returns "tools" if the last AI message has tool calls, else END.
        g.add_conditional_edges(NodeName.AGENT, tools_condition, {"tools": NodeName.TOOLS, END: END})
        g.add_edge(NodeName.TOOLS, NodeName.AGENT)
        return g.compile()

    # ------------------------------------------------------------ route wrappers (one TaskResult each)

    def _retrieval_route(self, route: Route, subgraph: CompiledStateGraph) -> Callable[[dict], dict]:
        """Run the retrieval subgraph inside a node, so only ONE TaskResult flows back.

        Calling `.invoke` inside a node still streams the subgraph's steps to the UI
        (stream with subgraphs=True).
        """

        def run(task: dict) -> dict:
            sq = task["sub"]
            out = subgraph.invoke({
                "manual_id": task["manual_id"], "route": route, "question": sq.query, "query": sq.query,
                "filters": sq.filters, "unit_filters": task["unit_filters"], "config": task["config"],
                "retries": 0, "steps": [],
            })
            result = TaskResult(index=task["index"], route=route, query=sq.query, answer=out["answer"], chunks=out["chunks"])
            return {"results": [result]}

        return run

    def _calculate_route(self, subgraph: CompiledStateGraph) -> Callable[[dict], dict]:
        def run(task: dict) -> dict:
            sq = task["sub"]
            out = subgraph.invoke({"messages": [HumanMessage(sq.query)], "manual_id": task["manual_id"], "steps": []})
            # Tool results become sources, so the grounding check can verify the numbers.
            sources = []
            for m in out["messages"]:
                if isinstance(m, ToolMessage):
                    try:
                        data = json.loads(m.content)
                    except ValueError:
                        data = {}
                    pages = data.get("pages") or [0]
                    sources.append(RetrievedChunk(
                        id=f"check:{m.name}:{len(sources)}", text=f"User-provided: {sq.query}\nCheck tool {m.name} result: {m.content}",
                        page_start=min(pages), page_end=max(pages), section_path=data.get("source", ""),
                        chunk_type="check", manual_id=task["manual_id"], added_by="tool",
                    ))
            result = TaskResult(index=task["index"], route=Route.CALCULATE, query=sq.query, answer=out["messages"][-1].text, chunks=sources)
            return {"results": [result]}

        return run

    def _out_of_scope_route(self) -> Callable[[dict], dict]:
        node = OutOfScopeNode(self.manuals)

        def run(task: dict) -> dict:
            answer = node.answer(task["manual_id"])
            return {"results": [TaskResult(index=task["index"], route=Route.OUT_OF_SCOPE, query=task["sub"].query, answer=answer)]}

        return run

    # ------------------------------------------------------------ main graphs

    def _dispatch(self, state: ManualState) -> list[Send]:
        """Conditional edge after the planner: one Send per sub-question, so all routes run IN PARALLEL."""
        manual = self.manuals.get(state["manual_id"])
        unit = next((u for u in manual.units if u.id == state.get("unit_id")), None)
        sends = []
        for i, sq in enumerate(state["plan"].sub_questions):
            payload = {
                "index": i, "sub": sq, "manual_id": manual.id, "config": state["config"],
                "unit_filters": unit.filters if unit else {},
            }
            sends.append(Send(ROUTE_NODES[sq.route], payload))
        return sends

    def build(self) -> CompiledStateGraph:
        s = self.settings
        retrieval = self._retrieval_graph()
        calculate = self._calculate_graph()
        g = StateGraph(ManualState)
        g.add_node(NodeName.ANALYZE_QUERY, AnalyzeQueryNode(self.llm, self.manuals, self.manifest, s.max_conversation_history))
        g.add_node(NodeName.LOOKUP, self._retrieval_route(Route.LOOKUP, retrieval))
        g.add_node(NodeName.PROCEDURE, self._retrieval_route(Route.PROCEDURE, retrieval))
        g.add_node(NodeName.CALCULATE, self._calculate_route(calculate))
        g.add_node(NodeName.OUT_OF_SCOPE, self._out_of_scope_route())
        g.add_node(NodeName.SYNTHESIZE, SynthesizeNode(self.llm))
        g.add_node(NodeName.VERIFY, VerifyGroundingNode(self.llm, self.manuals))

        g.add_edge(START, NodeName.ANALYZE_QUERY)
        g.add_conditional_edges(NodeName.ANALYZE_QUERY, self._dispatch, list(ROUTE_NODES.values()))
        for node in ROUTE_NODES.values():
            g.add_edge(node, NodeName.SYNTHESIZE)  # synthesize waits for every dispatched route
        g.add_edge(NodeName.SYNTHESIZE, NodeName.VERIFY)
        g.add_conditional_edges(
            NodeName.VERIFY, lambda st: NodeName.SYNTHESIZE if st.get("needs_regeneration") else END, [NodeName.SYNTHESIZE, END]
        )
        self.subgraphs = {"retrieval (lookup / procedure)": retrieval, "calculate": calculate}
        return g.compile()

    def build_naive(self) -> CompiledStateGraph:
        g = StateGraph(NaiveState)
        g.add_node(NodeName.DENSE_SEARCH, DenseSearchNode(self.store, self.settings.naive_top_k))
        g.add_node(NodeName.NAIVE_ANSWER, NaiveAnswerNode(self.llm))
        g.add_edge(START, NodeName.DENSE_SEARCH)
        g.add_edge(NodeName.DENSE_SEARCH, NodeName.NAIVE_ANSWER)
        g.add_edge(NodeName.NAIVE_ANSWER, END)
        return g.compile()


# Which main-graph node runs each route.
ROUTE_NODES: dict[Route, NodeName] = {
    Route.LOOKUP: NodeName.LOOKUP,
    Route.PROCEDURE: NodeName.PROCEDURE,
    Route.CALCULATE: NodeName.CALCULATE,
    Route.OUT_OF_SCOPE: NodeName.OUT_OF_SCOPE,
}


def initial_state(messages: list[AnyMessage], manual_id: str, unit_id: str | None, config: RetrievalConfig) -> dict:
    """Fresh per-turn state: the chat history plus the UI's selections."""
    return {"messages": messages, "manual_id": manual_id, "unit_id": unit_id, "config": config, "results": [], "steps": [], "attempts": 0}
