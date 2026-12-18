"""Graph nodes: each class is one box in the LangGraph diagram.

A node receives the current state and returns a dict with only the keys it updates;
LangGraph merges that dict into the state using the reducers declared on the state class.

Patterns:
- Template Method: `BaseNode.__call__` is the fixed entry point (timing, error logging);
  each subclass fills in `run()`.
- Strategy: one `AgentNode` class runs the calculate agent; its prompt and tools decide what it does.
- Dependency Injection: nodes receive the LLM, the chunk store and the registries; they never create them.

Every technique node checks its switch in `RetrievalConfig`. When a switch is off the node
still runs, as a pass-through that logs "skipped (off)", so the UI timeline shows exactly
which technique was missing.
"""

import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from assistant.enums import ChunkStrategy, ChunkType, NodeName, Route
from assistant.models import GroundingCheck, MetadataFilters, QueryPlan, RelevanceGrades, RetrievedChunk, SubQuestion
from assistant.prompts import (
    CALCULATE_PROMPT,
    GRADER_PROMPT,
    LOOKUP_PROMPT,
    NAIVE_PROMPT,
    PLANNER_PROMPT,
    PROCEDURE_PROMPT,
    REGENERATE_PROMPT,
    REWRITE_PROMPT,
    SYNTHESIZE_PROMPT,
    VERIFY_PROMPT,
)
from assistant.repositories import ManualRepository, PineconeChunkStore
from assistant.tools import build_filter, check_citations, freshness_warning, sections_needing_warnings

log = logging.getLogger(__name__)

SKIPPED = "skipped (off)"


class BaseNode(ABC):
    """Shared skeleton for every node."""

    name: NodeName

    def __call__(self, state: dict) -> dict:
        # LangGraph calls the node like a function; timing and error logging live here once.
        start = time.perf_counter()
        try:
            update = self.run(state)
        except Exception:
            log.exception("Node %s failed after %.1fs", self.name, time.perf_counter() - start)
            raise
        log.debug("Node %s done in %.2fs", self.name, time.perf_counter() - start)
        return update

    @abstractmethod
    def run(self, state: dict) -> dict: ...

    def step(self, detail: str) -> dict:
        """One line for the UI's step timeline (the `steps` key has an `operator.add` reducer)."""
        log.info("%s: %s", self.name, detail)
        return {"steps": [f"{self.name}: {detail}"]}

    @staticmethod
    def latest_question(messages: list[AnyMessage]) -> str:
        return next(m.text for m in reversed(messages) if isinstance(m, HumanMessage))


def format_sources(chunks: list[RetrievedChunk]) -> str:
    """Numbered sources with page, section and type, so the LLM can cite [pN]."""
    return "\n\n".join(
        f"[S{i}] {c.citation} · {c.section_path or '-'} · {c.chunk_type}\n{c.text}" for i, c in enumerate(chunks, 1)
    )


# ================================================================ main graph


class AnalyzeQueryNode(BaseNode):
    """Planner (P9): splits the question into sub-questions, picks a route and extracts filters.

    Structured output returns a typed `QueryPlan`, so there is no free-text parsing. The
    filters it proposes are NOT trusted: `build_filter` validates them against the manifest.
    """

    name = NodeName.ANALYZE_QUERY

    def __init__(self, llm: BaseChatModel, manuals: ManualRepository, manifest: dict, history_limit: int) -> None:
        # method="json_schema" uses native JSON mode; the gateway rejects the default forced tool call.
        self.planner = llm.with_structured_output(QueryPlan, method="json_schema")
        self.manuals = manuals
        self.manifest = manifest
        self.history_limit = history_limit

    def run(self, state: dict) -> dict:
        question = self.latest_question(state["messages"])
        if not state["config"].decompose:
            plan = QueryPlan(reasoning="Decomposition off: one lookup.", sub_questions=[SubQuestion(route=Route.LOOKUP, query=question)])
            return {"plan": plan} | self.step(SKIPPED + " → 1 lookup")

        manual = self.manuals.get(state["manual_id"])
        values = self.manifest.get(manual.id, {}).get("values", {})
        unit = next((u for u in manual.units if u.id == state.get("unit_id")), None)
        prompt = PLANNER_PROMPT.format(
            manual_title=manual.title,
            doc_no=manual.doc_no,
            unit_label=manual.unit_label.lower(),
            unit=unit.label if unit else "none",
            sections=", ".join(values.get("section", [])),
            known_values=json.dumps({k: v for k, v in values.items() if k not in ("section", "codes") and v}),
        )
        history = [m for m in state["messages"][-self.history_limit :] if isinstance(m, HumanMessage | AIMessage)]
        plan = self.planner.invoke([SystemMessage(prompt), *history])
        if not plan or not plan.sub_questions:
            plan = QueryPlan(reasoning="Fallback plan.", sub_questions=[SubQuestion(route=Route.LOOKUP, query=question)])
            log.warning("Planner returned no sub-questions; falling back to one lookup")
        plan.sub_questions = plan.sub_questions[:3]
        routes = " + ".join(sq.route.value for sq in plan.sub_questions)
        return {"plan": plan} | self.step(f"{len(plan.sub_questions)} sub-question(s): {routes}")


class OutOfScopeNode(BaseNode):
    """Polite refusal without retrieval: the cheapest way not to hallucinate (P10)."""

    name = NodeName.OUT_OF_SCOPE

    def __init__(self, manuals: ManualRepository) -> None:
        self.manuals = manuals

    def answer(self, manual_id: str) -> str:
        m = self.manuals.get(manual_id)
        return f"That is not covered in {m.short_title} ({m.doc_no}). I only answer from the selected manual."

    def run(self, state: dict) -> dict:  # used as a plain function by the route wrapper
        return {"answer": self.answer(state["manual_id"])}


class SynthesizeNode(BaseNode):
    """Joins the parallel partial answers, or regenerates after a failed grounding check (P11)."""

    name = NodeName.SYNTHESIZE

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def run(self, state: dict) -> dict:
        results = sorted(state["results"], key=lambda r: r.index)  # parallel branches finish in any order
        question = self.latest_question(state["messages"])
        grounding = state.get("grounding")
        if grounding is not None and not grounding.grounded:  # second pass: fix the unsupported claims
            sources = format_sources([c for r in results for c in r.chunks])
            prompt = REGENERATE_PROMPT.format(
                claims="; ".join(grounding.unsupported_claims), question=question, answer=state["draft"], sources=sources
            )
            draft = self.llm.invoke([HumanMessage(prompt)]).text
            return {"draft": draft, "attempts": state.get("attempts", 0) + 1} | self.step("regenerated after grounding check")
        if len(results) == 1:  # nothing to merge: pass through, saving an LLM call
            return {"draft": results[0].answer} | self.step("1 part, passed through")
        parts = "\n\n".join(f"### Part {r.index + 1} ({r.route.value}): {r.query}\n{r.answer}" for r in results)
        draft = self.llm.invoke([HumanMessage(SYNTHESIZE_PROMPT.format(question=question, answers=parts))]).text
        return {"draft": draft} | self.step(f"merged {len(results)} parts")


class VerifyGroundingNode(BaseNode):
    """Grounding check (P11) plus the code rules that finish every answer.

    1. The LLM lists claims the sources don't support; code adds citations to pages
       that were never retrieved. One failure sends the draft back to `synthesize`.
    2. Code appends the freshness warning for an overdue document (P13).
    """

    name = NodeName.VERIFY

    def __init__(self, llm: BaseChatModel, manuals: ManualRepository, today: date | None = None) -> None:
        self.checker = llm.with_structured_output(GroundingCheck, method="json_schema")
        self.manuals = manuals
        self.today = today

    def run(self, state: dict) -> dict:
        draft, attempts = state["draft"], state.get("attempts", 0)
        chunks = [c for r in state["results"] for c in r.chunks]
        if not state["config"].verify or not chunks:
            reason = SKIPPED if not state["config"].verify else "no sources (refusal), nothing to check"
            return self._finish(state, draft, None) | self.step(reason)

        check = self.checker.invoke([HumanMessage(VERIFY_PROMPT.format(answer=draft, sources=format_sources(chunks)))])
        check = check or GroundingCheck(grounded=True)
        bad = check_citations(draft, chunks)
        if bad:
            check = GroundingCheck(grounded=False, unsupported_claims=[*check.unsupported_claims, f"citations to unretrieved pages: {', '.join(bad)}"])
        if not check.grounded and attempts < 1:
            return {"grounding": check, "needs_regeneration": True} | self.step(f"✗ {len(check.unsupported_claims)} unsupported claim(s), regenerating")
        verdict = "✓ grounded" if check.grounded else f"⚠ still {len(check.unsupported_claims)} unsupported claim(s), flagged"
        return self._finish(state, draft, check) | self.step(verdict)

    def _finish(self, state: dict, draft: str, check: GroundingCheck | None) -> dict:
        notes = []
        if check is not None and not check.grounded:
            notes.append("⚠ Not fully verified against the manual: " + "; ".join(check.unsupported_claims))
        manual = self.manuals.get(state["manual_id"])
        if stale := freshness_warning(manual, self.today or date.today()):
            notes.append("⚠ " + stale)
        final = draft + ("\n\n" + "\n\n".join(notes) if notes else "")
        return {"grounding": check, "needs_regeneration": False, "messages": [AIMessage(final)]}


# ================================================================ retrieval subgraph (lookup / procedure)


class HybridSearchNode(BaseNode):
    """Hybrid search (P6) with validated metadata filters (P7) and the manual scope (P14)."""

    name = NodeName.HYBRID_SEARCH

    def __init__(self, store: PineconeChunkStore, manifest: dict, top_k: int) -> None:
        self.store = store
        self.manifest = manifest
        self.top_k = top_k

    def run(self, state: dict) -> dict:
        cfg = state["config"]
        notes: list[str] = []
        pc_filter: dict = {}
        if cfg.use_filters:
            known = self.manifest.get(state["manual_id"], {}).get("values", {})
            pc_filter, notes = build_filter(state["filters"], known, state["unit_filters"])
        scoped = cfg.scope_to_manual
        search = dict(
            manual_id=state["manual_id"] if scoped else None,
            strategy=cfg.strategy,
            alpha=cfg.alpha,
            top_k=self.top_k,
            allow_unscoped=not scoped,  # only the RAG Lab turns the scope off
        )
        hits = self.store.search(state["query"], filters=pc_filter, **search)
        if not hits and pc_filter:  # an over-narrow filter looks exactly like "not in the manual"
            notes.append("no hits with filters, retried without")
            hits = self.store.search(state["query"], filters={}, **search)
        filters = ", ".join(f"{k}={list(v.values())[0]}" for k, v in pc_filter.items()) or "none"
        scope = state["manual_id"] if scoped else "ALL MANUALS"
        detail = f"α {cfg.alpha:.1f} · scope {scope} · filters {filters} · {len(hits)} hits" + (f" ({'; '.join(notes)})" if notes else "")
        return {"candidates": hits, "pinecone_filter": pc_filter} | self.step(detail)


class RerankNode(BaseNode):
    """Cross-encoder reranking (P8): the top 20 by similarity → the top 5 by relevance."""

    name = NodeName.RERANK

    def __init__(self, store: PineconeChunkStore, top_n: int) -> None:
        self.store = store
        self.top_n = top_n

    def run(self, state: dict) -> dict:
        candidates = state["candidates"]
        if not state["config"].use_rerank:
            return {"chunks": candidates[: self.top_n]} | self.step(f"{SKIPPED}, kept top {self.top_n} by similarity")
        ranked = self.store.rerank(state["query"], candidates, self.top_n)
        moved = [f"#{candidates.index(next(c for c in candidates if c.id == r.id)) + 1}→#{i + 1}" for i, r in enumerate(ranked)]
        return {"chunks": ranked} | self.step(f"{len(candidates)}→{len(ranked)} ({', '.join(moved)})")


class ExpandContextNode(BaseNode):
    """Context expansion (P4, P5): neighbouring chunks of the same section, plus the section's warnings.

    The warning rule is code, not prompt: a procedure answer always gets the WARNING
    chunks of the sections it draws from.
    """

    name = NodeName.EXPAND_CONTEXT

    def __init__(self, store: PineconeChunkStore) -> None:
        self.store = store

    def run(self, state: dict) -> dict:
        cfg, chunks = state["config"], state["chunks"]
        if not cfg.expand_context or not chunks:
            return self.step(SKIPPED if not cfg.expand_context else "nothing to expand")
        have = {c.id for c in chunks}
        # Neighbours: a procedure split across chunk boundaries comes back whole.
        wanted = [
            nid
            for c in chunks[:3]
            if c.chunk_type in (ChunkType.PROCEDURE.value, ChunkType.TABLE.value) or state["route"] is Route.PROCEDURE
            for nid in self.store.neighbour_ids(c, cfg.strategy)
            if nid not in have
        ]
        neighbours = []
        sections = {c.metadata.get("section") for c in chunks}
        for n in self.store.fetch(list(dict.fromkeys(wanted)), cfg.strategy):
            if n.metadata.get("section") in sections and n.id not in have:  # same top-level section, or it's just noise
                n.added_by = "neighbour"
                neighbours.append(n)
                have.add(n.id)
        warnings = []
        if state["route"] is Route.PROCEDURE:
            for w in self.store.section_warnings(state["query"], state["manual_id"], sections_needing_warnings(chunks)):
                if w.id not in have:
                    w.added_by = "warning"
                    warnings.append(w)
                    have.add(w.id)
        return {"chunks": [*warnings, *chunks, *neighbours]} | self.step(f"+{len(neighbours)} neighbour(s), +{len(warnings)} warning(s)")


class GradeChunksNode(BaseNode):
    """Relevance grading (P10, corrective RAG): drop chunks that don't help; none left → rewrite once."""

    name = NodeName.GRADE_CHUNKS

    def __init__(self, llm: BaseChatModel) -> None:
        self.grader = llm.with_structured_output(RelevanceGrades, method="json_schema")

    def run(self, state: dict) -> dict:
        chunks = state["chunks"]
        if not state["config"].grade_chunks or not chunks:
            return self.step(SKIPPED if not state["config"].grade_chunks else "no chunks to grade")
        listing = "\n\n".join(f"id={c.id} ({c.citation}, {c.section_path})\n{c.text[:1200]}" for c in chunks)
        grades = self.grader.invoke([HumanMessage(GRADER_PROMPT.format(question=state["question"], chunks=listing))])
        relevant = set(grades.relevant_ids if grades else [c.id for c in chunks])
        kept = [c for c in chunks if c.id in relevant and c.added_by != "warning"]
        if kept:  # safety warnings stay whenever the procedure itself is relevant
            kept = [c for c in chunks if c.id in relevant or c.added_by == "warning"]
        return {"chunks": kept} | self.step(f"{len(kept)}/{len(chunks)} relevant")


class RewriteQueryNode(BaseNode):
    """Query rewriting: one retry with the manual's vocabulary before giving up."""

    name = NodeName.REWRITE_QUERY

    def __init__(self, llm: BaseChatModel, manuals: ManualRepository) -> None:
        self.llm = llm
        self.manuals = manuals

    def run(self, state: dict) -> dict:
        title = self.manuals.get(state["manual_id"]).title
        query = self.llm.invoke([HumanMessage(REWRITE_PROMPT.format(manual_title=title, query=state["query"]))]).text.strip()
        # Also relax the planner's filters: a wrong guess (e.g. chunk_type=table) is a common cause of
        # "nothing relevant". The manual scope and the selected unit still apply.
        return {"query": query, "filters": MetadataFilters(), "retries": state.get("retries", 0) + 1} | self.step(
            f"→ {query!r}, planner filters relaxed"
        )


class WriteAnswerNode(BaseNode):
    """Writes one route's answer from its chunks. No chunks → a fixed refusal, no LLM call."""

    name = NodeName.WRITE_ANSWER

    def __init__(self, llm: BaseChatModel, manuals: ManualRepository) -> None:
        self.llm = llm
        self.manuals = manuals

    def run(self, state: dict) -> dict:
        manual = self.manuals.get(state["manual_id"])
        if not state["chunks"]:
            return {"answer": f"That is not covered in {manual.short_title}."} | self.step("no relevant chunks → refusal")
        template = PROCEDURE_PROMPT if state["route"] is Route.PROCEDURE else LOOKUP_PROMPT
        prompt = template.format(manual_title=manual.short_title, question=state["question"], sources=format_sources(state["chunks"]))
        answer = self.llm.invoke([HumanMessage(prompt)]).text
        return {"answer": answer} | self.step(f"{state['route'].value} answer from {len(state['chunks'])} chunks")


# ================================================================ calculate subgraph


class AgentNode(BaseNode):
    """A tool-calling agent step. `bind_tools` lists the tools; several tool calls in one reply run in parallel."""

    name = NodeName.AGENT

    def __init__(self, llm: BaseChatModel, tools: list[BaseTool], manuals: ManualRepository) -> None:
        self.llm = llm.bind_tools(tools)
        self.manuals = manuals

    def run(self, state: dict) -> dict:
        title = self.manuals.get(state["manual_id"]).short_title
        reply = self.llm.invoke([SystemMessage(CALCULATE_PROMPT.format(manual_title=title)), *state["messages"]])
        calls = ", ".join(c["name"] for c in reply.tool_calls)
        # The `add_messages` reducer appends this reply to the subgraph's message list.
        return {"messages": [reply]} | self.step(f"tool calls: {calls}" if calls else "answered")


# ================================================================ naive baseline graph


class DenseSearchNode(BaseNode):
    """Tutorial RAG retrieval: fixed-size chunks, dense only, top 4, no filters, no rerank."""

    name = NodeName.DENSE_SEARCH

    def __init__(self, store: PineconeChunkStore, top_k: int) -> None:
        self.store = store
        self.top_k = top_k

    def run(self, state: dict) -> dict:
        scoped = state["config"].scope_to_manual
        hits = self.store.search(
            self.latest_question(state["messages"]),
            manual_id=state["manual_id"] if scoped else None,
            strategy=ChunkStrategy.NAIVE,
            alpha=1.0,
            top_k=self.top_k,
            allow_unscoped=not scoped,
        )
        return {"chunks": hits} | self.step(f"dense only · naive chunks · top {self.top_k} · {len(hits)} hits")


class NaiveAnswerNode(BaseNode):
    name = NodeName.NAIVE_ANSWER

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def run(self, state: dict) -> dict:
        sources = "\n\n".join(f"(page {c.page_start}) {c.text}" for c in state["chunks"])
        prompt = NAIVE_PROMPT.format(question=self.latest_question(state["messages"]), sources=sources)
        return {"messages": [AIMessage(self.llm.invoke([HumanMessage(prompt)]).text)]} | self.step("answered")
