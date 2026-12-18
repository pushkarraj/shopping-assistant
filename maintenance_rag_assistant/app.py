"""ManualMind: a maintenance copilot that answers only from the selected equipment manual.

Run with: uv run streamlit run app.py

Five tabs:
- Chat:           ask questions; each reply shows its step timeline and source chunk cards.
- RAG Lab:        one ladder question through naive RAG and advanced RAG side by side,
                  with every technique switchable (the demo of what each one fixes).
- Knowledge base: what ingestion produced: parse stats, metadata values, naive vs semantic chunks per page.
- Scorecard:      run the question ladder through both systems and compare.
- Agent graph:    the LangGraph diagrams.

How the live trace works: `graph.stream(..., stream_mode=["updates", "values"], subgraphs=True)`
yields (namespace, mode, chunk). Namespace () is the main graph; ("lookup:<id>",) is a step
inside the retrieval subgraph running for one sub-question. Each node returns a `steps` line,
which becomes one row of the timeline.
"""

import io
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pdfplumber
import streamlit as st
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables.graph import NodeStyles
from pydantic import ValidationError

from assistant.config import get_settings
from assistant.enums import Approach, ChunkStrategy, ChunkType, Difficulty, NodeName, Route
from assistant.evaluation import Evaluator
from assistant.graph import ROUTE_NODES, ManualGraphBuilder, initial_state
from assistant.ingestion import load_chunks
from assistant.models import RetrievalConfig, RetrievedChunk

log = logging.getLogger("app")

NODE_ICONS = {
    NodeName.ANALYZE_QUERY: ":material/route:",
    NodeName.LOOKUP: ":material/search:",
    NodeName.PROCEDURE: ":material/format_list_numbered:",
    NodeName.CALCULATE: ":material/calculate:",
    NodeName.OUT_OF_SCOPE: ":material/block:",
    NodeName.SYNTHESIZE: ":material/merge:",
    NodeName.VERIFY: ":material/verified:",
    NodeName.HYBRID_SEARCH: ":material/manage_search:",
    NodeName.RERANK: ":material/sort:",
    NodeName.EXPAND_CONTEXT: ":material/unfold_more:",
    NodeName.GRADE_CHUNKS: ":material/rule:",
    NodeName.REWRITE_QUERY: ":material/edit:",
    NodeName.WRITE_ANSWER: ":material/edit_note:",
    NodeName.AGENT: ":material/smart_toy:",
    NodeName.TOOLS: ":material/build:",
}
ROUTE_COLORS = {Route.LOOKUP: "blue", Route.PROCEDURE: "green", Route.CALCULATE: "orange", Route.OUT_OF_SCOPE: "gray"}
TYPE_COLORS = {"warning": "red", "table": "blue", "procedure": "green", "text": "gray", "check": "violet"}
TIER_HINTS = {
    Difficulty.EASY: "One fact from one place.",
    Difficulty.MEDIUM: "Tables, exact codes, document metadata.",
    Difficulty.HARD: "Procedures with warnings, calculations, variants, refusals.",
    Difficulty.EXPERT: "Several questions in one; parallel sub-questions.",
}
TAB_CHAT, TAB_LAB, TAB_KB, TAB_SCORE, TAB_COST, TAB_GRAPH = (
    ":material/forum: Chat",
    ":material/science: RAG Lab",
    ":material/library_books: Knowledge base",
    ":material/scoreboard: Scorecard",
    ":material/payments: Cost analysis",
    ":material/account_tree: Agent graph",
)


# ---------- one-time setup ----------
@st.cache_resource
def get_builder() -> ManualGraphBuilder:
    """Created once per server process (Builder pattern: one call wires up the whole app)."""
    return ManualGraphBuilder(get_settings())


@st.cache_resource
def get_graphs():
    b = get_builder()
    return b.build(), b.build_naive()


@st.cache_data(max_entries=64)
def page_png(manual_id: str, page: int) -> bytes:
    """One manual page as a PNG, for the source preview (rendered once, then cached)."""
    b = get_builder()
    with pdfplumber.open(b.manuals.pdf_path(b.manuals.get(manual_id))) as pdf:
        img = pdf.pages[page - 1].to_image(resolution=110).original
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data
def snapshot(manual_id: str, strategy: str) -> list[dict]:
    return [c.model_dump(mode="json") for c in load_chunks(get_settings().chunks_dir, manual_id, ChunkStrategy(strategy))]


def mermaid(graph) -> str:
    """LangGraph's own Mermaid export, cleaned so it reads in light AND dark mode.

    Explicit colours (dark text on light boxes), and plain-text labels: Streamlit renders
    Mermaid without HTML labels, so `<p>__start__</p>` would show as raw tags.
    """
    node = "fill:#E0E1FB,stroke:#5B5BD6,stroke-width:1.5px,color:#14151C"
    edge = "fill:#C9F2E9,stroke:#0F9D8A,color:#14151C"
    text = graph.get_graph().draw_mermaid(node_colors=NodeStyles(default=node, first=edge, last=edge))
    text = text.replace("<p>__start__</p>", "start").replace("<p>__end__</p>", "end")
    # Drop the HTML tool list. No brackets in the replacement: `(...)` is Mermaid's node-shape syntax.
    return re.sub(r"<hr/><small><em>__tools = [^<]*</em></small>", ": 5 check tools", text)


# ---------- step trace ----------
def describe(node: str, update: dict) -> tuple[str, list]:
    """One LangGraph update → (one-line summary, details) for the step timeline."""
    lines = update.get("steps") or []
    summary = lines[-1].split(": ", 1)[-1] if lines else ""
    details: list = []
    if node == NodeName.ANALYZE_QUERY and update.get("plan"):
        plan = update["plan"]
        routes = " ".join(f":{ROUTE_COLORS[sq.route]}-badge[{sq.route.value}]" for sq in plan.sub_questions)
        parallel = f" :violet-badge[:material/bolt: {len(plan.sub_questions)} in parallel]" if len(plan.sub_questions) > 1 else ""
        summary = f"Planned {routes}{parallel}"
        details = [f"_{plan.reasoning}_"]
        for i, sq in enumerate(plan.sub_questions, 1):
            filters = {k: v for k, v in sq.filters.model_dump(mode="json").items() if v}
            details.append(f"**{i}.** :{ROUTE_COLORS[sq.route]}-badge[{sq.route.value}] {sq.query}" + (f" · filters `{filters}`" if filters else ""))
    elif node in ROUTE_NODES.values() and update.get("results"):
        r = update["results"][0]
        summary = f"Part {r.index + 1} done ({len(r.chunks)} sources)"
    elif node in (NodeName.HYBRID_SEARCH, NodeName.RERANK, NodeName.EXPAND_CONTEXT, NodeName.GRADE_CHUNKS):
        chunks = update.get("candidates") or update.get("chunks") or []
        if chunks:
            details = [{"table": [chunk_row(c) for c in chunks[:20]]}]
    elif node == NodeName.TOOLS:
        results = [m for m in update.get("messages", []) if isinstance(m, ToolMessage)]
        summary = f"Ran {', '.join(f'`{m.name}`' for m in results)}" + (" :violet-badge[:material/bolt: parallel]" if len(results) > 1 else "")
        details = [{"json": m.content} for m in results]
    return summary or node, details


def chunk_row(c: RetrievedChunk) -> dict:
    return {
        "page": c.citation, "type": c.chunk_type, "section": c.section_path, "score": round(c.score, 3),
        "rerank": None if c.rerank_score is None else round(c.rerank_score, 3), "added by": c.added_by,
    }


def step_label(s: dict) -> str:
    where = f":{ROUTE_COLORS[Route(s['route'])]}-badge[{s['route']} #{s['branch']}] " if s["route"] else ""
    return f"{where}{NODE_ICONS.get(s['node'], '')} **{s['node']}** · {s['summary']}"


def render_details(target, details: list) -> None:
    for d in details:
        if isinstance(d, str):
            target.markdown(d)
        elif "table" in d:
            target.dataframe(d["table"], hide_index=True, alt="Retrieved chunks with page, type, section and scores")
        else:
            try:
                body = json.dumps(json.loads(d["json"]), indent=2)
            except (TypeError, ValueError):
                body = str(d["json"])
            target.code(body, language="json", wrap_lines=True)


def stream_steps(graph, inputs: dict, thinking) -> tuple[list[dict], dict]:
    """Run the graph, drawing one timeline row per node update. Returns (steps, final state)."""
    steps, branches, final = [], {}, {}
    for namespace, mode, chunk in graph.stream(inputs, stream_mode=["updates", "values"], subgraphs=True):
        if mode == "values":
            if not namespace:
                final = chunk
            continue
        route = namespace[0].split(":")[0] if namespace else None
        branch = branches.setdefault(namespace[0], len(branches) + 1) if namespace else None
        for node, update in chunk.items():
            summary, details = describe(node, update or {})
            step = {"route": route, "branch": branch, "node": node, "summary": summary, "details": details}
            steps.append(step)
            render_details(thinking.status(step_label(step), type="step", state="complete"), details)
        thinking.update(label=f":shimmer[Thinking · {len(steps)} steps]")
    return steps, final


# ---------- sources ----------
@st.dialog("Manual page", width="large")
def show_page(manual_id: str, page: int) -> None:
    st.image(page_png(manual_id, page), caption=f"Page {page}", alt=f"Page {page} of the selected manual", width="stretch")


def source_cards(chunks: list[RetrievedChunk], key: str) -> None:
    """One bordered card per source chunk: page, type, how it got there, scores and the text."""
    for i, c in enumerate(chunks):
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.badge(c.citation, icon=":material/description:", color="primary")
                st.badge(c.chunk_type, color=TYPE_COLORS.get(c.chunk_type, "gray"))
                if c.added_by != "search":
                    st.badge(f"added: {c.added_by}", icon=":material/add_circle:", color="orange")
                scores = f"hybrid {c.score:.3f}" + (f" · rerank {c.rerank_score:.3f}" if c.rerank_score is not None else "")
                st.caption(scores if c.score or c.rerank_score is not None else "")
                if c.page_start:
                    st.button("", key=f"{key}_page_{i}", icon=":material/preview:", help=f"View page {c.page_start}",
                              type="tertiary", on_click=show_page, args=(c.manual_id, c.page_start))
            st.caption(c.section_path or "—")
            with st.expander("Chunk text", type="compact"):
                st.markdown(c.text)


def check_toasts(results) -> None:
    """Toast every failed check-tool result (e.g. voltage imbalance over the limit)."""
    for r in results:
        for c in r.chunks:
            if c.chunk_type != "check":
                continue
            try:
                data = json.loads(c.text.split("result: ", 1)[1])
            except (IndexError, ValueError):
                continue
            if data.get("verdict") == "FAIL":
                st.toast(f"**{data['check']}** {data['value']} {data['unit']} exceeds the {data['limit']} limit",
                         icon=":material/warning:", duration="long")


# ---------- page ----------
try:
    settings = get_settings()
except ValidationError as e:
    st.error(str(e), title="Configuration error in .env", icon=":material/error:")
    st.stop()

st.set_page_config(page_title=settings.app_title, page_icon=":material/build:", layout="wide")
builder = get_builder()
graph, naive_graph = get_graphs()
manuals = {m.id: m for m in builder.manuals.all()}
state = st.session_state
state.setdefault("history", [])
state.setdefault("turns", [])
state.setdefault("scores", {})


def reset_chat() -> None:
    state.history, state.turns = [], []


def ask(question: str, unit: str | None) -> None:
    """Sample-question callback: pick its unit, queue the question, switch to Chat."""
    state.unit = unit
    state.pending = question
    state.main_tab = TAB_CHAT


# ----- sidebar -----
with st.sidebar:
    st.title(settings.app_title, icon=":material/handyman:", anchor=False)
    manual_id = st.selectbox(
        "Manual", manuals, key="manual", on_change=reset_chat,
        format_func=lambda mid: f"{manuals[mid].short_title} · {manuals[mid].doc_no}",
    )
    manual = manuals[manual_id]
    if state.get("unit") not in [None, *(u.id for u in manual.units)]:
        state.unit = None  # the unit belonged to the other manual
    units = {u.id: u for u in manual.units}
    unit_id = st.selectbox(
        manual.unit_label, [None, *units], key="unit",
        format_func=lambda uid: "Any" if uid is None else units[uid].label,
        help="Narrows retrieval to sections that apply to this unit (metadata filter).",
    )
    with st.container(horizontal=True, gap="small"):
        st.badge(settings.llm_provider, icon=":material/memory:", color="violet")
        st.badge(settings.model_name, color="gray")
        st.badge(f"Pinecone · {settings.pinecone_index}", icon=":material/database:", color="blue")
        if settings.langsmith_tracing:
            st.badge("LangSmith", icon=":material/monitoring:", color="green", help=f"Project: {settings.langsmith_project}")
    if manual.is_overdue(date.today()):
        st.warning(f"Review was due {manual.next_review:%d %b %Y}. Answers carry a freshness warning.",
                   title="Document review overdue", icon=":material/history:")

    st.subheader("Try a question", anchor=False)
    for tier, questions in builder.questions.by_tier(manual_id).items():
        if not questions:
            continue
        with st.expander(f"{tier} · {len(questions)}", expanded=tier is Difficulty.EASY):
            st.caption(TIER_HINTS[tier])
            with st.container(gap=None):
                for q in questions:
                    st.button(q.question, key=f"sample_{q.id}", type="tertiary", on_click=ask, args=(q.question, q.unit), width="stretch")
    st.button("New chat", key="clear_chat", icon=":material/edit_square:", on_click=reset_chat, width="stretch")

chat_tab, lab_tab, kb_tab, score_tab, cost_tab, graph_tab = st.tabs(
    [TAB_CHAT, TAB_LAB, TAB_KB, TAB_SCORE, TAB_COST, TAB_GRAPH], key="main_tab", on_change="rerun"
)

# ----- RAG Lab -----
with lab_tab:
    if lab_tab.open:
        ladder = {q.id: q for q in builder.questions.for_manual(manual_id)}
        qid = st.selectbox("Ladder question", ladder, key="lab_q", format_func=lambda i: f"Q{i} · {ladder[i].tier} · {ladder[i].question}")
        q = ladder[qid]
        with st.container(horizontal=True, gap="small"):
            for p in q.problems:
                st.badge(p, icon=":material/bug_report:", color="red")
            st.caption(f"Expected: {', '.join(q.expected_facts) or 'a refusal'} · pages {q.expected_pages}")

        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                strategy = st.segmented_control("Chunking", list(ChunkStrategy), default=ChunkStrategy.SEMANTIC, key="lab_strategy")
                alpha = st.slider("Hybrid α (1 = semantic, 0 = keyword)", 0.0, 1.0, settings.hybrid_alpha, 0.1, key="lab_alpha")
            with st.container(horizontal=True):
                toggles = {
                    "use_filters": st.toggle("Metadata filters", True, key="lab_filters"),
                    "use_rerank": st.toggle("Rerank", True, key="lab_rerank"),
                    "expand_context": st.toggle("Context expansion", True, key="lab_expand"),
                    "grade_chunks": st.toggle("Relevance grading", True, key="lab_grade"),
                    "decompose": st.toggle("Decomposition", True, key="lab_decompose"),
                    "verify": st.toggle("Grounding check", True, key="lab_verify"),
                }
            scope_off = st.toggle(":red[Scope off (demo of the failure)]", False, key="lab_scope_off",
                                  help="Search ALL manuals instead of the selected one. Applies to both columns.")
        config = RetrievalConfig(strategy=strategy or ChunkStrategy.SEMANTIC, alpha=alpha, scope_to_manual=not scope_off, **toggles)

        if st.button("Run naive vs advanced", key="lab_run", type="primary", icon=":material/play_arrow:"):
            evaluator = Evaluator(graph, naive_graph)
            with st.spinner("Running both pipelines in parallel…"), ThreadPoolExecutor(2) as pool:
                naive_f = pool.submit(evaluator.run_naive, q, config)
                adv_f = pool.submit(evaluator.run_advanced, q, config)
                try:
                    state.lab = {"qid": qid, "naive": naive_f.result(), "advanced": adv_f.result()}
                except Exception as e:  # keep the demo alive
                    log.exception("Lab run failed")
                    st.error(f"{type(e).__name__}: {e}", icon=":material/error:")

        lab = state.get("lab")
        if lab and lab["qid"] == qid:
            columns = st.columns(2, border=True)
            for col, name in zip(columns, ("naive", "advanced")):
                r = lab[name]
                with col:
                    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                        st.subheader("Naive RAG" if name == "naive" else "Advanced RAG", anchor=False)
                        st.badge("PASS" if r.passed else "FAIL", color="green" if r.passed else "red",
                                 icon=":material/check_circle:" if r.passed else ":material/cancel:")
                        st.caption(f"{r.latency_s}s · pages {r.pages}")
                    with st.container(horizontal=True, gap="small"):
                        for f in r.facts_found:
                            st.badge(f, icon=":material/check:", color="green")
                        for f in r.facts_missing:
                            st.badge(f, icon=":material/close:", color="red")
                        if not r.refusal_ok:
                            st.badge("refusal wrong", icon=":material/close:", color="red")
                        if r.grounded is not None:
                            st.badge("grounded" if r.grounded else "unverified claims", color="green" if r.grounded else "orange")
                    st.markdown(r.answer)
                    with st.expander(f"Steps ({len(r.steps)})", type="compact"):
                        for s in r.steps:
                            st.markdown(f"- {s}")
        else:
            st.info("Pick a question, set the switches, and run. Turn techniques off to see which failure each one prevents.",
                    icon=":material/science:")

# ----- Knowledge base -----
with kb_tab:
    if kb_tab.open:
        entry = builder.manifest.get(manual_id)
        if not entry:
            st.warning("Not ingested yet. Run `uv run python ingest.py`.", icon=":material/warning:")
        else:
            stats, counts = entry.get("parse_stats", {}), entry["counts"]
            with st.container(horizontal=True):
                st.metric("Pages", stats.get("pages", "—"), border=True)
                st.metric("Tables", stats.get("tables", 0), border=True)
                st.metric("Warnings", stats.get("warnings", 0), border=True)
                st.metric("Boilerplate lines removed", stats.get("boilerplate_lines_removed", 0), border=True)
                st.metric("Naive chunks", counts["naive"], border=True)
                st.metric("Semantic chunks", counts["semantic"], border=True)
            st.caption(f"Ingested {entry['ingested_at']} · {entry['doc_no']}")

            st.subheader("Metadata values (what filters can use)", anchor=False)
            st.table({field: ", ".join(values) or "—" for field, values in entry["values"].items()},
                     alt=f"Metadata values found in {manual.short_title}, per filterable field")

            st.subheader("Chunk inspector", anchor=False)
            page = st.slider("Page", 1, int(stats.get("pages", 1)), min(28, int(stats.get("pages", 1))), key="kb_page")
            left, mid, right = st.columns([1, 1, 1])
            for col, strategy_name in ((left, "naive"), (mid, "semantic")):
                with col:
                    rows = [c for c in snapshot(manual_id, strategy_name) if c["page_start"] <= page <= c["page_end"]]
                    st.markdown(f"**{strategy_name.title()}** · {len(rows)} chunk(s) on this page")
                    for c in rows:
                        with st.container(border=True):
                            with st.container(horizontal=True, gap="small"):
                                st.badge(c["id"].rsplit(":", 1)[-1], color="gray")
                                st.badge(c["chunk_type"], color=TYPE_COLORS.get(c["chunk_type"], "gray"))
                                for k, v in c["extra"].items():
                                    st.badge(f"{k}: {v if not isinstance(v, list) else len(v)}", color="blue")
                            st.caption(" › ".join(c["section_path"]) or "no section")
                            st.text(c["text"][:1200])
            with right:
                st.image(page_png(manual_id, page), caption=f"Page {page}", alt=f"Page {page} of {manual.short_title}", width="stretch")

# ----- Scorecard -----
with score_tab:
    if score_tab.open:
        ladder = builder.questions.for_manual(manual_id)
        tiers = st.pills("Tiers", list(Difficulty), selection_mode="multi", default=[Difficulty.EASY], key="score_tiers")
        picked = [q for q in ladder if q.tier in (tiers or [])]
        st.caption(f"{len(picked)} questions × 2 systems ≈ {len(picked) * 2} graph runs (LLM calls and Pinecone rerank quota).")
        if st.button("Run scorecard", key="score_run", icon=":material/play_arrow:", disabled=not picked):
            evaluator = Evaluator(graph, naive_graph)
            bar = st.progress(0.0, text="Running…")
            jobs = [(q, kind) for q in picked for kind in ("naive", "advanced")]
            with ThreadPoolExecutor(4) as pool:
                futures = {pool.submit(evaluator.run_naive if kind == "naive" else evaluator.run_advanced, q): (q, kind) for q, kind in jobs}
                for done, fut in enumerate(futures, 1):
                    q, kind = futures[fut]
                    try:
                        state.scores[(q.id, kind)] = fut.result()
                    except Exception:
                        log.exception("Scorecard run failed for Q%d %s", q.id, kind)
                    bar.progress(done / len(jobs), text=f"{done}/{len(jobs)} runs")
            bar.empty()
        rows = []
        for q in ladder:
            n, a = state.scores.get((q.id, "naive")), state.scores.get((q.id, "advanced"))
            if n or a:
                rows.append({
                    "Q": q.id, "tier": q.tier, "question": q.question,
                    "naive": None if n is None else n.passed, "advanced": None if a is None else a.passed,
                    "naive facts": None if n is None else n.fact_score, "advanced facts": None if a is None else a.fact_score,
                    "advanced hit": None if a is None else a.hit, "grounded": None if a is None else a.grounded,
                    "naive s": None if n is None else n.latency_s, "advanced s": None if a is None else a.latency_s,
                })
        if rows:
            with st.container(horizontal=True):
                for system in ("naive", "advanced"):
                    done = [r[system] for r in rows if r[system] is not None]
                    st.metric(f"{system.title()} passed", f"{sum(done)}/{len(done)}", border=True)
            st.dataframe(rows, hide_index=True, alt="Per-question pass/fail, fact match and latency for naive and advanced RAG",
                         column_config={
                             "naive facts": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                             "advanced facts": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                         })

# ----- Cost analysis -----
def tier_chart(title: str, y_name: str, series: dict, log: bool, dark: bool) -> dict:
    """Line chart over the difficulty tiers, one line per approach (validated palette slots 1-3)."""
    colors = ["#338ced", "#e76624", "#00a888"] if dark else ["#257de0", "#f47230", "#00b894"]
    return {
        "title": {"text": title, "left": 0, "textStyle": {"fontSize": 14}},
        "legend": {"top": 28},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
        "grid": {"left": 56, "right": 120, "top": 72, "bottom": 36},
        "xAxis": {"type": "category", "data": [t.value for t in Difficulty], "name": "question difficulty →",
                  "nameLocation": "middle", "nameGap": 26},
        "yAxis": {"type": "log" if log else "value", "name": y_name, **({} if log else {"min": 0, "max": 100}),
                  "splitLine": {"lineStyle": {"opacity": 0.3}}},
        "series": [
            {"name": name, "type": "line", "data": values, "color": colors[i], "lineStyle": {"width": 2},
             "symbolSize": 9, "connectNulls": True, "endLabel": {"show": True, "formatter": "{a}"}}
            for i, (name, values) in enumerate(series.items())
        ],
    }


@st.cache_data
def cost_results(mtime: float) -> dict:  # mtime in the key: a re-measure reloads it
    return json.loads((settings.data_dir / "cost_results.json").read_text())


with cost_tab:
    if cost_tab.open:
        results_file = settings.data_dir / "cost_results.json"
        if not results_file.exists():
            st.info("No measurements yet. Run `uv run python measure_costs.py` once (about $1.50 of LLM tokens).",
                    icon=":material/payments:")
        else:
            data = cost_results(results_file.stat().st_mtime)
            p_in, p_out = settings.price_llm_input_per_mtok, settings.price_llm_output_per_mtok
            rows = [r for r in data["rows"] if r["manual_id"] == manual_id]

            def cost(r: dict) -> float:
                return (r["input_tokens"] * p_in + r["output_tokens"] * p_out) / 1e6

            def group(approach: Approach, tier: Difficulty | None = None) -> list[dict]:
                return [r for r in rows if r["approach"] == approach.value and (tier is None or r["tier"] == tier.value)]

            st.markdown(
                "The ladder questions answered three ways, counting the **tokens each one sends to the LLM** (its context) "
                "over every LLM call. :blue-badge[naive RAG] one call on 4 chunks · :blue-badge[advanced RAG] planner, "
                "grader, writer and grounding check · :blue-badge[full PDF in prompt] the whole manual with every question."
            )
            st.caption(
                f"Measured {data['measured_at'][:10]} with `measure_costs.py` (not live). Prices ${p_in:g} in / ${p_out:g} out "
                f"per million tokens. Full PDF was run on {data['full_pdf_per_tier']} question per tier (its cost is almost all "
                "the document); RAG on every question. Pinecone costs not included."
            )

            columns = st.columns(len(Approach), border=True)
            for col, approach in zip(columns, Approach):
                rs = group(approach)
                with col:
                    st.markdown(f"**{approach}**")
                    if not rs:
                        st.caption("Not measured")
                        continue
                    n = len(rs)
                    st.metric("Context tokens per question", f"{sum(r['input_tokens'] for r in rs) / n:,.0f}")
                    st.metric("Cost per question", f"${sum(cost(r) for r in rs) / n:.4f}")
                    st.metric("Accuracy", f"{100 * sum(r['passed'] for r in rs) / n:.0f}% ({sum(r['passed'] for r in rs)}/{n})")

            dark = st.context.theme.type == "dark"
            cost_series, acc_series = {}, {}
            for approach in Approach:
                per_tier = [group(approach, t) for t in Difficulty]
                cost_series[str(approach)] = [round(sum(cost(r) for r in g) / len(g), 5) if g else None for g in per_tier]
                acc_series[str(approach)] = [round(100 * sum(r["passed"] for r in g) / len(g)) if g else None for g in per_tier]
            left, right = st.columns(2)
            with left:
                st.echarts_chart(tier_chart("Cost per question as questions get harder", "USD (log)", cost_series, True, dark),
                                 height=360, alt="LLM cost per question by difficulty tier for each approach")
            with right:
                st.echarts_chart(tier_chart("Accuracy as questions get harder", "% passed", acc_series, False, dark),
                                 height=360, alt="Share of questions answered correctly by difficulty tier for each approach")

            table = []
            for tier in Difficulty:
                for approach in Approach:
                    g = group(approach, tier)
                    if not g:
                        continue
                    passed = sum(r["passed"] for r in g)
                    total = sum(cost(r) for r in g)
                    table.append({
                        "tier": tier.value, "approach": str(approach), "questions": len(g),
                        "accuracy": passed / len(g), "LLM calls": round(sum(r["llm_calls"] for r in g) / len(g), 1),
                        "tokens in": round(sum(r["input_tokens"] for r in g) / len(g)),
                        "cost per question": round(total / len(g), 4),
                        "cost per correct answer": round(total / passed, 4) if passed else None,
                    })
            st.dataframe(table, hide_index=True, alt="Per tier and approach: questions, accuracy, LLM calls, tokens and cost",
                         column_config={
                             "accuracy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                             "cost per question": st.column_config.NumberColumn(format="$%.4f"),
                             "cost per correct answer": st.column_config.NumberColumn(format="$%.4f"),
                         })

            per_day = st.number_input("Questions per day", 1, 1_000_000, 500, step=100, key="cost_per_day")
            with st.container(horizontal=True):
                for approach in Approach:
                    rs = group(approach)
                    if rs:
                        st.metric(f"{approach} · 30 days", f"${sum(cost(r) for r in rs) / len(rs) * per_day * 30:,.0f}", border=True)

# ----- Agent graph -----
with graph_tab:
    if graph_tab.open:
        st.subheader("How a question flows", anchor=False)
        st.markdown(
            ":blue-badge[analyze_query] splits the question and sends each part to a route with `Send`; parts run **in parallel**. "
            "Lookup and procedure run the retrieval subgraph; calculate runs a tool agent. "
            ":blue-badge[verify_grounding] can send the draft back once. Dashed arrows are conditional edges."
        )
        diagrams = {"Main graph": graph, **builder.subgraphs, "Naive baseline": naive_graph}
        for title, g in diagrams.items():
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.mermaid_chart(mermaid(g), alt=f"{title} of the ManualMind agent")
        st.download_button("Download Mermaid (main graph)", mermaid(graph), "manualmind_graph.mmd", "text/plain", icon=":material/code:")

# ----- Chat -----
question = st.chat_input(f"Ask about the {manual.short_title}…", key="chat", submit_mode="disable")
question = question or state.pop("pending", None)

with chat_tab:
    if not state.turns and not question:
        st.space("medium")
        with st.container(horizontal_alignment="center", gap="small"):
            st.title("Which machine are we fixing today?", anchor=False, text_alignment="center")
            st.markdown(
                f":gray[Answers come only from **{manual.title}**, with page citations, safety warnings and checked numbers.]",
                text_alignment="center",
            )
            starters = {f"{q.tier} · {q.question[:60]}": q for q in (qs[0] for qs in builder.questions.by_tier(manual_id).values() if qs)}
            picked = st.pills("Try asking", list(starters), label_visibility="collapsed", key="starter")
            if picked:
                question = starters[picked].question

    for i, turn in enumerate(state.turns):
        st.chat_message("user").markdown(turn["question"])
        with st.chat_message("assistant"):
            with st.status(f"Ran {len(turn['steps'])} steps in {turn['secs']:.1f}s", type="compact", state="complete"):
                for s in turn["steps"]:
                    with st.status(step_label(s), type="step", state="complete"):
                        render_details(st, s["details"])
            st.markdown(turn["answer"])
            if turn["chunks"]:
                with st.expander(f"Sources ({len(turn['chunks'])})", icon=":material/menu_book:"):
                    source_cards(turn["chunks"], key=f"turn{i}")

    if question:
        st.chat_message("user").markdown(question)
        with st.chat_message("assistant"):
            thinking = st.status(":shimmer[Thinking]", type="compact", expanded=True)
            start = time.perf_counter()
            log.info("Question on %s (unit %s): %r", manual_id, unit_id, question)
            try:
                inputs = initial_state([*state.history, HumanMessage(question)], manual_id, unit_id, RetrievalConfig())
                steps, final = stream_steps(graph, inputs, thinking)
            except Exception as e:  # keep the demo alive and show what went wrong
                log.exception("Graph run failed for %r", question)
                thinking.update(label="Something went wrong", state="error")
                st.error(f"{type(e).__name__}: {e}", icon=":material/error:")
                st.stop()
            secs = time.perf_counter() - start
            thinking.update(label=f"Ran {len(steps)} steps in {secs:.1f}s", state="complete", expanded=False)
            answer = final["messages"][-1].text  # .text drops thinking blocks
            st.markdown(answer)
        chunks = [c for r in sorted(final["results"], key=lambda r: r.index) for c in r.chunks]
        state.history = final["messages"]
        state.turns.append({"question": question, "answer": answer, "steps": steps, "secs": secs, "chunks": chunks})
        check_toasts(final["results"])
        state.pop("starter", None)
        st.rerun()
