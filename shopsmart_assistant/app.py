"""Streamlit chat UI: the answer, plus every node and tool call it took to get there.

Run with: uv run streamlit run app.py

Three tabs:
- Chat:        conversation; each reply has a collapsible "Ran N steps" timeline of agent steps.
- Agent graph: the full LangGraph diagram (main graph + each route subgraph) as an image.
- Store data:  the fake database: products, the customer's orders, and tickets.

How the live trace works: `graph.stream(..., stream_mode=["updates", "values"], subgraphs=True)`
yields (namespace, mode, chunk):
- namespace () is the main graph; ("support:<id>",) is a step INSIDE the support subgraph.
- mode "updates": {node_name: partial_state} each time a node finishes, which we render as a step.
- mode "values": the full state, from which we keep the main graph's final state as chat history.
No custom event system is needed; LangGraph already emits these events.

Look and feel come from .streamlit/config.toml (theme), not CSS.
"""

import json
import re
import logging
import time

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.graph import NodeStyles
from pydantic import ValidationError

from assistant.config import get_settings
from assistant.enums import Difficulty, NodeName, TicketStatus
from assistant.graph import ROUTE_NODES, ShoppingGraphBuilder

SAMPLE_QUESTIONS: dict[Difficulty, list[str]] = {
    Difficulty.EASY: [
        "Show me wireless headphones under $150",
        "What's the status of my order ORD-1001?",
        "Do you sell tents?",
        "Tell me about the Barista Pro Espresso",
        "Which TVs do you have?",
        "Show me my support tickets",
    ],
    Difficulty.MEDIUM: [
        "Compare the SoundWave Pro and the BassBoost X headphones",
        "Is the Trail Runner, Aurora Smartwatch and Zen Yoga Mat in stock?",
        "Recommend something for me based on what I've bought",
        "Is my order ORD-1002 still eligible for a return?",
        "Compare the PulseBuds Pro, SportFit Buds and PulseBuds for running",
        "I need a winter jacket for -20°C under $260. What do you suggest?",
    ],
    Difficulty.HARD: [
        "My blender from ORD-1003 arrived broken. Refund it and suggest a better blender under $160",
        "Exchange the headphones from ORD-1002 for the best-rated noise-cancelling pair you have in stock",
        "I want to return the jacket from ORD-1005",
        "I'm a CS student with $1200. Compare CodeBook 14, AirNote 13 and StudentBook and tell me which to buy",
        "Refund only the headlamps from ORD-1009, they're too dim. Keep the tent.",
        "My espresso machine from ORD-1011 leaks. Can I still exchange it for the EspressoGo, and what's the price difference?",
    ],
    Difficulty.EXPERT: [
        "Refund the blender from ORD-1003 (it's broken), compare the Orion S2 and Vega Pro for photography, and tell me where ORD-1010 is",
        "Where is my laptop order? Also, I'm going camping for 3 nights in the mountains: what tent, sleeping bag and light should I buy under $400 total?",
        "Compare the VisionMax 55 OLED and CineView 65 QLED for a bright living room, and compare the Barista Pro Espresso vs EspressoGo for a beginner",
        "Exchange the BassBoost X from ORD-1002 for the SoundWave Pro, refund the headlamps from ORD-1009, and open a complaint that ORD-1001 is late",
        "List all my orders with their return eligibility, and recommend 3 gifts under $100 for a fitness fan",
        "I want to return my jacket from ORD-1005 and my blender from ORD-1003, and compare the PowerBlend Pro and NutriMax Blender to pick a replacement",
    ],
}

# Start-screen suggestions: short label -> full prompt (one per difficulty tier).
STARTERS = {
    ":green[:material/headphones:] Headphones under $150": SAMPLE_QUESTIONS[Difficulty.EASY][0],
    ":blue[:material/compare_arrows:] Compare two headphones": SAMPLE_QUESTIONS[Difficulty.MEDIUM][0],
    ":orange[:material/assignment_return:] Refund a broken blender": SAMPLE_QUESTIONS[Difficulty.HARD][0],
    ":violet[:material/call_split:] Three requests at once": SAMPLE_QUESTIONS[Difficulty.EXPERT][0],
}

DIFFICULTY_HINTS = {
    Difficulty.EASY: "One route, one or two tool calls.",
    Difficulty.MEDIUM: "Parallel tool calls, parallel product fetches, business rules.",
    Difficulty.HARD: "Multi-step reasoning across several tools.",
    Difficulty.EXPERT: "The planner splits the message; routes run in parallel.",
}

NODE_ICONS = {
    NodeName.PLANNER: ":material/route:",
    NodeName.SHOPPING: ":material/shopping_bag:",
    NodeName.COMPARE: ":material/compare_arrows:",
    NodeName.SUPPORT: ":material/support_agent:",
    NodeName.SYNTHESIZER: ":material/merge:",
    NodeName.AGENT: ":material/smart_toy:",
    NodeName.TOOLS: ":material/build:",
    NodeName.FETCH_PRODUCT: ":material/inventory_2:",
    NodeName.WRITE_COMPARISON: ":material/edit_note:",
}
ROUTE_COLORS = {NodeName.SHOPPING: "green", NodeName.COMPARE: "blue", NodeName.SUPPORT: "orange"}
MAX_TOOL_RESULT_CHARS = 1500
log = logging.getLogger("app")


# ---------- one-time setup ----------
@st.cache_resource
def get_builder() -> ShoppingGraphBuilder:
    """Created once per server process, so tickets persist across reruns.
    (Builder pattern: one call wires up the whole app.)"""
    return ShoppingGraphBuilder(get_settings())


@st.cache_resource
def get_graph():
    return get_builder().build()


@st.cache_resource
def graph_mermaid() -> str:
    """Mermaid source of the FULL graph; xray=True expands every route subgraph inline.

    This is LangGraph's own diagram export, so it always matches the real wiring, with
    two clean-ups so it reads well in BOTH light and dark mode:
    - Explicit colours: dark text on light boxes, and a light fill for the route
      subgraph boxes. The defaults left light text on light boxes in dark mode.
    - Plain-text labels: Streamlit renders Mermaid without HTML labels, so LangGraph's
      `<p>__start__</p>` and the `<hr/><small>` tool list would show as raw tags.
    """
    node = "fill:#E0E1FB,stroke:#5B5BD6,stroke-width:1.5px,color:#14151C"
    edge = "fill:#C9F2E9,stroke:#0F9D8A,color:#14151C"  # start/end markers
    mermaid = get_graph().get_graph(xray=True).draw_mermaid(
        node_colors=NodeStyles(default=node, first=edge, last=edge)
    )
    mermaid = mermaid.replace("<p>__start__</p>", "start").replace("<p>__end__</p>", "end")
    mermaid = re.sub(r"<hr/><small><em>__tools = ([^<]*)</em></small>", r": \1", mermaid)  # "tools: a, b, c"
    # Route subgraph boxes (shopping / compare / support): transparent with an indigo border, so the
    # arrows and titles inside keep the theme's own colours and stay visible in light AND dark mode.
    routes = "\n".join(f"\tstyle {name} fill:transparent,stroke:#5B5BD6,stroke-width:1.5px" for name in ROUTE_NODES.values())
    return f"{mermaid}\n{routes}\n"


@st.cache_resource
def graph_png() -> bytes | None:
    """The same diagram as a PNG, for download.

    ponytail: rendered by the mermaid.ink web service, so it needs internet; the tab
    still shows the diagram (rendered in the browser) when this returns None.
    """
    try:
        return get_graph().get_graph(xray=True).draw_mermaid_png()
    except Exception:
        log.warning("PNG export of the graph failed (offline?); download disabled", exc_info=True)
        return None


# ---------- step trace ----------
def describe(node: str, update: dict) -> tuple[str, list]:
    """Turn one LangGraph update into (one-line summary, details) for the step timeline."""
    if node == NodeName.PLANNER:
        plan = update["plan"]
        routes = " ".join(f":{ROUTE_COLORS[t.intent]}-badge[{t.intent}]" for t in plan.tasks)
        parallel = f" :violet-badge[:material/bolt: {len(plan.tasks)} in parallel]" if len(plan.tasks) > 1 else ""
        details = [f"_{plan.reasoning}_"] + [
            f"**{i + 1}.** :{ROUTE_COLORS[t.intent]}-badge[{t.intent}] {t.request}" for i, t in enumerate(plan.tasks)
        ]
        return f"Planned {routes}{parallel}", details

    if node in ROUTE_NODES.values():
        result = update["results"][0]
        return f"Sub-task {result.index + 1} finished", []

    if node == NodeName.SYNTHESIZER:
        return "Merged the answers into one reply", []

    if node == NodeName.FETCH_PRODUCT:
        names = [p.name for p in update.get("compared_products", [])]
        return f"Fetched {', '.join(names) or 'nothing'}", []

    msgs = update.get("messages", [])
    if node == NodeName.TOOLS:
        results = [m for m in msgs if isinstance(m, ToolMessage)]
        badge = " :violet-badge[:material/bolt: parallel]" if len(results) > 1 else ""
        return f"Ran {len(results)} tool{'s' if len(results) != 1 else ''}{badge}", [
            {"tool": m.name, "result": str(m.content)[:MAX_TOOL_RESULT_CHARS]} for m in results
        ]

    ai = msgs[-1] if msgs else None
    if isinstance(ai, AIMessage) and ai.tool_calls:
        names = ", ".join(f"`{c['name']}`" for c in ai.tool_calls)
        badge = " :violet-badge[:material/bolt: parallel]" if len(ai.tool_calls) > 1 else ""
        return f"Calls {names}{badge}", [{"tool": c["name"], "args": c["args"]} for c in ai.tool_calls]
    return "Wrote the answer", []


def add_step(steps: list[dict], route: str | None, branch: int | None, node: str, update: dict) -> dict:
    """Record a step and return it. Parallel fetch_product updates in a row merge into one step."""
    summary, details = describe(node, update)
    prev = steps[-1] if steps else None
    if prev and node == prev["node"] == NodeName.FETCH_PRODUCT:
        prev["count"] += 1
        prev["summary"] += f", {summary.removeprefix('Fetched ')}"
        return prev
    step = {"route": route, "branch": branch, "node": node, "summary": summary, "details": details, "count": 1}
    steps.append(step)
    return step


def step_label(s: dict) -> str:
    """Label for one step in the timeline, e.g. "[support #2] agent · Calls get_order"."""
    where = f":{ROUTE_COLORS[s['route']]}-badge[{s['route']} #{s['branch']}] " if s["route"] else ""
    fan_out = f" :violet-badge[:material/bolt: ×{s['count']} via Send]" if s["count"] > 1 else ""
    return f"{where}{NODE_ICONS.get(s['node'], '')} **{s['node']}** · {s['summary']}{fan_out}"


def render_step_details(target, details: list) -> None:
    """Write a step's details into a status container (tool args/results as JSON)."""
    for d in details:
        if isinstance(d, dict):
            target.markdown(f"`{d['tool']}`")
            body = d.get("args", d.get("result"))
            try:  # tool results are JSON strings; pretty-print them when possible
                body = json.dumps(json.loads(body) if isinstance(body, str) else body, indent=2)
            except (TypeError, ValueError):
                pass
            target.code(body, language="json", wrap_lines=True)
        else:
            target.markdown(d)


def ran_label(steps: list[dict], secs: float) -> str:
    return f"Ran {len(steps)} steps in {secs:.1f}s"


def render_turn(turn: dict) -> None:
    """Redraw a finished turn from history: a collapsed step timeline, then the answer."""
    st.chat_message("user").markdown(turn["question"])
    with st.chat_message("assistant"):
        with st.status(ran_label(turn["steps"], turn["secs"]), type="compact", state="complete"):
            for s in turn["steps"]:
                with st.status(step_label(s), type="step", state="complete"):
                    render_step_details(st, s["details"])
        st.markdown(turn["answer"])


# ---------- page ----------
try:
    settings = get_settings()
except ValidationError as e:
    st.error(str(e), title="Configuration error in .env", icon=":material/error:")
    st.stop()

st.set_page_config(page_title=settings.app_title, page_icon=":material/shopping_cart:", layout="wide")
builder, graph = get_builder(), get_graph()
state = st.session_state
state.setdefault("history", [])  # LangChain messages fed back into the graph
state.setdefault("turns", [])  # what the UI shows: question, answer, steps, seconds


def reset_chat() -> None:
    state.history, state.turns = [], []


def ask(question: str) -> None:
    """Sidebar/sample-question callback: queue the question and switch to the Chat tab."""
    state.pending = question
    state.main_tab = TAB_CHAT


TAB_CHAT, TAB_GRAPH, TAB_DATA = ":material/forum: Chat", ":material/account_tree: Agent graph", ":material/database: Store data"
customers = {c.id: c for c in builder.customers.all()}

# ----- sidebar: who is signed in, which model, and the sample questions -----
with st.sidebar:
    st.title(settings.app_title, icon=":material/storefront:", anchor=False)
    customer_id = st.selectbox(
        "Signed-in customer",
        customers,
        format_func=lambda cid: f"{customers[cid].name} · {customers[cid].tier}",
        key="customer",
        on_change=reset_chat,  # a different customer starts a fresh conversation
    )
    with st.container(horizontal=True, gap="small"):
        st.badge(settings.llm_provider, icon=":material/memory:", color="violet")
        st.badge(settings.model_name, color="gray")
        if settings.langsmith_tracing:
            st.badge("LangSmith", icon=":material/monitoring:", color="green", help=f"Project: {settings.langsmith_project}")

    st.subheader("Try a question", anchor=False)
    st.caption("Written for Alex Chen (C001).")
    for level, questions in SAMPLE_QUESTIONS.items():
        with st.expander(f"{level} · {len(questions)}", expanded=level is Difficulty.EASY):
            st.caption(DIFFICULTY_HINTS[level])
            with st.container(gap=None):
                for q in questions:
                    st.button(q, key=q, type="tertiary", on_click=ask, args=(q,), width="stretch")

    st.button("New chat", key="clear_chat", icon=":material/edit_square:", on_click=reset_chat, width="stretch")

# ----- main area: tabs -----
# on_change="rerun" + key lets the sample-question callback switch back to the Chat tab.
chat_tab, graph_tab, data_tab = st.tabs([TAB_CHAT, TAB_GRAPH, TAB_DATA], key="main_tab", on_change="rerun")

with graph_tab:
    if graph_tab.open:  # draw the diagram only when the tab is visible
        st.subheader("How a question flows through the agent", anchor=False)
        st.markdown(
            "The :blue-badge[planner] splits a message into sub-tasks and sends each to a route subgraph "
            "with `Send`. Routes run **in parallel**, then the :blue-badge[synthesizer] merges the answers. "
            "Dashed arrows are conditional edges."
        )
        st.mermaid_chart(
            graph_mermaid(),
            alt="Agent graph: planner fans out to shopping, compare and support subgraphs in parallel; "
            "each agent loops with its tools, compare fetches products in parallel; a synthesizer merges the answers.",
        )
        with st.container(horizontal=True, gap="small"):
            if png := graph_png():
                st.download_button("Download PNG", png, "agent_graph.png", "image/png", icon=":material/download:")
            st.download_button("Download Mermaid", graph_mermaid(), "agent_graph.mmd", "text/plain", icon=":material/code:")

with data_tab:
    if data_tab.open:
        customer = customers[customer_id]
        my_orders = builder.orders.for_customer(customer_id)
        my_tickets = builder.tickets.for_customer(customer_id)
        with st.container(horizontal=True):
            st.metric("Products", len(builder.products.all()), border=True, icon=":material/inventory_2:")
            st.metric(f"{customer.name.split()[0]}'s orders", len(my_orders), border=True, icon=":material/receipt_long:")
            st.metric(
                "Open tickets",
                sum(t.status is TicketStatus.OPEN for t in my_tickets),
                border=True,
                icon=":material/confirmation_number:",
            )

        st.subheader("Tickets", anchor=False)
        st.caption("Refunds, exchanges and complaints for all customers, newest first. New ones appear as the agent creates them.")
        st.dataframe(
            [
                {**t.model_dump(include={"id", "customer_id", "status", "order_id", "amount", "reason", "created_at"}),
                 "type": t.type}
                for t in reversed(builder.tickets.all())
            ],
            hide_index=True,
            column_order=["id", "type", "status", "customer_id", "order_id", "amount", "reason", "created_at"],
            column_config={"amount": st.column_config.NumberColumn(format="dollar")},
            alt="Support, refund and exchange tickets, newest first",
        )

        st.subheader(f"{customer.name}'s orders", anchor=False)
        st.dataframe(
            [
                {
                    "order": o.id,
                    "status": o.status,
                    "items": ", ".join(f"{i.quantity}× {builder.products.get(i.product_id).name}" for i in o.items),
                    "total": o.total,
                    "delivered_days_ago": o.delivered_days_ago,
                }
                for o in my_orders
            ],
            hide_index=True,
            column_config={"total": st.column_config.NumberColumn(format="dollar")},
            alt=f"Orders of {customer.name}, with status, items and total",
        )

        st.subheader("Product catalog", anchor=False)
        st.dataframe(
            [p.model_dump(include={"id", "name", "category", "price", "rating", "stock"}) for p in builder.products.all()],
            hide_index=True,
            column_config={
                "price": st.column_config.NumberColumn(format="dollar"),
                "rating": st.column_config.ProgressColumn(min_value=0, max_value=5, format="%.1f ★"),
            },
            alt="All 56 products with category, price, rating and stock",
        )

# st.chat_input is pinned to the bottom of the page, whichever tab is open.
question = st.chat_input("Ask about products, orders, refunds or exchanges…", key="chat", submit_mode="disable")
question = question or state.pop("pending", None)

with chat_tab:
    if not state.turns and not question:
        # Start screen: a short intro and one suggestion per difficulty tier.
        st.space("medium")
        with st.container(horizontal_alignment="center", gap="small"):
            st.title(f"Hi {customers[customer_id].name.split()[0]}, what are you shopping for?", anchor=False, text_alignment="center")
            st.markdown(
                ":gray[Search, compare, get recommendations, or sort out a refund or exchange. "
                "Every step the agent takes is shown with its answer.]",
                text_alignment="center",
            )
            st.space("small")
            picked = st.pills("Try asking", list(STARTERS), label_visibility="collapsed", key="starter")
            if picked:
                question = STARTERS[picked]

    for turn in state.turns:
        render_turn(turn)

    if question:
        st.chat_message("user").markdown(question)
        with st.chat_message("assistant"):
            steps: list[dict] = []
            branches: dict[str, int] = {}  # subgraph run id -> branch number, in start order
            final_state: dict = {}
            tickets_before = len(builder.tickets.all())
            start = time.perf_counter()
            log.info("Question from %s: %r", customer_id, question)
            # Compact "thinking" toggle with a live step timeline inside it.
            thinking = st.status(":shimmer[Thinking]", type="compact", expanded=True)
            try:
                stream = graph.stream(
                    {"messages": [*state.history, HumanMessage(question)], "customer_id": customer_id},
                    stream_mode=["updates", "values"],
                    subgraphs=True,  # also stream the steps inside each route subgraph
                )
                for namespace, mode, chunk in stream:
                    if mode == "values":
                        if not namespace:  # main graph only
                            final_state = chunk
                        continue
                    # ("support:<run id>",) -> route "support"; () -> main graph
                    route = namespace[0].split(":")[0] if namespace else None
                    branch = branches.setdefault(namespace[0], len(branches) + 1) if namespace else None
                    for node, update in chunk.items():
                        step = add_step(steps, route, branch, node, update or {})
                        if step["count"] == 1:  # merged parallel fetches don't get a second row
                            # Write into the status directly: leaving a `with` block would mark it complete.
                            row = thinking.status(step_label(step), type="step", state="complete")
                            render_step_details(row, step["details"])
                    thinking.update(label=f":shimmer[Thinking · {len(steps)} steps]")
            except Exception as e:  # keep the demo alive and show what went wrong
                log.exception("Graph run failed for question %r", question)
                thinking.update(label="Something went wrong", state="error")
                st.error(f"{type(e).__name__}: {e}", icon=":material/error:")
                st.stop()
            total = time.perf_counter() - start
            log.info("Answered in %.1fs with %d steps", total, len(steps))
            thinking.update(label=ran_label(steps, total), state="complete", expanded=False)
            answer = final_state["messages"][-1].text  # .text drops thinking blocks, keeps the reply
            st.markdown(answer)

        state.history = final_state["messages"]
        state.turns.append({"question": question, "answer": answer, "steps": steps, "secs": total})
        for t in builder.tickets.all()[tickets_before:]:  # tickets created by this answer
            st.toast(f"Ticket **{t.id}** created: {t.type}", icon=":material/confirmation_number:", duration="long")
        state.pop("starter", None)
        st.rerun()  # redraw from history so the step timeline collapses and the Store data tab is fresh
