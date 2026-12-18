# 🛒 ShopSmart Assistant: LangGraph shopping agent POC

A chat-based shopping assistant built with LangGraph and LangChain. It shows multiple nodes, tool calls, parallel execution and a live step trace in Streamlit.

## Run

```bash
cd shopsmart_assistant
uv sync                      # Python 3.11 + dependencies, in this folder's own .venv
uv run streamlit run app.py
uv run pytest -q             # business-rule tests (no LLM needed)
```

`.env` variables go in **one shared `.env` in the repo's top folder**, used by every demo project. An optional `.env` inside this folder overrides individual values.

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `claude` or `gemini` |
| `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_DEFAULT_SONNET_MODEL` | Claude, directly or through a LiteLLM / Anthropic-compatible gateway (leave `ANTHROPIC_BASE_URL` empty for api.anthropic.com) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini |
| `MAX_CONVERSATION_HISTORY` | Recent messages the LLM sees (default 10) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | LangSmith tracing |
| `LLM_TEMPERATURE`, `RETURN_WINDOW_DAYS`, `APP_TITLE` | Optional (defaults 0.0, 30, "ShopSmart Assistant") |

## The graph

```
Main graph (multi-intent planner, map-reduce)

START → planner ──Send per sub-task──┬→ shopping ─┐
                    (in parallel)    ├→ compare  ─┼→ synthesizer → END
                                     └→ support  ─┘

Route subgraphs
  shopping:  agent ⇄ tools                          (parallel tool calls)
  compare:   Send × N → fetch_product → write_comparison   (parallel fetches)
  support:   agent ⇄ tools                          (parallel tool calls)
```

One question can run parallel work at **three levels**: routes, products, and tools.
"Refund X, compare Y and Z, and where is order W?" becomes 3 sub-tasks that run at once, and the synthesizer merges the three answers.

| Concept | Where to look |
|---|---|
| Structured output (planner) | `nodes.py` → `PlannerNode`, `models.py` → `Plan` / `SubTask` |
| Parallel routes (map-reduce) | `graph.py` → `_dispatch` returns one `Send` per sub-task |
| Subgraphs | `graph.py` → `_agent_route`, `_compare_route`, `_as_route_node` |
| Tool calling and the agent loop | `nodes.py` → `AgentNode`, `graph.py` → `tools_condition` |
| Parallel tool calls | `ToolNode` runs every tool call in one AI message concurrently |
| Parallel nodes inside a route | `graph.py` → `_compare_route.fan_out` |
| State reducers | `graph.py` → `ShoppingState`, `RouteState` (`add_messages`, `operator.add`) |
| Hidden, trusted tool args | `tools.py` → `InjectedState("customer_id")` |
| Config from `.env` | `config.py` → `Settings` (pydantic-settings) |
| LangSmith tracing | `config.py` → `load_dotenv()`, which needs no other code |

## Design patterns

| Pattern | Where |
|---|---|
| Singleton | `config.get_settings()` (`lru_cache`) |
| Factory | `config.build_llm()` (Claude or Gemini) |
| Repository | `repositories.py` → `BaseRepository[T]` + subclasses |
| Template Method | `nodes.py` → `BaseNode.__call__` → `run()` |
| Strategy | `AgentNode`, the same class used for the shopping and support agents |
| Builder | `graph.py` → `ShoppingGraphBuilder` |
| Dependency Injection | Repositories and the LLM are passed into tools and nodes |

## Demo flow

Signed in as **Alex Chen (C001)**, click the 24 sample questions in the sidebar from Easy to Expert. Watch:

- **The step trace and the yellow graph highlight:** which nodes ran.
- **⚡ badges:** parallel routes (Expert questions), the parallel `Send` fan-out (comparisons) and parallel tool calls (the stock check).
- **Interleaved `support #2` / `support #3` lines:** separate sub-tasks progressing at the same time.
- **🎫 Tickets table:** refunds and exchanges written to the "database" live.
- **Edge cases:** the jacket from ORD-1005 is outside the 30-day return window, Nimbus ANC Max is out of stock, a second refund for the same item is refused, and asking for ORD-1004 (Priya's order) returns "not found".
- **Follow-ups:** "Compare it with the Summit Puffer Jacket" after a jacket recommendation; the planner works out what "it" refers to.
- **LangSmith:** the same run appears as a trace in your project.

Data lives in `data/*.json`: 56 products (with reviews), 6 customers, 25 orders and 3 existing tickets. New tickets are kept in memory, so restarting the app gives a clean demo.
