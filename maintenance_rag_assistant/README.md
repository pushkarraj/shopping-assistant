# 🔧 ManualMind: maintenance RAG copilot

A chat assistant that answers a technician's questions **only from the selected equipment manual**, with page citations, safety warnings and checked numbers. It is built to show **what goes wrong in RAG and which technique fixes each problem**: the RAG Lab runs a naive pipeline and the advanced one side by side on the same question.

- **Real documents:** a 44-page, two-column Trane rooftop-unit IOM manual and a 7-page HVAC preventive-maintenance SOP.
- **Real ingestion into Pinecone:** layout-aware parsing, semantic chunking, rich metadata, dense and sparse vectors in one hybrid index.
- **LangGraph agent:** planner with parallel sub-questions, a corrective retrieval subgraph, deterministic check tools and a grounding check.

## Run

```bash
cd maintenance_rag_assistant
uv sync
# put the two PDFs in data/manuals/ (see "Documents" below), then:
uv run python ingest.py          # parse, chunk and upload to Pinecone (≈2 min)
uv run streamlit run app.py
uv run pytest -q                 # parsing, chunking, rules and check-tool tests (no LLM, no Pinecone)
uv run python measure_costs.py   # optional: re-measure the Cost tab's data (≈ $2.20 of LLM tokens)
```

`uv run python ingest.py --dry-run` chunks and writes `data/chunks/` and `data/manifest.json` without uploading.

### Settings

Keys come from the **shared `.env` in the repo's top folder**; an optional `.env` in this folder overrides it.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER`, `ANTHROPIC_*`, `GEMINI_*`, `LANGSMITH_*`, `LOG_LEVEL`, `MAX_CONVERSATION_HISTORY` | as in ShopSmart | LLM, tracing, logging |
| `PC_API_KEY` | (required) | Pinecone key (index, hosted embeddings, sparse vectors, rerank) |
| `PINECONE_INDEX`, `PINECONE_CLOUD`, `PINECONE_REGION` | `manualmind`, `aws`, `us-east-1` | Serverless hybrid index |
| `EMBED_MODEL`, `SPARSE_MODEL`, `RERANK_MODEL` | `llama-text-embed-v2`, `pinecone-sparse-english-v0`, `bge-reranker-v2-m3` | Pinecone hosted models |
| `LLM_TIMEOUT_S` | 90 | Per-call LLM timeout (2 retries) |
| `PRICE_LLM_INPUT_PER_MTOK`, `PRICE_LLM_OUTPUT_PER_MTOK` | 2.00, 10.00 | LLM list prices (USD per million tokens) for the Cost tab |
| `TOP_K`, `RERANK_TOP_N`, `NAIVE_TOP_K`, `HYBRID_ALPHA` | 20, 5, 4, 0.6 | Retrieval |
| `SEMANTIC_BREAKPOINT_PERCENTILE`, `CHUNK_MIN_TOKENS`, `CHUNK_MAX_TOKENS`, `NAIVE_CHUNK_CHARS` | 90, 60, 450, 800 | Chunking |

The app uses the operating system's certificate store (`truststore`), so it also works behind TLS-inspecting corporate proxies.

### Documents

The PDFs are not in the repo. `data/manuals.json` registers them:

| id | File in `data/manuals/` | Document |
|---|---|---|
| `trane_rtu` | `trane_user_manual.pdf` | Trane Precedent™ 5–10 ton packaged rooftop AC, IOM **RT-SVX37C-EN** (public on trane.com) |
| `sop_hvac_001` | `sop_hvac_001_chiller_ahu_pm.pdf` | SOP-HVAC-001 chiller plant and AHU preventive maintenance (sample SOP) |

## The RAG problems, and what fixes them

| # | Problem | Technique | Where |
|---|---|---|---|
| P1 | Two-column pages interleave | Layout-aware parsing (columns read separately) | `parsing.py` |
| P2 | Header/footer noise | Lines repeated on half the pages are removed | `parsing.py` |
| P3 | Flattened tables | Tables as markdown, atomic chunks; unruled columns and rule-only tables rebuilt | `parsing.py` |
| P4 | Procedures split across chunks | Semantic + structure-aware chunking; neighbour expansion | `chunking.py`, `nodes.py` |
| P5 | Steps without their WARNING | Code rule: procedure answers get their section's warnings | `nodes.py`, `tools.py` |
| P6 | Exact codes missed (`LPC1`, `J6-9`) | Hybrid dense + sparse search with an α slider | `repositories.py` |
| P7 | Right topic, wrong variant (5 vs 6–10 ton) | Metadata filters from the question and the selected unit, validated against the manifest | `tools.py` |
| P8 | Right chunk ranked too low | Cross-encoder rerank, 20 → 5 | `repositories.py` |
| P9 | Multi-part questions | Planner decomposition, sub-questions run in parallel via `Send` | `graph.py` |
| P10 | Answer not in the manual | Out-of-scope route, relevance grading, rewrite once, then refuse | `nodes.py` |
| P11 | Made-up numbers | Grounding check + citation check, regenerate once or flag | `nodes.py`, `tools.py` |
| P12 | LLM arithmetic | Deterministic check tools; limits from `manuals.json` with their page | `tools.py` |
| P13 | Stale document | Freshness warning when the review date has passed | `tools.py` |
| P14 | Cross-manual contamination | Every search is scoped to one manual; the LLM never sees `manual_id` | `repositories.py`, `tools.py` |

The 24-question ladder (`data/eval_questions.json`, Easy → Expert) names the problems each question exercises, its expected pages and the facts the answer must contain.

## The graphs

```
Advanced
START → analyze_query ──Send per sub-question──┬→ lookup       ─┐
                        (in parallel)          ├→ procedure    ─┤
                                               ├→ calculate    ─┼→ synthesize → verify_grounding → END
                                               └→ out_of_scope ─┘        ↑              │ unsupported (once)
                                                                         └──────────────┘
lookup / procedure: hybrid_search → rerank → expand_context → grade_chunks ─none (once)→ rewrite_query ─┐
                                                                          └→ write_answer               │
                    ↑───────────────────────────────────────────────────────────────────────────────────┘
calculate:          agent ⇄ tools (check tools)

Naive baseline
START → dense_search (fixed 800-char chunks, dense only, top 4) → naive_answer → END
```

Every technique is a switch in `RetrievalConfig`; a switched-off node still runs and logs "skipped (off)", so the timeline shows exactly what was missing.

## Pinecone records

One hybrid index (dotproduct, 1024 dims), one namespace per chunking strategy (`naive`, `semantic`), deterministic ids `<manual>:<strategy>:<index>`. Metadata on every semantic record:

`manual_id, doc_no, strategy, chunk_index, text, page_start, page_end, section, section_path, chunk_type (text|procedure|table|warning), token_count`, plus when present `safety_level, table_id, codes, tonnage` (Trane) or `pm_task, asset_ids, frequency, est_duration` (SOP).

## UI

| Tab | Shows |
|---|---|
| Chat | Answer with a live step timeline, source cards (page, type, scores, how each chunk was added) and page previews |
| RAG Lab | One ladder question through naive and advanced in parallel, every technique switchable, including a red "scope off" toggle; expected facts ✅/❌ |
| Knowledge base | Parse stats, metadata values, naive vs semantic chunks for any page beside the page image |
| Scorecard | Run tiers through both systems: pass/fail, fact match, retrieval hit, grounding, latency |
| Cost analysis | The same questions through naive RAG, advanced RAG and the **full PDF in the prompt**, from pre-measured data: context tokens, cost and accuracy **by question difficulty**, cost per correct answer and a 30-day projection |
| Agent graph | The graphs as Mermaid diagrams |

## Cost vs accuracy as questions get harder

Measured once with `uv run python measure_costs.py` (≈ $2.20) into `data/cost_results.json`, which the Cost analysis tab reads; nothing runs live. Trane manual, Claude Sonnet 5 list prices ($2 / $10 per million tokens), LLM tokens only (Pinecone not included):

| Tier | Naive RAG | Advanced RAG | Full PDF in prompt* |
|---|---|---|---|
| Easy | 4/4 · $0.004 | 4/4 · $0.018 | 1/1 · $0.23 |
| Medium | 4/4 · $0.005 | 4/4 · $0.023 | 1/1 · $0.23 |
| Hard | 1/5 · $0.009 | 5/5 · $0.033 | 1/1 · $0.24 |
| Expert | 2/4 · $0.012 | 3/4 · $0.077 | 1/1 · $0.24 |
| **Context tokens / question** | **~1.3k** | **~10.6k** | **~113k** |

\* One question per tier: its cost is almost all the 44-page document, so it barely varies; `--full-pdf-per-tier N` measures more.

Token counts come from each LLM call's `usage_metadata` (`assistant/costs.py`: a `ContextVar` meter fed by a LangChain callback on the chat model).

## Design patterns

| Pattern | Where | Job |
|---|---|---|
| Singleton | `config.get_settings()` | one parsed config |
| Factory | `build_llm()`, `build_pinecone()` | provider clients in one place |
| Repository | `ManualRepository`, `EvalRepository`, `PineconeChunkStore` | only code touching JSON or Pinecone |
| Strategy | `ManualProfile` (Trane / SOP parsing rules), `BaseChunker` (naive / semantic) | per-document and per-strategy behaviour |
| Template Method | `BaseChunker.chunk`, `BaseNode.__call__` | fixed skeleton, subclass fills the step |
| Pipeline | `IngestionPipeline` | chunk → snapshot → describe → upload |
| Builder | `ManualGraphBuilder` | composition root for the graphs |
| Dependency injection | nodes, tools | receive LLM, store and registries |
