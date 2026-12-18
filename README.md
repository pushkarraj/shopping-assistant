# Agentic AI demo projects

Hands-on LangGraph + LangChain agent demos, each a complete Streamlit app with a live step-by-step view of what the agent does. Every project is self-contained in its own folder, with its own README, dependencies and tests.

| Project | What it shows |
|---|---|
| [ShopSmart Assistant](shopsmart_assistant/) | Shopping assistant: a multi-intent planner fans out to shopping, compare and support subgraphs **in parallel**, with tool calling, parallel tool calls, `Send` map-reduce, refunds, exchanges and tickets under business rules. |
| [ManualMind](maintenance_rag_assistant/) | Maintenance RAG copilot over real equipment manuals: layout-aware parsing, semantic chunking, Pinecone hybrid search with metadata filters, reranking, corrective retrieval, check tools and grounding, with a RAG Lab that runs naive vs advanced RAG side by side. |

## Running a project

```bash
cd <project_folder>
uv sync
uv run streamlit run app.py
```

## Shared configuration

API keys and model settings live in **one `.env` in this top folder**, shared by all projects; each project's README lists the variables it reads. A `.env` inside a project folder overrides individual values for that project only. `.env` files are never committed.
