"""Repositories: the only code that touches JSON files or Pinecone.

- `ManualRepository` and `EvalRepository` load the manual registry and the question ladder.
- `PineconeChunkStore` owns the index: hosted embeddings (dense + sparse), upserts,
  hybrid search, reranking and neighbour fetches. Nodes and tools call it; they never
  see the Pinecone SDK.

The scope rule (problem P13) is enforced here, at the lowest level: every search must
name one manual, unless the caller passes `allow_unscoped=True` (only the RAG Lab does,
to show what goes wrong).
"""

import json
import logging
from pathlib import Path

from pinecone import Pinecone, ServerlessSpec

from assistant.config import Settings
from assistant.enums import ChunkStrategy, ChunkType, Difficulty
from assistant.models import Chunk, EvalQuestion, ManualInfo, RetrievedChunk

log = logging.getLogger(__name__)

_EMBED_BATCH = 90  # Pinecone's hosted models accept up to 96 inputs per call


class ManualRepository:
    """Repository: the manual registry (data/manuals.json)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        raw = json.loads((data_dir / "manuals.json").read_text())
        self._manuals = {m["id"]: ManualInfo(**m) for m in raw}

    def all(self) -> list[ManualInfo]:
        return list(self._manuals.values())

    def get(self, manual_id: str) -> ManualInfo:
        if manual_id not in self._manuals:
            raise KeyError(f"Unknown manual '{manual_id}'. Known: {', '.join(self._manuals)}")
        return self._manuals[manual_id]

    def pdf_path(self, manual: ManualInfo) -> Path:
        return self.data_dir / "manuals" / manual.file


class EvalRepository:
    """Repository: the question ladder (data/eval_questions.json)."""

    def __init__(self, data_dir: Path) -> None:
        self._questions = [EvalQuestion(**q) for q in json.loads((data_dir / "eval_questions.json").read_text())]

    def all(self) -> list[EvalQuestion]:
        return list(self._questions)

    def for_manual(self, manual_id: str) -> list[EvalQuestion]:
        return [q for q in self._questions if q.manual_id == manual_id]

    def by_tier(self, manual_id: str) -> dict[Difficulty, list[EvalQuestion]]:
        return {t: [q for q in self.for_manual(manual_id) if q.tier == t] for t in Difficulty}


def hybrid_scale(dense: list[float], sparse: dict, alpha: float) -> tuple[list[float], dict]:
    """Weight the two halves of a hybrid query: dense × α, sparse × (1 − α).

    With the dotproduct metric the final score is α·semantic + (1 − α)·keyword, so one
    slider moves between "understands meaning" (α = 1) and "matches exact codes" (α = 0).
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    return [v * alpha for v in dense], {"indices": sparse["indices"], "values": [v * (1 - alpha) for v in sparse["values"]]}


class PineconeChunkStore:
    """Repository over one Pinecone hybrid index; one namespace per chunking strategy."""

    def __init__(self, pc: Pinecone, settings: Settings) -> None:
        self.pc = pc
        self.s = settings
        self._index = None

    # ------------------------------------------------------------ index

    @property
    def index(self):
        if self._index is None:
            self._index = self.pc.Index(self.s.pinecone_index)
        return self._index

    def ensure_index(self) -> None:
        """Create the hybrid index if missing. Hybrid (dense + sparse) needs the dotproduct metric."""
        if self.pc.has_index(self.s.pinecone_index):
            return
        log.info("Creating index %s", self.s.pinecone_index)
        self.pc.create_index(
            name=self.s.pinecone_index,
            dimension=self.s.embed_dimension,
            metric="dotproduct",
            spec=ServerlessSpec(cloud=self.s.pinecone_cloud, region=self.s.pinecone_region),
        )

    def namespace_counts(self) -> dict[str, int]:
        stats = self.index.describe_index_stats()
        return {name: ns.vector_count for name, ns in (stats.namespaces or {}).items()}

    # ------------------------------------------------------------ hosted embeddings

    def _embed(self, model: str, texts: list[str], input_type: str) -> list:
        out = []
        for i in range(0, len(texts), _EMBED_BATCH):
            res = self.pc.inference.embed(
                model=model, inputs=texts[i : i + _EMBED_BATCH], parameters={"input_type": input_type, "truncate": "END"}
            )
            out.extend(res.data)
        return out

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [e.values for e in self._embed(self.s.embed_model, texts, "passage")]

    def sparse_passages(self, texts: list[str]) -> list[dict]:
        return [{"indices": e.sparse_indices, "values": e.sparse_values} for e in self._embed(self.s.sparse_model, texts, "passage")]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(self.s.embed_model, [text], "query")[0].values

    def sparse_query(self, text: str) -> dict:
        e = self._embed(self.s.sparse_model, [text], "query")[0]
        return {"indices": e.sparse_indices, "values": e.sparse_values}

    # ------------------------------------------------------------ writes

    def upsert(self, chunks: list[Chunk], doc_no: str) -> int:
        """Embed (dense + sparse) and upsert chunks into the namespace of their strategy."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        dense, sparse = self.embed_passages(texts), self.sparse_passages(texts)
        vectors = [
            {"id": c.id, "values": d, "sparse_values": sp, "metadata": c.to_metadata(doc_no)}
            for c, d, sp in zip(chunks, dense, sparse)
            if sp["indices"]  # an all-stopword chunk has no sparse terms; Pinecone rejects empty sparse vectors
        ]
        self.index.upsert(vectors=vectors, namespace=chunks[0].strategy.value, batch_size=50)
        return len(vectors)

    def delete_stale(self, manual_id: str, strategy: ChunkStrategy, keep_ids: set[str]) -> int:
        """Delete ids from a previous ingestion that the new one didn't produce (fewer chunks this time)."""
        existing = [i for page in self.index.list(prefix=f"{manual_id}:{strategy.value}:", namespace=strategy.value) for i in _ids(page)]
        stale = [i for i in existing if i not in keep_ids]
        if stale:
            self.index.delete(ids=stale, namespace=strategy.value)
        return len(stale)

    # ------------------------------------------------------------ reads

    def search(
        self,
        query: str,
        *,
        manual_id: str | None,
        strategy: ChunkStrategy = ChunkStrategy.SEMANTIC,
        alpha: float = 1.0,
        top_k: int = 20,
        filters: dict | None = None,
        allow_unscoped: bool = False,
    ) -> list[RetrievedChunk]:
        """Dense (alpha = 1) or hybrid search, always scoped to one manual unless explicitly allowed."""
        if manual_id is None and not allow_unscoped:
            raise ValueError("Every search must be scoped to one manual (manual_id is required).")
        pc_filter = dict(filters or {})
        if manual_id is not None:
            pc_filter["manual_id"] = {"$eq": manual_id}
        dense = self.embed_query(query)
        kwargs = {"vector": dense}
        if alpha < 1:
            dense, sparse = hybrid_scale(dense, self.sparse_query(query), alpha)
            kwargs = {"vector": dense, "sparse_vector": sparse}
        res = self.index.query(
            **kwargs, top_k=top_k, namespace=strategy.value, filter=pc_filter or None, include_metadata=True
        )
        return [_to_retrieved(m.id, m.metadata, m.score) for m in res.matches]

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        """Cross-encoder rerank: reads query and chunk together, so it judges relevance, not similarity."""
        if not chunks:
            return []
        res = self.pc.inference.rerank(
            model=self.s.rerank_model,
            query=query,
            documents=[{"id": c.id, "text": c.text} for c in chunks],
            rank_fields=["text"],
            top_n=min(top_n, len(chunks)),
            return_documents=False,
            parameters={"truncate": "END"},
        )
        ranked = []
        for r in res.data:
            c = chunks[r.index].model_copy()
            c.rerank_score = float(r.score)
            ranked.append(c)
        return ranked

    def fetch(self, ids: list[str], strategy: ChunkStrategy) -> list[RetrievedChunk]:
        if not ids:
            return []
        res = self.index.fetch(ids=ids, namespace=strategy.value)
        return [_to_retrieved(i, v.metadata, 0.0) for i, v in res.vectors.items()]

    def neighbour_ids(self, chunk: RetrievedChunk, strategy: ChunkStrategy) -> list[str]:
        """Ids of the chunks just before and after (deterministic ids make this a string operation)."""
        idx = int(chunk.metadata.get("chunk_index", chunk.id.rsplit(":", 1)[-1]))
        return [f"{chunk.manual_id}:{strategy.value}:{i:04d}" for i in (idx - 1, idx + 1) if i >= 0]

    def section_warnings(self, query: str, manual_id: str, sections: list[str], top_k: int = 2) -> list[RetrievedChunk]:
        """The warning chunks of the given sections that best match the question (safety expansion)."""
        if not sections:
            return []
        filters = {"chunk_type": {"$eq": ChunkType.WARNING.value}, "section": {"$in": sections}}
        return self.search(query, manual_id=manual_id, top_k=top_k, filters=filters)


def _ids(page) -> list[str]:
    """`Index.list` yields one ListResponse per page of up to 100 ids."""
    return [item.id for item in page.vectors]


def _to_retrieved(id_: str, meta: dict | None, score: float) -> RetrievedChunk:
    meta = dict(meta or {})
    return RetrievedChunk(
        id=id_,
        text=meta.get("text", ""),
        page_start=int(meta.get("page_start", 0)),
        page_end=int(meta.get("page_end", 0)),
        section_path=meta.get("section_path", ""),
        chunk_type=meta.get("chunk_type", ChunkType.TEXT.value),
        manual_id=meta.get("manual_id", ""),
        score=float(score or 0.0),
        metadata={k: v for k, v in meta.items() if k != "text"},
    )
