"""Ingestion pipeline: PDF → chunks (both strategies) → local snapshot + manifest → Pinecone.

Pipeline pattern: each stage is one small method, run in order by `IngestionPipeline.run`.
The local snapshot (`data/chunks/*.jsonl`) feeds the Knowledge-base tab, and the manifest
(`data/manifest.json`) records every metadata value that exists, so the planner's filters
can be validated before they reach Pinecone (problem P8: a filter on a value that
doesn't exist silently returns nothing).
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from assistant.chunking import NaiveChunker, SemanticChunker
from assistant.config import Settings
from assistant.enums import ChunkStrategy
from assistant.models import Chunk, ManualInfo
from assistant.profiles import PROFILES
from assistant.repositories import ManualRepository, PineconeChunkStore

log = logging.getLogger(__name__)

FILTER_FIELDS = ("section", "chunk_type", "tonnage", "asset_ids", "frequency")  # what the planner may filter on


class IngestionPipeline:
    def __init__(self, settings: Settings, manuals: ManualRepository, store: PineconeChunkStore) -> None:
        self.s = settings
        self.manuals = manuals
        self.store = store
        self.parse_stats: dict[str, dict] = {}

    def run(self, manual_ids: list[str], upload: bool = True) -> dict:
        manifest = self._load_manifest()
        if upload:
            self.store.ensure_index()
        for manual_id in manual_ids:
            manual = self.manuals.get(manual_id)
            chunks = self.chunk(manual)
            self.snapshot(manual, chunks)
            manifest[manual.id] = self.describe(manual, chunks)
            if upload:
                manifest[manual.id]["uploaded"] = self.upload(manual, chunks)
        self.s.data_dir.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest

    # ------------------------------------------------------------ stages

    def chunk(self, manual: ManualInfo) -> dict[ChunkStrategy, list[Chunk]]:
        path = self.manuals.pdf_path(manual)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; put the PDF in data/manuals/")
        semantic = SemanticChunker(
            PROFILES[manual.profile](),
            embedder=self.store.embed_passages,  # same hosted model that later embeds the chunks
            breakpoint_percentile=self.s.semantic_breakpoint_percentile,
            min_tokens=self.s.chunk_min_tokens,
            max_tokens=self.s.chunk_max_tokens,
        )
        chunks = {
            ChunkStrategy.NAIVE: NaiveChunker(self.s.naive_chunk_chars).chunk(manual, path),
            ChunkStrategy.SEMANTIC: semantic.chunk(manual, path),
        }
        self.parse_stats[manual.id] = dict(semantic.parser.stats)  # shown in the Knowledge-base tab
        return chunks

    def snapshot(self, manual: ManualInfo, chunks: dict[ChunkStrategy, list[Chunk]]) -> None:
        self.s.chunks_dir.mkdir(parents=True, exist_ok=True)
        for strategy, items in chunks.items():
            out = self.s.chunks_dir / f"{manual.id}.{strategy.value}.jsonl"
            out.write_text("".join(c.model_dump_json() + "\n" for c in items))

    def describe(self, manual: ManualInfo, chunks: dict[ChunkStrategy, list[Chunk]]) -> dict:
        """The metadata value registry: every distinct value per filterable field."""
        values: dict[str, set[str]] = {f: set() for f in (*FILTER_FIELDS, "codes")}
        for c in chunks[ChunkStrategy.SEMANTIC]:
            meta = c.to_metadata(manual.doc_no)
            for field in values:
                v = meta.get(field)
                values[field].update(x for x in (v if isinstance(v, list) else [v]) if x not in (None, ""))
        return {
            "doc_no": manual.doc_no,
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "counts": {s.value: len(items) for s, items in chunks.items()},
            "parse_stats": self.parse_stats.get(manual.id, {}),
            "values": {f: sorted(v) for f, v in values.items()},
        }

    def upload(self, manual: ManualInfo, chunks: dict[ChunkStrategy, list[Chunk]]) -> dict[str, int]:
        result = {}
        for strategy, items in chunks.items():
            upserted = self.store.upsert(items, manual.doc_no)
            stale = self.store.delete_stale(manual.id, strategy, {c.id for c in items})
            log.info("%s/%s: upserted %d, deleted %d stale", manual.id, strategy.value, upserted, stale)
            result[strategy.value] = upserted
        return result

    def _load_manifest(self) -> dict:
        path = self.s.data_dir / "manifest.json"
        return json.loads(path.read_text()) if path.exists() else {}


def load_chunks(chunks_dir: Path, manual_id: str, strategy: ChunkStrategy) -> list[Chunk]:
    """Read the local snapshot written by `snapshot` (used by the Knowledge-base tab)."""
    path = chunks_dir / f"{manual_id}.{strategy.value}.jsonl"
    return [Chunk.model_validate_json(line) for line in path.read_text().splitlines()] if path.exists() else []
