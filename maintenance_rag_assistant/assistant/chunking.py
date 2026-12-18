"""Chunking: the second place RAG goes wrong (problems P1, P3, P4 and P5).

Two Strategy classes share one Template Method (`BaseChunker.chunk`):
- `NaiveChunker` cuts the plain page text into fixed 800-character windows. Windows
  split sentences, tables and numbered steps in half, and carry no section info.
- `SemanticChunker` works on layout-parsed blocks:
    1. section changes are hard breaks (a chunk never mixes two sections);
    2. tables and warnings are atomic: one chunk each, never split;
    3. a run of numbered steps stays together;
    4. inside a section, a new chunk starts where the topic shifts, measured as
       embedding distance between neighbouring blocks (above the 90th percentile);
    5. every chunk is prefixed with its manual and section path, so a chunk that
       says "set it to 600 psi" still says *what* it is about (contextual header).
"""

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import numpy as np

from assistant.enums import ChunkStrategy, ChunkType
from assistant.models import Block, Chunk, ManualInfo
from assistant.parsing import LayoutParser, PlainParser
from assistant.profiles import ManualProfile, find_codes

log = logging.getLogger(__name__)

# Turns texts into vectors. Ingestion passes Pinecone's hosted model; tests pass a fake.
Embedder = Callable[[list[str]], list[list[float]]]

_TABLE_ID_RE = re.compile(r"^(Table \d+)")


class BaseChunker(ABC):
    """Template Method: subclasses produce draft chunks; this class numbers them and adds ids and codes."""

    strategy: ChunkStrategy

    def chunk(self, manual: ManualInfo, path: Path) -> list[Chunk]:
        drafts = self.split(manual, path)
        chunks = [
            Chunk(
                id=f"{manual.id}:{self.strategy.value}:{i:04d}",  # deterministic, so re-ingestion overwrites
                manual_id=manual.id,
                strategy=self.strategy,
                chunk_index=i,
                codes=find_codes(d["text"]),
                **d,
            )
            for i, d in enumerate(drafts)
        ]
        log.info("%s chunker: %s → %d chunks", self.strategy.value, manual.id, len(chunks))
        return chunks

    @abstractmethod
    def split(self, manual: ManualInfo, path: Path) -> list[dict]:
        """Return chunk fields (text, pages, section, type …) in document order."""


class NaiveChunker(BaseChunker):
    """The tutorial baseline: plain text, fixed-size windows, page number as the only metadata."""

    strategy = ChunkStrategy.NAIVE

    def __init__(self, chunk_chars: int = 800) -> None:
        self.chunk_chars = chunk_chars

    def split(self, manual: ManualInfo, path: Path) -> list[dict]:
        text, starts = "", []  # starts[i] = (char offset, page) where page i begins
        for page, page_text in PlainParser().parse(path):
            starts.append((len(text), page))
            text += page_text.replace("\n", " ") + " "

        def page_at(offset: int) -> int:
            return max(p for o, p in starts if o <= offset)

        drafts = []
        for start in range(0, len(text), self.chunk_chars):
            window = text[start : start + self.chunk_chars].strip()
            if window:
                end = min(start + self.chunk_chars, len(text)) - 1
                drafts.append({"text": window, "page_start": page_at(start), "page_end": page_at(end)})
        return drafts


class SemanticChunker(BaseChunker):
    """Structure-aware chunks with topic-shift breakpoints and contextual headers."""

    strategy = ChunkStrategy.SEMANTIC

    def __init__(
        self,
        profile: ManualProfile,
        embedder: Embedder,
        breakpoint_percentile: float = 90.0,
        min_tokens: int = 60,
        max_tokens: int = 450,
    ) -> None:
        self.parser = LayoutParser(profile)
        self.embedder = embedder
        self.breakpoint_percentile = breakpoint_percentile
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    def split(self, manual: ManualInfo, path: Path) -> list[dict]:
        groups = self._groups(self.parser.parse(path))
        threshold = self._distance_threshold(groups)
        drafts = []
        for section_path, units in groups:
            for blocks in self._pack(units, threshold):
                drafts.append(self._draft(manual, section_path, blocks))
        return drafts

    # ------------------------------------------------------------ steps 1-3: sections, atomic blocks, step runs

    def _groups(self, blocks: list[Block]) -> list[tuple[list[str], list[dict]]]:
        """Group blocks by section. Each unit is {blocks, atomic, vector}; step runs are one unit."""
        groups: list[tuple[list[str], list[dict]]] = []
        for b in blocks:
            if not groups or groups[-1][0] != b.section_path:
                groups.append((b.section_path, []))
            units = groups[-1][1]
            atomic = b.type in (ChunkType.TABLE, ChunkType.WARNING)
            prev = units[-1] if units else None
            if prev and not atomic and not prev["atomic"] and b.is_list_item and prev["blocks"][-1].is_list_item:
                prev["blocks"].append(b)  # keep "1. … 2. … 3. …" together
            else:
                units.append({"blocks": [b], "atomic": atomic})
        return groups

    # ------------------------------------------------------------ step 4: topic-shift breakpoints

    def _distance_threshold(self, groups) -> float:
        """Embed every prose unit once; the breakpoint is a percentile of neighbour distances."""
        prose = [u for _, units in groups for u in units if not u["atomic"]]
        vectors = self.embedder([" ".join(b.text for b in u["blocks"]) for u in prose])
        for u, v in zip(prose, vectors):
            u["vector"] = np.asarray(v) / (np.linalg.norm(v) or 1.0)
        distances = [
            1 - float(a["vector"] @ b["vector"])
            for _, units in groups
            for a, b in zip(units, units[1:])
            if not a["atomic"] and not b["atomic"]
        ]
        return float(np.percentile(distances, self.breakpoint_percentile)) if distances else 1.0

    def _pack(self, units: list[dict], threshold: float) -> list[list[Block]]:
        """Pack one section's units into chunks between min and max tokens, breaking at topic shifts."""
        chunks: list[list[Block]] = []
        current: list[Block] = []
        prev = None
        for u in units:
            if u["atomic"]:
                if current:
                    chunks.append(current)
                chunks.append(u["blocks"])
                current, prev = [], None
                continue
            size = _tokens(current)
            topic_shift = prev is not None and 1 - float(prev["vector"] @ u["vector"]) > threshold
            too_big = size + _tokens(u["blocks"]) > self.max_tokens
            if current and ((topic_shift and size >= self.min_tokens) or too_big):
                chunks.append(current)
                current = []
            current.extend(u["blocks"])
            prev = u
        if current:
            chunks.append(current)
        return chunks

    # ------------------------------------------------------------ step 5: contextual header and metadata

    def _draft(self, manual: ManualInfo, section_path: list[str], blocks: list[Block]) -> dict:
        header = " › ".join([manual.short_title, *section_path])
        first = blocks[0]
        table_id = None
        if first.type == ChunkType.TABLE and first.caption and (m := _TABLE_ID_RE.match(first.caption)):
            table_id = m.group(1)
        return {
            "text": header + "\n" + "\n".join(b.text for b in blocks),
            "page_start": min(b.page for b in blocks),
            "page_end": max(b.page for b in blocks),
            "section_path": section_path,
            "chunk_type": first.type if len(blocks) == 1 else _mixed_type(blocks),
            "safety_level": first.safety_level,
            "table_id": table_id,
            "extra": _merge_extra(blocks),
        }


def _tokens(blocks: list[Block]) -> int:
    return int(sum(len(b.text.split()) for b in blocks) * 1.3)


def _mixed_type(blocks: list[Block]) -> ChunkType:
    """A packed prose chunk is a PROCEDURE when most of it is numbered steps."""
    steps = sum(b.is_list_item for b in blocks)
    return ChunkType.PROCEDURE if steps >= 2 and steps * 2 >= len(blocks) else ChunkType.TEXT


def _merge_extra(blocks: list[Block]) -> dict:
    """Profile metadata of the first block, with list values (asset ids) unioned across blocks."""
    merged = dict(blocks[0].extra)
    for b in blocks[1:]:
        for k, v in b.extra.items():
            if isinstance(v, list):
                merged[k] = sorted(set(merged.get(k, [])) | set(v))
    return merged
