"""Pydantic models: parsed blocks, chunks, the manual registry, planner output and results.

Pydantic validates the registry and question files on load, and gives the LLM
exact shapes for structured output (`with_structured_output(Model)`); field
descriptions become part of the prompt the model sees.
"""

from datetime import date

from pydantic import BaseModel, Field

from assistant.enums import ChunkStrategy, ChunkType, Difficulty, Frequency, RagProblem, Route, SafetyLevel

# ---------------------------------------------------------------- parsing and chunks


class Block(BaseModel):
    """One piece of a parsed page: a paragraph, a list item, a table or a warning box."""

    type: ChunkType
    text: str
    page: int
    section_path: list[str] = []  # e.g. ["Maintenance", "Annual Maintenance", "Coil Cleaning"]
    is_list_item: bool = False  # starts with "1." / "a." / "•"
    safety_level: SafetyLevel | None = None
    caption: str | None = None  # "Table 6. Service test guide …"
    extra: dict = {}  # manual-specific metadata from the profile (tonnage, asset ids, frequency …)


class Chunk(BaseModel):
    """What gets embedded and stored in Pinecone. Metadata drives filters and citations."""

    id: str  # deterministic: "<manual_id>:<strategy>:<index>", so re-ingestion overwrites
    manual_id: str
    strategy: ChunkStrategy
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    section_path: list[str] = []
    chunk_type: ChunkType = ChunkType.TEXT
    safety_level: SafetyLevel | None = None
    table_id: str | None = None
    codes: list[str] = []  # exact identifiers found (LPC1, J6-9 …), shown in the inspector
    extra: dict = {}

    @property
    def section(self) -> str:
        return self.section_path[0] if self.section_path else ""

    def token_count(self) -> int:
        return int(len(self.text.split()) * 1.3)  # ponytail: word-based estimate; use a tokenizer if limits get tight

    def to_metadata(self, doc_no: str) -> dict:
        """Flat metadata for Pinecone: strings, numbers, booleans and string lists only, never None."""
        meta = {
            "manual_id": self.manual_id,
            "doc_no": doc_no,
            "strategy": self.strategy.value,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "section_path": " › ".join(self.section_path),
            "chunk_type": self.chunk_type.value,
            "token_count": self.token_count(),
        }
        optional = {"safety_level": self.safety_level, "table_id": self.table_id, "codes": self.codes, **self.extra}
        meta.update({k: (v.value if hasattr(v, "value") else v) for k, v in optional.items() if v not in (None, [], "")})
        return meta


# ---------------------------------------------------------------- manual registry


class Unit(BaseModel):
    """A selectable piece of equipment covered by a manual (a model number or an asset)."""

    id: str
    label: str
    filters: dict[str, str] = {}  # metadata it implies, e.g. {"tonnage": "6-10"} or {"asset_ids": "AHU-03"}


class CheckRule(BaseModel):
    """A limit from the manual that a deterministic tool enforces, with its source page."""

    limits: dict[str, float]
    pages: list[int]
    source: str


class ManualInfo(BaseModel):
    id: str
    title: str
    short_title: str
    doc_no: str
    revision: str
    published: str
    next_review: date | None = None
    file: str
    profile: str
    unit_label: str  # "Unit model" or "Asset"
    units: list[Unit] = []
    check_rules: dict[str, CheckRule] = {}

    def is_overdue(self, today: date) -> bool:
        return self.next_review is not None and self.next_review < today


# ---------------------------------------------------------------- planner (structured output)


class MetadataFilters(BaseModel):
    """Optional metadata filters the planner may extract. Code validates every value before use."""

    section: str | None = Field(None, description="Top-level manual section, only if the question clearly targets one.")
    chunk_type: ChunkType | None = Field(None, description="'table' for values from a table, 'warning' for safety warnings.")
    tonnage: str | None = Field(None, description="Unit size variant: '5' or '6-10' (Trane manual only).")
    asset_ids: str | None = Field(None, description="One asset id such as 'AHU-03' (SOP only).")
    frequency: Frequency | None = Field(None, description="Maintenance interval, if the question names one.")


class SubQuestion(BaseModel):
    route: Route = Field(description="Which path answers this sub-question.")
    query: str = Field(description="A self-contained search query for this sub-question, using the manual's terms.")
    filters: MetadataFilters = Field(default_factory=MetadataFilters)


class QueryPlan(BaseModel):
    reasoning: str = Field(description="One short sentence explaining the plan.")
    sub_questions: list[SubQuestion] = Field(description="1 to 3 sub-questions, in the order the user asked.")


class RelevanceGrades(BaseModel):
    relevant_ids: list[str] = Field(description="Ids of the chunks that help answer the question.")
    reasoning: str = Field(description="One short sentence.")


class GroundingCheck(BaseModel):
    grounded: bool = Field(description="True only if every factual claim is supported by the sources.")
    unsupported_claims: list[str] = Field(default_factory=list, description="Claims not supported by any source.")


# ---------------------------------------------------------------- retrieval results and config


class RetrievedChunk(BaseModel):
    id: str
    text: str
    page_start: int
    page_end: int
    section_path: str = ""
    chunk_type: str = ChunkType.TEXT.value
    manual_id: str = ""
    score: float = 0.0  # hybrid (or dense) similarity from Pinecone
    rerank_score: float | None = None
    added_by: str = "search"  # "search", "neighbour" or "warning" (context expansion)
    metadata: dict = {}

    @property
    def pages(self) -> list[int]:
        return list(range(self.page_start, self.page_end + 1))

    @property
    def citation(self) -> str:
        return f"p{self.page_start}" if self.page_start == self.page_end else f"p{self.page_start}-{self.page_end}"


class RetrievalConfig(BaseModel):
    """Which techniques are on. The RAG Lab flips these; Chat uses the defaults (everything on)."""

    strategy: ChunkStrategy = ChunkStrategy.SEMANTIC
    alpha: float = 0.6
    use_filters: bool = True
    use_rerank: bool = True
    expand_context: bool = True
    grade_chunks: bool = True
    decompose: bool = True
    verify: bool = True
    scope_to_manual: bool = True  # only the RAG Lab can turn this off, to demo cross-manual contamination


class TaskResult(BaseModel):
    """What one route produced for one sub-question (collected from parallel branches)."""

    index: int
    route: Route
    query: str
    answer: str
    chunks: list[RetrievedChunk] = []


# ---------------------------------------------------------------- evaluation


class EvalQuestion(BaseModel):
    id: int
    tier: Difficulty
    manual_id: str
    unit: str | None = None
    question: str
    expected_pages: list[int]
    expected_facts: list[str]  # lower-case substrings the answer must contain
    problems: list[RagProblem]
    expect_refusal: bool = False
