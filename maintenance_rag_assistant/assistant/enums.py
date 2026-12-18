"""Every fixed value in the app lives here.

StrEnum members behave like plain strings (JSON, dict keys, Pinecone
metadata), but they stop typos: you write `ChunkType.WARNING`, never "warning".
"""

from enum import StrEnum


class LLMProvider(StrEnum):
    """Values accepted by LLM_PROVIDER in .env."""

    CLAUDE = "claude"
    GEMINI = "gemini"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class ChunkStrategy(StrEnum):
    """How a manual was chunked. Each strategy is its own Pinecone namespace."""

    NAIVE = "naive"  # plain page text, fixed-size windows, almost no metadata
    SEMANTIC = "semantic"  # layout-aware parsing, structure + semantic breakpoints, rich metadata


class ChunkType(StrEnum):
    """What a parsed block or chunk contains. Stored as metadata, so retrieval can filter on it."""

    TEXT = "text"
    PROCEDURE = "procedure"  # numbered steps kept together
    TABLE = "table"  # an extracted table, kept atomic, as markdown
    WARNING = "warning"  # a WARNING / CAUTION / NOTICE box


class SafetyLevel(StrEnum):
    WARNING = "WARNING"
    CAUTION = "CAUTION"
    NOTICE = "NOTICE"


class Frequency(StrEnum):
    """Preventive-maintenance intervals used in SOPs."""

    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    SEMI_ANNUAL = "semi-annual"
    ANNUAL = "annual"


class Route(StrEnum):
    """What the planner decides a sub-question needs. Each route is one graph path."""

    LOOKUP = "lookup"  # facts, specs, tables, codes
    PROCEDURE = "procedure"  # step-by-step instructions (safety warnings are mandatory)
    CALCULATE = "calculate"  # a measured value checked against a limit in the manual
    OUT_OF_SCOPE = "out_of_scope"  # not about this equipment manual


class NodeName(StrEnum):
    """Graph node names, used both to build the graphs and to label UI steps."""

    # Main graph
    ANALYZE_QUERY = "analyze_query"
    LOOKUP = "lookup"
    PROCEDURE = "procedure"
    CALCULATE = "calculate"
    OUT_OF_SCOPE = "out_of_scope"
    SYNTHESIZE = "synthesize"
    VERIFY = "verify_grounding"
    # Retrieval subgraph
    HYBRID_SEARCH = "hybrid_search"
    RERANK = "rerank"
    EXPAND_CONTEXT = "expand_context"
    GRADE_CHUNKS = "grade_chunks"
    REWRITE_QUERY = "rewrite_query"
    WRITE_ANSWER = "write_answer"
    # Calculate subgraph
    AGENT = "agent"
    TOOLS = "tools"
    # Naive baseline graph
    DENSE_SEARCH = "dense_search"
    NAIVE_ANSWER = "naive_answer"


class Approach(StrEnum):
    """The three ways of answering that the Cost tab compares."""

    NAIVE = "naive RAG"
    ADVANCED = "advanced RAG"
    FULL_PDF = "full PDF in prompt"


class Difficulty(StrEnum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"
    EXPERT = "Expert"


class RagProblem(StrEnum):
    """The RAG failure modes this demo shows. Values are the labels the UI displays."""

    P1_PARSING = "P1 · Garbled two-column parsing"
    P2_BOILERPLATE = "P2 · Header/footer noise"
    P3_TABLES = "P3 · Flattened tables"
    P4_CHUNK_BOUNDARIES = "P4 · Procedures split across chunks"
    P5_MISSING_SAFETY = "P5 · Missing safety context"
    P6_EXACT_TERMS = "P6 · Exact codes missed by semantic search"
    P7_WRONG_VARIANT = "P7 · Right topic, wrong variant"
    P8_NOISY_RANKING = "P8 · Right chunk ranked too low"
    P9_MULTI_PART = "P9 · Multi-part question"
    P10_NOT_IN_DOCS = "P10 · Answer not in the manual"
    P11_HALLUCINATION = "P11 · Made-up numbers"
    P12_MATH = "P12 · LLM arithmetic"
    P13_STALE_DOC = "P13 · Stale document"
    P14_CROSS_MANUAL = "P14 · Cross-manual contamination"
