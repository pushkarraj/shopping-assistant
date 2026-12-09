"""Every fixed value in the app lives here.

StrEnum members behave like plain strings (they serialize to JSON, work as
dict keys, and compare equal to "claude"), but they stop typos: you write
`Intent.COMPARE`, never the magic string "compare".
"""

from enum import StrEnum


class LLMProvider(StrEnum):
    """Values accepted by LLM_PROVIDER in .env."""

    CLAUDE = "claude"
    GEMINI = "gemini"


class LogLevel(StrEnum):
    """Values accepted by LOG_LEVEL in .env."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Intent(StrEnum):
    """What the router decides the user wants. Each intent is one graph route."""

    SHOPPING = "shopping"  # search, product details, recommendations, small talk
    COMPARE = "compare"  # side-by-side comparison of named products
    SUPPORT = "support"  # orders, returns, refunds, exchanges, tickets


class NodeName(StrEnum):
    """Graph node names, used both to build the graph and to label UI steps."""

    # Main graph
    PLANNER = "planner"
    SHOPPING = "shopping"  # each route is a subgraph, run once per sub-task
    COMPARE = "compare"
    SUPPORT = "support"
    SYNTHESIZER = "synthesizer"
    # Inside the route subgraphs
    AGENT = "agent"
    TOOLS = "tools"
    FETCH_PRODUCT = "fetch_product"
    WRITE_COMPARISON = "write_comparison"


class Category(StrEnum):
    ELECTRONICS = "electronics"
    HOME_KITCHEN = "home_kitchen"
    FASHION = "fashion"
    SPORTS = "sports"


class OrderStatus(StrEnum):
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class TicketType(StrEnum):
    REFUND = "refund"
    EXCHANGE = "exchange"
    COMPLAINT = "complaint"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"


class Difficulty(StrEnum):
    """Groups the sample questions in the UI sidebar."""

    EASY = "🟢 Easy"
    MEDIUM = "🟡 Medium"
    HARD = "🔴 Hard"
    EXPERT = "🟣 Expert (multi-intent)"
