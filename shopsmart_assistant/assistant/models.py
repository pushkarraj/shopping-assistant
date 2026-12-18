"""Domain models: the shape of every record our fake database holds.

Pydantic validates the JSON data on load (a typo in a category fails fast)
and gives tools a clean `.model_dump()` to return to the LLM.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from assistant.enums import Category, Intent, OrderStatus, TicketStatus, TicketType


class Product(BaseModel):
    id: str
    name: str
    category: Category
    price: float
    rating: float
    stock: int
    description: str  # rich text; the compare node reasons over it
    features: list[str]
    tags: list[str]
    reviews: list[str] = []  # short customer quotes; the compare node can cite them

    def summary(self) -> dict:
        """Short form for search results, so the LLM context stays small."""
        return self.model_dump(include={"id", "name", "category", "price", "rating", "stock"})


class Customer(BaseModel):
    id: str
    name: str
    email: str
    tier: str


class OrderItem(BaseModel):
    product_id: str
    quantity: int
    unit_price: float


class Order(BaseModel):
    id: str
    customer_id: str
    items: list[OrderItem]
    status: OrderStatus
    total: float
    # ponytail: relative days keep the demo data from going stale; use real dates with a real DB
    delivered_days_ago: int | None = None


class Ticket(BaseModel):
    id: str
    customer_id: str
    type: TicketType
    status: TicketStatus = TicketStatus.OPEN
    order_id: str | None = None
    product_id: str | None = None
    new_product_id: str | None = None  # exchanges only
    amount: float | None = None  # refunds only (or the exchange price difference)
    reason: str
    created_at: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


class SubTask(BaseModel):
    """One independent piece of the user's request, handled by one route."""

    intent: Intent = Field(description="Which route handles this sub-task.")
    request: str = Field(
        description="A self-contained instruction for that route, including every detail it needs "
        "(order ids, product names, budget), e.g. 'Refund the VitaBlend 900 from ORD-1003, it arrived broken'."
    )
    product_queries: list[str] = Field(
        default_factory=list,
        description="For compare only: each product name to compare, one per item (at least two).",
    )


class Plan(BaseModel):
    """Structured output of the planner node.

    `llm.with_structured_output(Plan)` makes the LLM return exactly this shape,
    so no string parsing is needed. Field descriptions become part of the
    prompt the model sees.

    One sub-task means a normal single-route question. Several sub-tasks
    means a multi-intent question: they run on their routes IN PARALLEL, and
    the synthesizer merges the answers.
    """

    reasoning: str = Field(description="One short sentence explaining the plan.")
    tasks: list[SubTask] = Field(description="1 to 4 independent sub-tasks, in the order the user mentioned them.")


class TaskResult(BaseModel):
    """What one route produced for one sub-task (collected from parallel branches)."""

    index: int  # position in the plan, so results can be shown in the user's order
    intent: Intent
    request: str
    answer: str
