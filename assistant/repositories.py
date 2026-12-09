"""The fake database, built with the Repository pattern.

Tools never touch JSON files or dicts directly; they call methods like
`products.search(...)` or `orders.for_customer(...)`. Swapping the JSON files
for Postgres later means rewriting this file only, not the tools or the graph.

Writes (new tickets) are kept in memory, so restarting the app gives a clean demo.
"""

import difflib
import json
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel

from assistant.enums import Category
from assistant.models import Customer, Order, Product, Ticket

T = TypeVar("T", bound=BaseModel)

# Words that carry no meaning for a product search.
_STOPWORDS = {"the", "and", "for", "with", "under", "some", "any", "you", "have", "sell", "show", "me", "a", "do"}


class BaseRepository(Generic[T]):
    """Generic in-memory store for one model type, keyed by `id`.

    Subclasses only declare `model` and `filename`, and add their own query
    methods. Everything else (load, get, all, add) is inherited.
    """

    model: type[T]
    filename: str | None = None  # None = starts empty

    def __init__(self, data_dir: Path) -> None:
        self._items: dict[str, T] = {}
        if self.filename:
            for raw in json.loads((data_dir / self.filename).read_text()):
                item = self.model.model_validate(raw)  # validation: bad data fails at startup
                self._items[item.id] = item

    def get(self, item_id: str) -> T | None:
        return self._items.get(item_id)

    def all(self) -> list[T]:
        return list(self._items.values())

    def add(self, item: T) -> T:
        self._items[item.id] = item
        return item


class ProductRepository(BaseRepository[Product]):
    model = Product
    filename = "products.json"

    def search(
        self,
        query: str = "",
        category: Category | None = None,
        max_price: float | None = None,
        min_rating: float | None = None,
        limit: int = 8,
    ) -> list[Product]:
        """Keyword search with filters, best matches first.

        ponytail: keyword match over name, description and tags. Swap in embeddings
        (a vector store) if the catalog grows past a few hundred items.
        """
        words = [w.rstrip("s") for w in query.lower().replace("-", " ").split()]
        words = [w for w in words if len(w) > 2 and w not in _STOPWORDS]

        scored: list[tuple[int, Product]] = []
        for p in self.all():
            if category and p.category != category:
                continue
            if max_price is not None and p.price > max_price:
                continue
            if min_rating is not None and p.rating < min_rating:
                continue
            haystack = f"{p.name} {p.description} {' '.join(p.tags)}".lower().replace("-", " ")
            score = sum(w in haystack for w in words)
            if words and score == 0:
                continue
            scored.append((score, p))

        scored.sort(key=lambda sp: (sp[0], sp[1].rating), reverse=True)
        return [p for _, p in scored[:limit]]

    def find(self, text: str) -> Product | None:
        """Resolve an id ("P001") or a loosely typed name ("soundwave pro") to a product."""
        text = text.strip()
        if product := self.get(text.upper()):
            return product
        by_name = {p.name.lower(): p for p in self.all()}
        lowered = text.lower()
        for name, product in by_name.items():
            if name in lowered or (len(lowered) >= 4 and lowered in name):
                return product
        close = difflib.get_close_matches(lowered, by_name, n=1, cutoff=0.5)  # stdlib fuzzy match
        return by_name[close[0]] if close else None


class CustomerRepository(BaseRepository[Customer]):
    model = Customer
    filename = "customers.json"


class OrderRepository(BaseRepository[Order]):
    model = Order
    filename = "orders.json"

    def for_customer(self, customer_id: str) -> list[Order]:
        return [o for o in self.all() if o.customer_id == customer_id]


class TicketRepository(BaseRepository[Ticket]):
    model = Ticket
    filename = "tickets.json"  # history; new tickets stay in memory, so a restart resets the demo

    def next_id(self) -> str:
        return f"TKT-{1001 + len(self._items)}"

    def for_customer(self, customer_id: str) -> list[Ticket]:
        return [t for t in self.all() if t.customer_id == customer_id]

    def for_item(self, order_id: str, product_id: str) -> list[Ticket]:
        return [t for t in self.all() if t.order_id == order_id and t.product_id == product_id]
