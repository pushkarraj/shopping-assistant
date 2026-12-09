"""Tools the LLM can call. Each tool is a simulated database operation.

How LangChain tools work:
- `@tool` turns a plain function into something the LLM can call. The
  docstring becomes the tool description the model reads, and the type hints
  become its JSON argument schema (an enum like `Category` becomes a
  dropdown of allowed values).
- Tools return dicts. On a broken business rule they return {"error": ...}
  instead of raising, so the LLM can explain the problem to the customer.

Dependency Injection: the builder functions receive repositories as
arguments and return tools that close over them. No globals, so the tests
can build tools against the real JSON data without an LLM.

Security: `customer_id` is annotated with `InjectedState`. LangGraph fills
it in from graph state, and it is hidden from the LLM's view of the tool.
The model cannot choose whose orders it reads, even if a user asks it to.
"""

import logging
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState

from assistant.enums import Category, OrderStatus, TicketType
from assistant.models import Order, OrderItem, Ticket
from assistant.repositories import OrderRepository, ProductRepository, TicketRepository

# The current customer's id, taken from graph state and never from the LLM.
CustomerId = Annotated[str, InjectedState("customer_id")]

ORDER_NOT_FOUND = {"error": "Order not found for this customer."}

log = logging.getLogger(__name__)


def build_catalog_tools(products: ProductRepository, orders: OrderRepository) -> list[BaseTool]:
    """Read-only catalog tools for the shopping agent (and support agent)."""

    @tool
    def search_products(
        query: str,
        category: Category | None = None,
        max_price: float | None = None,
        min_rating: float | None = None,
    ) -> list[dict]:
        """Search the product catalog by keywords, e.g. 'wireless headphones' or 'blender'.
        Optionally filter by category, maximum price and minimum rating.
        Returns short summaries; call get_product_details for full descriptions."""
        results = products.search(query, category, max_price, min_rating)
        return [p.summary() for p in results] or [{"info": "No matching products."}]

    @tool
    def get_product_details(product: str) -> dict:
        """Full details (description, features, stock) of ONE product, by id (e.g. 'P001') or name.
        For several products, call this tool several times in parallel."""
        found = products.find(product)
        return found.model_dump() if found else {"error": f"No product matches '{product}'."}

    @tool
    def get_recommendations(
        customer_id: CustomerId,
        category: Category | None = None,
        max_price: float | None = None,
    ) -> dict:
        """Personalised recommendations based on the customer's purchase history.
        Returns top-rated, in-stock products they don't already own."""
        owned = {i.product_id for o in orders.for_customer(customer_id) for i in o.items}
        owned_categories = {products.get(pid).category for pid in owned}
        pool = [
            p
            for p in products.all()
            if p.stock > 0
            and p.id not in owned
            and (category is None or p.category == category)
            and (max_price is None or p.price <= max_price)
            # no explicit category -> stay within categories they already shop in
            and (category is not None or not owned_categories or p.category in owned_categories)
        ]
        pool.sort(key=lambda p: p.rating, reverse=True)
        return {
            "based_on_categories": sorted(owned_categories),
            "recommendations": [p.summary() for p in pool[:5]],
        }

    return [search_products, get_product_details, get_recommendations]


def build_support_tools(
    products: ProductRepository,
    orders: OrderRepository,
    tickets: TicketRepository,
    return_window_days: int,
) -> list[BaseTool]:
    """Order and after-sales tools for the support agent.

    All business rules live in the three small helpers below, so every
    tool applies them the same way.
    """

    def owned_order(order_id: str, customer_id: str) -> Order | None:
        """Ownership check: another customer's order is treated as not found."""
        order = orders.get(order_id.strip().upper())
        if order and order.customer_id != customer_id:
            # Worth a WARNING: someone asked about another customer's order.
            log.warning("Ownership check blocked: customer %s asked for %s", customer_id, order.id)
            return None
        return order

    def eligibility(order: Order) -> tuple[bool, str]:
        """Return-window rule shared by eligibility checks, refunds and exchanges."""
        if order.status != OrderStatus.DELIVERED:
            return False, f"Order is {order.status}; only delivered orders can be returned."
        days = order.delivered_days_ago
        if days > return_window_days:
            return False, f"Delivered {days} days ago; the return window is {return_window_days} days."
        return True, f"Eligible: {return_window_days - days} days left in the return window."

    def returnable_item(order_id: str, product: str, customer_id: str) -> OrderItem | dict:
        """All refund/exchange preconditions. Returns the order item, or an error dict."""
        order = owned_order(order_id, customer_id)
        if order is None:
            return ORDER_NOT_FOUND
        ok, message = eligibility(order)
        if not ok:
            log.info("Return rejected for %s: %s", order.id, message)
            return {"error": message}
        found = products.find(product)
        item = next((i for i in order.items if found and i.product_id == found.id), None)
        if item is None:
            return {"error": f"'{product}' is not part of order {order.id}."}
        # One refund or exchange per item: a second request would pay out twice.
        existing = [t for t in tickets.for_item(order.id, item.product_id) if t.type is not TicketType.COMPLAINT]
        if existing:
            log.info("Duplicate return blocked: %s in %s already has %s", found.id, order.id, existing[0].id)
            return {"error": f"{found.name} in {order.id} already has {existing[0].type} ticket {existing[0].id}."}
        return item

    def order_view(order: Order) -> dict:
        """Order as a dict, with product names added for the LLM."""
        data = order.model_dump()
        for item in data["items"]:
            item["name"] = products.get(item["product_id"]).name
        return data

    @tool
    def list_my_orders(customer_id: CustomerId) -> list[dict]:
        """List all orders of the current customer."""
        return [order_view(o) for o in orders.for_customer(customer_id)]

    @tool
    def get_order(order_id: str, customer_id: CustomerId) -> dict:
        """Status and items of one order, e.g. 'ORD-1001'."""
        order = owned_order(order_id, customer_id)
        return order_view(order) if order else ORDER_NOT_FOUND

    @tool
    def check_return_eligibility(order_id: str, customer_id: CustomerId) -> dict:
        """Check whether an order can be refunded or exchanged (it must be delivered,
        within the return window). Always call this before request_refund or request_exchange."""
        order = owned_order(order_id, customer_id)
        if order is None:
            return ORDER_NOT_FOUND
        ok, message = eligibility(order)
        return {"order_id": order.id, "eligible": ok, "reason": message, "items": order_view(order)["items"]}

    @tool
    def request_refund(order_id: str, product_id: str, reason: str, customer_id: CustomerId) -> dict:
        """Create a refund ticket for one product of an eligible order."""
        item = returnable_item(order_id, product_id, customer_id)
        if isinstance(item, dict):
            return item
        ticket = tickets.add(
            Ticket(
                id=tickets.next_id(),
                customer_id=customer_id,
                type=TicketType.REFUND,
                order_id=order_id.strip().upper(),
                product_id=item.product_id,
                amount=item.unit_price * item.quantity,
                reason=reason,
            )
        )
        log.info("Ticket %s: refund $%.2f for %s/%s (customer %s)", ticket.id, ticket.amount, ticket.order_id, ticket.product_id, customer_id)
        return {"ticket": ticket.model_dump(), "message": f"Refund of ${ticket.amount:.2f} requested."}

    @tool
    def request_exchange(
        order_id: str, product_id: str, new_product_id: str, reason: str, customer_id: CustomerId
    ) -> dict:
        """Exchange one product of an eligible order for a different, in-stock product.
        new_product_id can be an id or a product name."""
        item = returnable_item(order_id, product_id, customer_id)
        if isinstance(item, dict):
            return item
        new = products.find(new_product_id)
        if new is None:
            return {"error": f"No product matches '{new_product_id}'."}
        if new.id == item.product_id:
            return {"error": "The replacement must be a different product."}
        if new.stock <= 0:
            return {"error": f"{new.name} is out of stock and cannot be used for an exchange."}

        difference = new.price - item.unit_price
        ticket = tickets.add(
            Ticket(
                id=tickets.next_id(),
                customer_id=customer_id,
                type=TicketType.EXCHANGE,
                order_id=order_id.strip().upper(),
                product_id=item.product_id,
                new_product_id=new.id,
                amount=difference,
                reason=reason,
            )
        )
        log.info("Ticket %s: exchange %s -> %s, difference $%.2f (customer %s)", ticket.id, item.product_id, new.id, difference, customer_id)
        payment = (
            f"customer pays ${difference:.2f} extra" if difference > 0 else f"customer is refunded ${-difference:.2f}"
        )
        return {"ticket": ticket.model_dump(), "message": f"Exchange to {new.name} requested; {payment}."}

    @tool
    def create_support_ticket(
        subject: str, description: str, customer_id: CustomerId, order_id: str | None = None
    ) -> dict:
        """Open a general complaint or support ticket (damaged item, late delivery,
        or a return that is outside the return window)."""
        if order_id and owned_order(order_id, customer_id) is None:
            return ORDER_NOT_FOUND
        ticket = tickets.add(
            Ticket(
                id=tickets.next_id(),
                customer_id=customer_id,
                type=TicketType.COMPLAINT,
                order_id=order_id.strip().upper() if order_id else None,
                reason=f"{subject}: {description}",
            )
        )
        log.info("Ticket %s: complaint %r (customer %s)", ticket.id, subject, customer_id)
        return {"ticket": ticket.model_dump(), "message": "Support ticket created."}

    @tool
    def list_my_tickets(customer_id: CustomerId) -> list[dict]:
        """List the current customer's support, refund and exchange tickets."""
        return [t.model_dump() for t in tickets.for_customer(customer_id)] or [{"info": "No tickets yet."}]

    return [
        list_my_orders,
        get_order,
        check_return_eligibility,
        request_refund,
        request_exchange,
        create_support_ticket,
        list_my_tickets,
    ]
