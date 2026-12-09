"""Business-rule checks for the support tools. No LLM or API key needed.

Run with: uv run pytest -q
"""

from assistant.config import Settings
from assistant.enums import LLMProvider
from assistant.repositories import OrderRepository, ProductRepository, TicketRepository
from assistant.tools import build_catalog_tools, build_support_tools

DATA_DIR = Settings.model_fields["data_dir"].default
ALEX = "C001"


def make_tools():
    products, orders, tickets = ProductRepository(DATA_DIR), OrderRepository(DATA_DIR), TicketRepository(DATA_DIR)
    support = {t.name: t for t in build_support_tools(products, orders, tickets, return_window_days=30)}
    catalog = {t.name: t for t in build_catalog_tools(products, orders)}
    return support, catalog, tickets


def test_refund_on_eligible_order_creates_ticket_once():
    tools, _, tickets = make_tools()
    args = {"order_id": "ORD-1003", "product_id": "VitaBlend 900", "reason": "broken", "customer_id": ALEX}
    result = tools["request_refund"].invoke(args)
    assert result["ticket"]["id"] == "TKT-1004"  # tickets.json already holds TKT-1001..1003
    assert result["ticket"]["amount"] == 89.0
    assert len(tickets.for_customer(ALEX)) == 2  # seeded complaint + new refund
    assert "already has refund ticket" in tools["request_refund"].invoke(args)["error"]


def test_refund_on_multi_item_order_uses_line_price_times_quantity():
    tools, _, _ = make_tools()
    result = tools["request_refund"].invoke(
        {"order_id": "ORD-1009", "product_id": "BeamPro Headlamp", "reason": "dim", "customer_id": ALEX}
    )
    assert result["ticket"]["amount"] == 70.0  # 2 × $35


def test_refund_rejected_when_not_delivered_or_outside_window():
    tools, _, _ = make_tools()
    shipped = tools["request_refund"].invoke(
        {"order_id": "ORD-1001", "product_id": "P007", "reason": "x", "customer_id": ALEX}
    )
    too_old = tools["request_refund"].invoke(
        {"order_id": "ORD-1005", "product_id": "P015", "reason": "x", "customer_id": ALEX}
    )
    assert "only delivered" in shipped["error"]
    assert "45 days" in too_old["error"]


def test_exchange_rejects_out_of_stock_and_accepts_in_stock():
    tools, _, _ = make_tools()
    base = {"order_id": "ORD-1002", "product_id": "BassBoost X", "reason": "want ANC", "customer_id": ALEX}
    out = tools["request_exchange"].invoke({**base, "new_product_id": "Nimbus ANC Max"})
    ok = tools["request_exchange"].invoke({**base, "new_product_id": "SoundWave Pro"})
    assert "out of stock" in out["error"]
    assert ok["ticket"]["new_product_id"] == "P001"
    assert ok["ticket"]["amount"] == 70.0  # customer pays the price difference


def test_other_customers_order_is_not_found():
    tools, _, _ = make_tools()
    assert "error" in tools["get_order"].invoke({"order_id": "ORD-1004", "customer_id": ALEX})


def test_search_and_fuzzy_name_lookup():
    _, catalog, _ = make_tools()
    hits = catalog["search_products"].invoke({"query": "wireless headphones", "max_price": 150})
    assert hits[0]["name"] == "BassBoost X"  # matches both words, so it ranks first
    assert catalog["get_product_details"].invoke({"product": "soundwave pro headphones"})["id"] == "P001"


def test_empty_env_values_fall_back_to_defaults(tmp_path, monkeypatch):
    """`KEY=` with no value in .env must mean "not set", not an empty model name."""
    for var in ("ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=claude\nANTHROPIC_AUTH_TOKEN=x\nANTHROPIC_DEFAULT_SONNET_MODEL=\nANTHROPIC_BASE_URL=\n")
    s = Settings(_env_file=env)
    assert s.model_name == Settings.model_fields["anthropic_default_sonnet_model"].default
    assert s.anthropic_base_url is None


def test_empty_provider_key_is_reported_as_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=claude\nANTHROPIC_AUTH_TOKEN=\n")
    try:
        Settings(_env_file=env)
    except ValueError as e:
        assert "ANTHROPIC_AUTH_TOKEN" in str(e)
    else:
        raise AssertionError("empty token should fail")


def test_settings_require_provider_key():
    try:
        Settings(_env_file=None, llm_provider=LLMProvider.GEMINI, gemini_api_key=None)
    except ValueError as e:
        assert "GEMINI_API_KEY" in str(e)
    else:
        raise AssertionError("missing key should fail")
