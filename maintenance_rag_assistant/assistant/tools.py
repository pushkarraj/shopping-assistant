"""Check tools and code rules: the parts the LLM is never trusted with.

- **Check tools (P12):** formulas and thresholds are Python, and the limits come from
  `manuals.json` with the page they were taken from. A tool for a rule the selected
  manual doesn't have returns `{"error": ...}`, so the agent says so instead of guessing.
- **Rules:** filter validation against the manifest (P7/P8), citation checks (P11),
  the safety-expansion rule (P5) and the freshness rule (P13).

`InjectedState("manual_id")` fills `manual_id` from graph state at call time; the LLM
never sees that argument, so it cannot switch manuals (P14).
"""

import re
from datetime import date
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState

from assistant.enums import ChunkType
from assistant.models import ManualInfo, MetadataFilters, RetrievedChunk
from assistant.repositories import ManualRepository

ManualId = Annotated[str, InjectedState("manual_id")]

_CITATION_RE = re.compile(r"\[p(\d+)(?:-(\d+))?\]")


# ---------------------------------------------------------------- check tools


class CheckTools:
    """Builder: the calculate agent's tools, bound to the manual registry (dependency injection)."""

    def __init__(self, manuals: ManualRepository) -> None:
        self.manuals = manuals

    def _rule(self, manual_id: str, name: str):
        manual = self.manuals.get(manual_id)
        rule = manual.check_rules.get(name)
        if rule is None:
            return manual, None, {"error": f"{manual.short_title} defines no '{name}' limit, so this check can't be run on it."}
        return manual, rule, None

    @staticmethod
    def _result(manual: ManualInfo, rule, check: str, value: float, unit: str, limit: float, passed: bool, action: str) -> dict:
        pages = ", ".join(f"p{p}" for p in rule.pages)
        return {
            "check": check,
            "value": round(value, 2),
            "unit": unit,
            "limit": limit,
            "passed": passed,
            "verdict": "PASS" if passed else "FAIL",
            "action": action,
            "source": f"{manual.doc_no} {pages} ({rule.source})",
            "pages": rule.pages,
        }

    def voltage_imbalance(self, manual_id: str, v1: float, v2: float, v3: float) -> dict:
        manual, rule, err = self._rule(manual_id, "voltage_imbalance")
        if err:
            return err
        avg = (v1 + v2 + v3) / 3
        farthest = max((v1, v2, v3), key=lambda v: abs(v - avg))
        pct = 100 * abs(avg - farthest) / avg  # the manual's formula: 100 × (AV − VD) / AV
        limit = rule.limits["max_pct"]
        passed = pct <= limit
        action = "Within limit; OK to start." if passed else "Do not operate: have the power company correct the supply first."
        return self._result(manual, rule, "Voltage imbalance", pct, "%", limit, passed, action) | {"inputs_v": [v1, v2, v3], "average_v": round(avg, 1)}

    def refrigerant_leak_rate(self, manual_id: str, lost: float, full_charge: float) -> dict:
        manual, rule, err = self._rule(manual_id, "refrigerant_leak_rate")
        if err:
            return err
        if full_charge <= 0:
            return {"error": "The full system charge must be greater than zero."}
        pct = 100 * lost / full_charge
        lim = rule.limits
        if pct > lim["repair_above_pct"]:
            action = f"Repair required within {int(lim['repair_days'])} days; do not defer. Log on EPA Form 608."
        elif pct > lim["pass_max_pct"]:
            action = "Fails the annual leak-rate criterion: leak-test, repair and log on EPA Form 608."
        else:
            action = "Within the annual limit. Log the rate on EPA Form 608 and keep monitoring."
        return self._result(manual, rule, "Annual refrigerant leak rate", pct, "%", lim["pass_max_pct"], pct <= lim["pass_max_pct"], action) | {"inputs": {"lost": lost, "full_charge": full_charge}}

    def bearing_temperature_rise(self, manual_id: str, rise_c: float) -> dict:
        manual, rule, err = self._rule(manual_id, "bearing_temperature_rise")
        if err:
            return err
        limit = rule.limits["max_c"]
        passed = rise_c <= limit
        action = "OK." if passed else "Stop and inspect: check lubrication (do not over-grease), belt tension and alignment."
        return self._result(manual, rule, "Bearing temperature rise above ambient", rise_c, "°C", limit, passed, action) | {"inputs": {"rise_c": rise_c}}

    def sheave_alignment(self, manual_id: str, offset_mm: float, span_mm: float = 100.0) -> dict:
        manual, rule, err = self._rule(manual_id, "sheave_alignment")
        if err:
            return err
        per_100 = 100 * offset_mm / span_mm
        limit = rule.limits["max_mm_per_100mm"]
        passed = per_100 <= limit
        action = "OK." if passed else "Re-align the sheaves (straight-edge or laser) and re-check belt tension."
        return self._result(manual, rule, "Sheave misalignment", per_100, "mm per 100 mm", limit, passed, action) | {"inputs": {"offset_mm": offset_mm, "span_mm": span_mm}}

    def static_pressure_drift(self, manual_id: str, measured: float, design: float) -> dict:
        manual, rule, err = self._rule(manual_id, "static_pressure_drift")
        if err:
            return err
        if design <= 0:
            return {"error": "The design static pressure must be greater than zero."}
        pct = 100 * abs(measured - design) / design
        limit = rule.limits["max_pct"]
        passed = pct <= limit
        action = "OK." if passed else "Check for filter bypass gaps or a loaded filter; re-measure after the change."
        return self._result(manual, rule, "Static pressure deviation from design", pct, "%", limit, passed, action) | {"inputs": {"measured": measured, "design": design}}

    def build(self) -> list[BaseTool]:
        """Wrap the methods as LangChain tools. Docstrings become the tool descriptions the LLM reads."""

        @tool
        def check_voltage_imbalance(v1: float, v2: float, v3: float, manual_id: ManualId) -> dict:
            """Voltage imbalance (%) of three phase-to-phase readings in volts, against the manual's limit."""
            return self.voltage_imbalance(manual_id, v1, v2, v3)

        @tool
        def check_refrigerant_leak_rate(lost: float, full_charge: float, manual_id: ManualId) -> dict:
            """Annual refrigerant leak rate (%) from refrigerant lost (added) in 12 months and the full system charge, same units."""
            return self.refrigerant_leak_rate(manual_id, lost, full_charge)

        @tool
        def check_bearing_temperature_rise(rise_c: float, manual_id: ManualId) -> dict:
            """Bearing temperature rise above ambient in °C (bearing temperature minus ambient), against the limit."""
            return self.bearing_temperature_rise(manual_id, rise_c)

        @tool
        def check_sheave_alignment(offset_mm: float, manual_id: ManualId, span_mm: float = 100.0) -> dict:
            """Sheave misalignment: offset in mm over a span in mm (default 100 mm), against the limit."""
            return self.sheave_alignment(manual_id, offset_mm, span_mm)

        @tool
        def check_static_pressure_drift(measured: float, design: float, manual_id: ManualId) -> dict:
            """Deviation (%) of the measured filter static pressure differential from design, same units."""
            return self.static_pressure_drift(manual_id, measured, design)

        return [
            check_voltage_imbalance,
            check_refrigerant_leak_rate,
            check_bearing_temperature_rise,
            check_sheave_alignment,
            check_static_pressure_drift,
        ]


# ---------------------------------------------------------------- rules


def build_filter(filters: MetadataFilters, known: dict[str, list[str]], unit_filters: dict[str, str]) -> tuple[dict, list[str]]:
    """Turn planner filters + the selected unit into a Pinecone filter, keeping only known values.

    Returns (filter, notes). Unknown values are dropped with a note: a filter on a value
    that doesn't exist returns zero hits, which looks exactly like "not in the manual".
    Chunks that apply to every variant are tagged "all"/"ALL", so `$in` keeps them.
    """
    wanted = {k: v for k, v in filters.model_dump(mode="json").items() if v}
    for k, v in unit_filters.items():
        wanted.setdefault(k, v)  # the selected unit fills in what the question didn't say
    pc_filter, notes = {}, []
    for field, value in wanted.items():
        if value not in known.get(field, []):
            notes.append(f"dropped filter {field}='{value}' (not a value in this manual)")
            continue
        if field == "tonnage":
            pc_filter[field] = {"$in": [value, "all"]}
        elif field == "asset_ids":
            pc_filter[field] = {"$in": [value, "ALL"]}
        else:
            pc_filter[field] = {"$eq": value}
    return pc_filter, notes


def check_citations(answer: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Citations like [p34] that point at no retrieved chunk (a made-up source)."""
    pages = {p for c in chunks for p in c.pages}
    bad = []
    for m in _CITATION_RE.finditer(answer):
        start, end = int(m.group(1)), int(m.group(2) or m.group(1))
        if not set(range(start, end + 1)) & pages:
            bad.append(m.group(0))
    return bad


def sections_needing_warnings(chunks: list[RetrievedChunk]) -> list[str]:
    """Sections of the retrieved procedure chunks whose warnings must be added (safety expansion)."""
    have = {c.metadata.get("section") for c in chunks if c.chunk_type == ChunkType.WARNING.value}
    sections = [c.metadata.get("section") for c in chunks if c.chunk_type != ChunkType.WARNING.value]
    return sorted({s for s in sections if s and s not in have})


def freshness_warning(manual: ManualInfo, today: date) -> str | None:
    if manual.is_overdue(today):
        return (
            f"{manual.doc_no} rev {manual.revision} was due for review on {manual.next_review:%Y-%m-%d}. "
            "Confirm it is still the current revision before relying on it."
        )
    return None
