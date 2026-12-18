"""Rule tests: parsing, chunking, metadata, code rules, check tools and settings.

No LLM and no Pinecone. Tests that parse the real PDFs skip when data/manuals/ is empty.
"""

import hashlib
import re
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from assistant.chunking import SemanticChunker
from assistant.config import Settings
from assistant.costs import Usage, UsageCallback, metered
from assistant.enums import ChunkStrategy, ChunkType, Frequency, LLMProvider
from assistant.evaluation import is_refusal, normalise
from assistant.models import Block, Chunk, MetadataFilters, RetrievedChunk
from assistant.parsing import LayoutParser
from assistant.profiles import SopProfile, TraneIomProfile
from assistant.repositories import ManualRepository, PineconeChunkStore, hybrid_scale
from assistant.tools import CheckTools, build_filter, check_citations, freshness_warning, sections_needing_warnings

DATA = Path(__file__).resolve().parents[1] / "data"
TRANE_PDF = DATA / "manuals" / "trane_user_manual.pdf"
SOP_PDF = DATA / "manuals" / "sop_hvac_001_chiller_ahu_pm.pdf"
needs_pdfs = pytest.mark.skipif(not (TRANE_PDF.exists() and SOP_PDF.exists()), reason="manual PDFs not in data/manuals/")

manuals = ManualRepository(DATA)
checks = CheckTools(manuals)


def fake_embedder(texts: list[str]) -> list[list[float]]:
    """Bag-of-words hashed into 64 dims: similar wording → similar vectors, no API call."""
    out = []
    for t in texts:
        v = np.zeros(64)
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        out.append(v.tolist())
    return out


# ---------------------------------------------------------------- parsing (real PDFs)


@pytest.fixture(scope="module")
def trane_blocks():
    return LayoutParser(TraneIomProfile()).parse(TRANE_PDF)


@pytest.fixture(scope="module")
def sop_blocks():
    return LayoutParser(SopProfile()).parse(SOP_PDF)


@needs_pdfs
def test_two_column_page_reads_step_before_its_sub_items(trane_blocks):
    texts = [b.text for b in trane_blocks if b.page == 35]
    step5 = next(i for i, t in enumerate(texts) if t.startswith("5. Pour the cleaning solution"))
    sub_a = next(i for i, t in enumerate(texts) if t.startswith("a. do not allow sprayer pressure to exceed 600 psi"))
    assert step5 < sub_a


@needs_pdfs
def test_table_6_keeps_its_unruled_test_step_and_ohms_columns(trane_blocks):
    table = next(b for b in trane_blocks if b.caption and b.caption.startswith("Table 6"))
    assert table.type == ChunkType.TABLE
    row = next(line for line in table.text.splitlines() if "Cool Stage 2" in line)
    assert "6.8K" in row and row.lstrip("| ").startswith("4")


@needs_pdfs
def test_table_7_without_column_rules_keeps_fractions_whole(trane_blocks):
    table = next(b for b in trane_blocks if b.caption and b.caption.startswith("Table 7"))
    row = next(line for line in table.text.splitlines() if "3.8 - 4.8" in line)
    assert [c.strip() for c in row.strip("|").split("|")][:4] == ["A", "3.8 - 4.8", "3 1/2", "5"]


@needs_pdfs
def test_boilerplate_is_removed(trane_blocks, sop_blocks):
    assert not any("file:///" in b.text for b in sop_blocks)
    footer = re.compile(r"^(\d+ )?RT-SVX37C-EN( \d+)?$")  # "RT-SVX37C-EN 33" page footers
    assert not any(footer.match(b.text.strip()) for b in trane_blocks)


@needs_pdfs
def test_tonnage_variants_are_tagged(trane_blocks):
    p20 = {" › ".join(b.section_path): b.extra.get("tonnage") for b in trane_blocks if b.page == 20}
    assert p20["Installation › Horizontal Discharge Conversion (5 Ton Unit)"] == "5"
    assert p20["Installation › Horizontal Discharge Conversion (6 Through 10 Ton Units)"] == "6-10"


@needs_pdfs
def test_sop_task_metadata_and_warnings(sop_blocks, trane_blocks):
    task2 = [b for b in sop_blocks if b.extra.get("pm_task") == 2]
    assert task2 and all(b.extra["frequency"] == Frequency.MONTHLY for b in task2)
    assert "AHU-06" in task2[0].extra["asset_ids"] and "CH-01" not in task2[0].extra["asset_ids"]
    assert sum(b.type == ChunkType.WARNING for b in trane_blocks) >= 20


# ---------------------------------------------------------------- chunking (synthetic blocks, fake embedder)


def _block(text, section="A", type_=ChunkType.TEXT, list_item=False, page=1):
    return Block(type=type_, text=text, page=page, section_path=[section], is_list_item=list_item)


def test_semantic_chunks_respect_sections_tables_and_step_runs():
    chunker = SemanticChunker(TraneIomProfile(), fake_embedder, min_tokens=5, max_tokens=40)
    blocks = [
        _block("Intro to coil cleaning with water and detergent."),
        _block("1. Remove the panels.", list_item=True),
        _block("2. Protect the motors from overspray.", list_item=True),
        _block("3. Spray the coil.", list_item=True),
        _block("| a | b |\n|---|---|\n| 1 | 2 |", type_=ChunkType.TABLE),
        _block("Filters are checked monthly.", section="B"),
    ]
    groups = chunker._groups(blocks)
    threshold = chunker._distance_threshold(groups)
    packed = [chunk for _, units in groups for chunk in chunker._pack(units, threshold)]
    steps = [c for c in packed if any(b.text.startswith("1.") for b in c)][0]
    assert [b.text[:2] for b in steps if b.is_list_item] == ["1.", "2.", "3."]  # never split
    assert [c for c in packed if c[0].type == ChunkType.TABLE] == [[blocks[4]]]  # atomic
    assert all(len({b.section_path[0] for b in c}) == 1 for c in packed)  # sections are hard breaks


def test_semantic_chunks_break_at_max_tokens():
    chunker = SemanticChunker(TraneIomProfile(), fake_embedder, min_tokens=5, max_tokens=30)
    blocks = [_block(" ".join(["word"] * 12) + f" {i}") for i in range(5)]
    groups = chunker._groups(blocks)
    packed = chunker._pack(groups[0][1], chunker._distance_threshold(groups))
    assert len(packed) > 1 and all(sum(len(b.text.split()) for b in c) * 1.3 <= 30 for c in packed)


def test_chunk_metadata_is_flat_and_pinecone_safe():
    c = Chunk(
        id="sop_hvac_001:semantic:0001", manual_id="sop_hvac_001", strategy=ChunkStrategy.SEMANTIC, chunk_index=1,
        text="x", page_start=3, page_end=3, section_path=["3. SCHEDULE", "PM TASK 2"],
        extra={"frequency": Frequency.MONTHLY, "asset_ids": ["AHU-01"], "est_duration": None},
    )
    meta = c.to_metadata("SOP-HVAC-001")
    assert meta["section"] == "3. SCHEDULE" and meta["section_path"] == "3. SCHEDULE › PM TASK 2"
    assert meta["frequency"] == "monthly" and meta["asset_ids"] == ["AHU-01"]
    assert None not in meta.values() and "est_duration" not in meta and "safety_level" not in meta


# ---------------------------------------------------------------- code rules


KNOWN = {"section": ["Maintenance"], "tonnage": ["5", "6-10", "all"], "asset_ids": ["AHU-03", "ALL"], "chunk_type": ["table", "warning"]}


def test_filters_are_validated_against_the_manifest():
    f, notes = build_filter(MetadataFilters(section="Maintenance", tonnage="12"), KNOWN, {"tonnage": "6-10"})
    assert f == {"section": {"$eq": "Maintenance"}}  # question's "12" wins over the unit, then is dropped
    assert any("tonnage='12'" in n for n in notes)
    f, _ = build_filter(MetadataFilters(), KNOWN, {"tonnage": "6-10"})
    assert f == {"tonnage": {"$in": ["6-10", "all"]}}  # chunks for every size stay in
    f, _ = build_filter(MetadataFilters(asset_ids="AHU-03"), KNOWN, {})
    assert f == {"asset_ids": {"$in": ["AHU-03", "ALL"]}}


def test_every_search_must_name_a_manual():
    store = PineconeChunkStore(pc=None, settings=Settings(_env_file=None, anthropic_auth_token="x"))
    with pytest.raises(ValueError, match="scoped to one manual"):
        store.search("coil cleaning", manual_id=None)


def _rc(id_, page, type_="text", section="Maintenance"):
    return RetrievedChunk(id=id_, text="t", page_start=page, page_end=page, chunk_type=type_, metadata={"section": section})


def test_citations_must_point_at_retrieved_pages():
    chunks = [_rc("a", 34), _rc("b", 35)]
    assert check_citations("Use 600 psi [p35]. Keep it under 150°F [p34-35].", chunks) == []
    assert check_citations("The warranty is 10 years [p43].", chunks) == ["[p43]"]


def test_safety_expansion_targets_sections_without_a_warning():
    assert sections_needing_warnings([_rc("a", 34), _rc("b", 28, section="Pre-Start")]) == ["Maintenance", "Pre-Start"]
    assert sections_needing_warnings([_rc("a", 34), _rc("w", 35, type_="warning")]) == []


def test_freshness_rule_flags_an_overdue_sop():
    assert "2025-01-15" in freshness_warning(manuals.get("sop_hvac_001"), date(2026, 12, 18))
    assert freshness_warning(manuals.get("sop_hvac_001"), date(2024, 12, 1)) is None
    assert freshness_warning(manuals.get("trane_rtu"), date(2026, 12, 18)) is None


# ---------------------------------------------------------------- check tools


def test_voltage_imbalance_uses_the_manuals_formula():
    r = checks.voltage_imbalance("trane_rtu", 221, 230, 227)
    assert r["value"] == 2.21 and r["limit"] == 2.0 and r["verdict"] == "FAIL" and r["pages"] == [28]
    assert checks.voltage_imbalance("trane_rtu", 230, 231, 229)["passed"]


def test_refrigerant_leak_rate_bands():
    ok = checks.refrigerant_leak_rate("sop_hvac_001", 85, 1000)
    assert ok["value"] == 8.5 and ok["passed"]
    assert "within 30 days" in checks.refrigerant_leak_rate("sop_hvac_001", 310, 1000)["action"]
    assert not checks.refrigerant_leak_rate("sop_hvac_001", 150, 1000)["passed"]
    assert "error" in checks.refrigerant_leak_rate("sop_hvac_001", 1, 0)


def test_bearing_and_sheave_limits():
    assert checks.bearing_temperature_rise("sop_hvac_001", 21)["verdict"] == "FAIL"
    assert checks.bearing_temperature_rise("sop_hvac_001", 15)["verdict"] == "PASS"
    assert checks.sheave_alignment("sop_hvac_001", 1.5)["verdict"] == "FAIL"
    assert checks.sheave_alignment("sop_hvac_001", 2.0, span_mm=250)["value"] == 0.8


def test_check_without_a_rule_in_the_selected_manual_is_an_error():
    assert "error" in checks.refrigerant_leak_rate("trane_rtu", 85, 1000)
    assert "error" in checks.voltage_imbalance("sop_hvac_001", 221, 230, 227)


def test_manual_id_is_hidden_from_the_llm():
    for t in checks.build():
        assert "manual_id" not in t.tool_call_schema.model_json_schema()["properties"]


# ---------------------------------------------------------------- hybrid math, evaluation helpers


def test_alpha_scales_dense_and_sparse():
    dense, sparse = hybrid_scale([1.0, 2.0], {"indices": [7], "values": [4.0]}, 0.25)
    assert dense == [0.25, 0.5] and sparse == {"indices": [7], "values": [3.0]}
    with pytest.raises(ValueError):
        hybrid_scale([1.0], {"indices": [], "values": []}, 1.5)


def test_fact_matching_and_refusal_detection():
    assert "3 1/2" in normalise("Deflection 3½ in.") and "150°f" in normalise("under 150 °F")
    assert is_refusal("That is not covered in Trane Precedent rooftop AC.")
    assert not is_refusal("Maximum sprayer pressure is 600 psi [p35].")
    assert not is_refusal("Sprayer pressure must not exceed 600 psi [p35]. Other limits: 15 degrees, 6 inches clearance. " * 2 + "The source does not say more.")


# ---------------------------------------------------------------- settings


def test_empty_env_values_fall_back_to_defaults(tmp_path, monkeypatch):
    """`KEY=` with no value in .env must mean "not set", not an empty value."""
    for var in ("ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "HYBRID_ALPHA"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=claude\nANTHROPIC_AUTH_TOKEN=x\nANTHROPIC_DEFAULT_SONNET_MODEL=\nHYBRID_ALPHA=\n")
    s = Settings(_env_file=env)
    assert s.model_name == Settings.model_fields["anthropic_default_sonnet_model"].default
    assert s.hybrid_alpha == 0.6


def test_settings_require_provider_key():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings(_env_file=None, llm_provider=LLMProvider.GEMINI, gemini_api_key=None)


# ---------------------------------------------------------------- token metering


def test_usage_callback_counts_tokens_only_inside_a_meter():
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    def fake_call(tokens_in: int) -> None:
        msg = AIMessage("x", usage_metadata={"input_tokens": tokens_in, "output_tokens": 10, "total_tokens": tokens_in + 10})
        UsageCallback().on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]))

    fake_call(999)  # no meter open: ignored
    with metered() as usage:
        fake_call(1000)
        contexts = [copy_context(), copy_context()]  # LangGraph copies the caller's context per branch
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda job: job[0].run(fake_call, job[1]), zip(contexts, (200, 300))))
    assert usage == Usage(llm_calls=3, input_tokens=1500, output_tokens=30)
    assert usage.cost(2.0, 10.0) == pytest.approx((1500 * 2 + 30 * 10) / 1e6)
