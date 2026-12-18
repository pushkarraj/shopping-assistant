"""Evaluation: run ladder questions through naive RAG, advanced RAG or the full PDF, and score them.

Scores per answer:
- hit: an expected page is among the retrieved chunks (retrieval quality);
- facts: share of expected facts found in the answer (lower-case substring match);
- refusal: the answer refuses exactly when it should (P10);
- grounded: the grounding check's verdict (advanced only);
- latency in seconds;
- LLM calls and tokens (input = context sent to the model), from `costs.metered`.
"""

import base64
import logging
import re
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from assistant.costs import Usage, metered
from assistant.enums import Approach
from assistant.graph import initial_state
from assistant.models import EvalQuestion, RetrievalConfig, RetrievedChunk
from assistant.prompts import FULL_PDF_PROMPT
from assistant.repositories import ManualRepository

log = logging.getLogger(__name__)

_CITED_RE = re.compile(r"\[p(\d+)(?:-(\d+))?\]")

_REFUSAL_RE = re.compile(
    r"not covered|not in (this|the) manual|does(n't| not) (say|contain|cover|include|mention|specify|provide)|no information",
    re.I,
)


def normalise(text: str) -> str:
    """Make fact matching robust to typography: ½ → 1/2, "150 °F" → "150°f", runs of spaces."""
    text = text.lower().replace("½", " 1/2").replace("¼", " 1/4").replace("”", '"').replace("’", "'")
    text = re.sub(r"\s+°", "°", text)
    text = re.sub(r"(\d)\.0(?=\s*%)", r"\1", text)  # "10.0%" → "10%"
    return re.sub(r"\s+", " ", text)


def is_refusal(answer: str) -> bool:
    """A refusal says so up front; a hedge later in an answer ("the source does not say X") is not one."""
    return bool(_REFUSAL_RE.search(answer[:160]))


class EvalResult(BaseModel):
    question_id: int
    system: str  # "naive", "advanced" or "full PDF"
    answer: str
    pages: list[int]
    hit: bool | None  # None for questions that should be refused
    facts_found: list[str]
    facts_missing: list[str]
    refusal_ok: bool
    grounded: bool | None = None
    latency_s: float
    steps: list[str] = []
    usage: Usage = Usage()  # LLM calls and tokens (the Cost tab)

    @property
    def fact_score(self) -> float:
        total = len(self.facts_found) + len(self.facts_missing)
        return len(self.facts_found) / total if total else 1.0

    @property
    def passed(self) -> bool:
        return not self.facts_missing and self.refusal_ok


def score(q: EvalQuestion, system: str, answer: str, chunks: list[RetrievedChunk], latency: float, grounded=None, steps=(),
          usage: Usage | None = None, pages: list[int] | None = None) -> EvalResult:
    """`pages` overrides the retrieved pages (full-PDF answers retrieve nothing; their citations count)."""
    text = normalise(answer)
    pages = pages if pages is not None else sorted({p for c in chunks for p in c.pages if p})
    found = [f for f in q.expected_facts if normalise(f) in text]
    return EvalResult(
        question_id=q.id,
        system=system,
        answer=answer,
        pages=pages,
        hit=None if q.expect_refusal else bool(set(pages) & set(q.expected_pages)),
        facts_found=found,
        facts_missing=[f for f in q.expected_facts if f not in found],
        refusal_ok=is_refusal(answer) == q.expect_refusal,
        grounded=grounded,
        latency_s=round(latency, 1),
        steps=list(steps),
        usage=usage or Usage(),
    )


class FullPdfAnswerer:
    """The no-RAG baseline: send the whole manual PDF with every question.

    The PDF goes in as a native document block, so the model reads text AND page images,
    and every question pays for the whole document in input tokens.
    """

    def __init__(self, llm: BaseChatModel, manuals: ManualRepository) -> None:
        self.llm = llm
        self.manuals = manuals
        self._pdfs: dict[str, str] = {}

    def answer(self, manual_id: str, question: str) -> str:
        manual = self.manuals.get(manual_id)
        if manual_id not in self._pdfs:
            self._pdfs[manual_id] = base64.b64encode(self.manuals.pdf_path(manual).read_bytes()).decode()
        message = HumanMessage(content=[
            {"type": "file", "base64": self._pdfs[manual_id], "mime_type": "application/pdf"},
            {"type": "text", "text": FULL_PDF_PROMPT.format(manual_title=manual.short_title, question=question)},
        ])
        return self.llm.invoke([message]).text


class Evaluator:
    """Runs one question through one approach and scores it, metering the LLM tokens it used."""

    def __init__(self, advanced: CompiledStateGraph, naive: CompiledStateGraph, full_pdf: FullPdfAnswerer | None = None) -> None:
        self.advanced = advanced
        self.naive = naive
        self.full_pdf = full_pdf

    def run(self, approach: Approach, q: EvalQuestion, config: RetrievalConfig | None = None) -> EvalResult:
        runner = {Approach.NAIVE: self.run_naive, Approach.ADVANCED: self.run_advanced, Approach.FULL_PDF: self.run_full_pdf}[approach]
        return runner(q, config)

    def run_advanced(self, q: EvalQuestion, config: RetrievalConfig | None = None) -> EvalResult:
        start = time.perf_counter()
        with metered() as usage:
            out = self.advanced.invoke(initial_state([HumanMessage(q.question)], q.manual_id, q.unit, config or RetrievalConfig()))
        chunks = [c for r in out["results"] for c in r.chunks]
        grounding = out.get("grounding")
        return score(q, "advanced", out["messages"][-1].text, chunks, time.perf_counter() - start,
                     grounding.grounded if grounding else None, out.get("steps", []), usage=usage)

    def run_naive(self, q: EvalQuestion, config: RetrievalConfig | None = None) -> EvalResult:
        start = time.perf_counter()
        state = {"messages": [HumanMessage(q.question)], "manual_id": q.manual_id, "config": config or RetrievalConfig(), "steps": []}
        with metered() as usage:
            out = self.naive.invoke(state)
        return score(q, "naive", out["messages"][-1].text, out["chunks"], time.perf_counter() - start, None,
                     out.get("steps", []), usage=usage)

    def run_full_pdf(self, q: EvalQuestion, config: RetrievalConfig | None = None) -> EvalResult:
        if self.full_pdf is None:
            raise ValueError("Evaluator was built without a FullPdfAnswerer")
        start = time.perf_counter()
        with metered() as usage:
            answer = self.full_pdf.answer(q.manual_id, q.question)
        cited = sorted({p for a, b in _CITED_RE.findall(answer) for p in range(int(a), int(b or a) + 1)})
        return score(q, "full PDF", answer, [], time.perf_counter() - start, usage=usage, pages=cited)
