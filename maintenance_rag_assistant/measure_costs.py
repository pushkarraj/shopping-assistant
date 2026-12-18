"""CLI: measure LLM tokens and accuracy per approach once, for the Cost analysis tab.

    uv run python measure_costs.py                      # all questions; full PDF on 1 question per tier
    uv run python measure_costs.py --full-pdf-per-tier 2

Naive and advanced RAG run on every ladder question (about 2 cents each). The full-PDF
approach sends the whole manual every time (~113k tokens on the Trane manual, ~$0.23),
so it runs on a sample: its cost per question barely depends on the question.
Only metrics are saved (no answer text), to data/cost_results.json.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from assistant.config import get_settings
from assistant.enums import Approach
from assistant.evaluation import Evaluator, FullPdfAnswerer
from assistant.graph import ManualGraphBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-pdf-per-tier", type=int, default=1, help="full-PDF runs per manual and tier (default 1)")
    args = parser.parse_args()

    settings = get_settings()
    builder = ManualGraphBuilder(settings)
    evaluator = Evaluator(builder.build(), builder.build_naive(), FullPdfAnswerer(builder.llm, builder.manuals))

    jobs, sampled = [], defaultdict(int)
    for q in builder.questions.all():
        jobs += [(q, Approach.NAIVE), (q, Approach.ADVANCED)]
        if sampled[(q.manual_id, q.tier)] < args.full_pdf_per_tier:
            sampled[(q.manual_id, q.tier)] += 1
            jobs.append((q, Approach.FULL_PDF))
    print(f"{len(jobs)} runs ({sum(a is Approach.FULL_PDF for _, a in jobs)} full-PDF)…")

    def run(job):
        q, approach = job
        r = evaluator.run(approach, q)
        print(f"  Q{q.id:<2} {approach:20} {'PASS' if r.passed else 'fail'}  {r.usage.input_tokens:>7,} tokens in", flush=True)
        return {
            "question_id": q.id, "manual_id": q.manual_id, "tier": q.tier.value, "approach": approach.value,
            "passed": r.passed, "fact_score": round(r.fact_score, 3), "latency_s": r.latency_s, **r.usage.model_dump(),
        }

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs))

    out = settings.data_dir / "cost_results.json"
    out.write_text(json.dumps({
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "full_pdf_per_tier": args.full_pdf_per_tier,
        "rows": rows,
    }, indent=1))
    spent = sum(
        (r["input_tokens"] * settings.price_llm_input_per_mtok + r["output_tokens"] * settings.price_llm_output_per_mtok) / 1e6
        for r in rows
    )
    print(f"Saved {len(rows)} rows to {out.name}. LLM spend ≈ ${spent:.2f}")


if __name__ == "__main__":
    main()
