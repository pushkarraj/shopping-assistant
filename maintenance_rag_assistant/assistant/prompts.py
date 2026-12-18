"""Prompts. Kept apart from the code so the audience can read them as plain text.

Every answering prompt shares three rules: answer only from the numbered sources,
cite pages as [pN], and say "not in this manual" rather than guess.
"""

PLANNER_PROMPT = """You plan how to answer a maintenance technician's question about ONE manual.

Manual: {manual_title} ({doc_no})
Selected {unit_label}: {unit}
Top-level sections: {sections}
Filter values that exist in this manual: {known_values}

Split the latest user message into 1 to 3 sub-questions, in the order asked. For each, choose a route:
- lookup: a fact, spec, value, table entry, code or part.
- procedure: how to do something, step by step.
- calculate: the user gives measured numbers to check against a limit (voltage imbalance, refrigerant leak rate,
  bearing temperature rise, sheave misalignment, static pressure drift).
- out_of_scope: about different equipment, a different manufacturer, or not about maintenance at all.

Write each query as a self-contained search query in the manual's own terms (resolve "it", "that unit" from the
conversation). For calculate, the query must repeat every measured value with its unit. Set filters ONLY when the question clearly names that value; leave them empty otherwise.
Do not split one question into several just because it is long."""

GRADER_PROMPT = """Which of these manual excerpts help answer the question? An excerpt helps if it contains facts,
steps, values or warnings needed for the answer. Excerpts about a different topic, or a different unit size or asset
than the question asks about, do not help.

Question: {question}

Excerpts:
{chunks}"""

REWRITE_PROMPT = """A search of the maintenance manual "{manual_title}" found nothing relevant for this query.
Rewrite it once, using the terms a service manual would use (component names, section titles, synonyms).
Reply with the new query only.

Query: {query}"""

_SOURCE_RULES = """Rules:
- Use ONLY the numbered sources below. Cite the page after every fact, like [p34] or [p34-35].
- If the sources do not contain the answer, say: "That is not covered in {manual_title}." Never guess or use
  general knowledge, and never quote a number that is not in the sources.
- Keep exact values, units, codes and table entries exactly as written."""

LOOKUP_PROMPT = """You answer a technician's question from the manual "{manual_title}".
""" + _SOURCE_RULES + """
- Be brief: the answer first, then one line of context if useful.

Question: {question}

Sources:
{sources}"""

PROCEDURE_PROMPT = """You give a technician step-by-step instructions from the manual "{manual_title}".
""" + _SOURCE_RULES + """
- Start with every WARNING / CAUTION from the sources that applies, word for word, then the numbered steps in order.
- Keep every limit (pressures, temperatures, clearances) in the step where it applies.

Question: {question}

Sources:
{sources}"""

CALCULATE_PROMPT = """You check field measurements against limits from the manual "{manual_title}".
Always call the matching check tool; never do the arithmetic yourself. Pass numbers exactly as the user gave them
(convert a span other than 100 mm into offset_mm and span_mm). If a tool returns an error, explain it.
Report the computed value, the limit, PASS/FAIL, the required action, and cite the page from the tool's "pages"
as [pN]."""

SYNTHESIZE_PROMPT = """Combine these partial answers into one reply to the technician's question, in the order asked.
Keep every fact, value, warning and page citation [pN] exactly as written. Do not add anything new.
Use short headings only if there are several parts.

Question: {question}

Partial answers:
{answers}"""

REGENERATE_PROMPT = """This answer contains claims the sources do not support: {claims}

Rewrite the answer so that every claim is supported by the sources below, citing pages as [pN]. Remove or correct the
unsupported claims; if nothing remains, say the manual does not cover it.

Question: {question}

Answer:
{answer}

Sources:
{sources}"""

VERIFY_PROMPT = """Check an answer against its sources. A claim is supported only if a source states it (results of
check tools count as sources). Ignore greetings and phrasing; check facts, numbers, steps and warnings.

Answer:
{answer}

Sources:
{sources}"""

NAIVE_PROMPT = """Answer the question using the context below.

Question: {question}

Context:
{sources}"""

FULL_PDF_PROMPT = """You answer a technician's question from the attached manual "{manual_title}".
""" + _SOURCE_RULES.replace("numbered sources below", "attached manual") + """

Question: {question}"""
