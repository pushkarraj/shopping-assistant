"""Token metering: how many tokens one answer put into (and got out of) the LLM.

`metered()` opens a meter for the current run; `UsageCallback`, attached to the chat
model in `build_llm`, adds every LLM call's `usage_metadata` to it. LangChain fires the
callback for every call: planner, grader, answer writer, tool agent, grounding check.

The meter lives in a `ContextVar`. LangGraph copies the context into the threads that
run parallel branches, so all branches of one question add to the same meter, while two
questions measured in different threads never mix.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel

_current: ContextVar["Usage | None"] = ContextVar("usage_meter", default=None)
_lock = threading.Lock()


class Usage(BaseModel):
    """LLM token counts for one answer."""

    llm_calls: int = 0
    input_tokens: int = 0  # context sent to the LLM: prompt, retrieved chunks or the whole PDF
    output_tokens: int = 0

    def cost(self, price_in_per_mtok: float, price_out_per_mtok: float) -> float:
        """Estimated USD at the given list prices."""
        return (self.input_tokens * price_in_per_mtok + self.output_tokens * price_out_per_mtok) / 1e6


@contextmanager
def metered() -> Iterator[Usage]:
    usage = Usage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


class UsageCallback(BaseCallbackHandler):
    """LangChain callback: add each finished LLM call's token counts to the open meter."""

    def on_llm_end(self, response, **kwargs) -> None:
        usage = _current.get()
        if usage is None:  # not measuring
            return
        for gen in (g for batch in response.generations for g in batch):
            meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
            with _lock:  # parallel branches share one meter
                usage.llm_calls += 1
                usage.input_tokens += meta.get("input_tokens", 0)
                usage.output_tokens += meta.get("output_tokens", 0)
