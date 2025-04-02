"""Optional: have an LLM turn the structured report into an executive summary.

The agent's conclusions come from deterministic tools; the LLM only rewrites
them for a reader and is told not to introduce numbers of its own.
Requires `pip install anthropic` and ANTHROPIC_API_KEY.
"""

from __future__ import annotations

from .agent import RCAReport

PROMPT = (
    "You are writing for a busy executive. Summarize the root-cause analysis below in at most four "
    "sentences: what moved, where, why, and since when. Use only numbers that appear in the report. "
    "If the self-checks show the finding explains less than 70% of the change, say so.\n\n"
)


def narrate(report: RCAReport, model: str = "claude-sonnet-5-5", max_tokens: int = 400) -> str:
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("install the 'anthropic' package to use the LLM narrator") from exc
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": PROMPT + report.to_markdown()}],
    )
    return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
