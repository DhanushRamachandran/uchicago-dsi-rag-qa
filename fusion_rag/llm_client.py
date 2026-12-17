"""
llm_client.py — Thin wrapper around Anthropic / OpenAI so the rest of
the codebase stays provider-agnostic.
"""

from __future__ import annotations
import logging
from tenacity import retry, stop_after_attempt, wait_exponential

import config

log = logging.getLogger(__name__)

def _anthropic_call(system: str, user: str, max_tokens: int = 1024) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_KEY)
    msg = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text.strip()


def _openai_call(system: str, user: str, max_tokens: int = 1024) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=config.OPENAI_KEY)
    resp = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content.strip()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def llm_call(system: str, user: str, max_tokens: int = 1024) -> str:
    """Route to the configured LLM provider with automatic retry."""
    if config.LLM_PROVIDER == "anthropic":
        return _anthropic_call(system, user, max_tokens)
    elif config.LLM_PROVIDER == "openai":
        return _openai_call(system, user, max_tokens)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER!r}")