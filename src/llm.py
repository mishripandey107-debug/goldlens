"""Thin LLM wrapper. Swap providers with LLM_PROVIDER in .env."""
from __future__ import annotations

import os

from . import config


def generate(system: str, messages: list[dict]) -> str:
    """messages: [{'role': 'user'|'assistant', 'content': str}, ...]"""
    provider = config.LLM_PROVIDER

    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        resp = client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=config.MAX_TOKENS,
            system=system,
            messages=messages,
        )
        return "".join(b.text for b in resp.content if b.type == "text")

    if provider == "openai_compatible":
        from openai import OpenAI
        client = OpenAI(base_url=config.OPENAI_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", "none"), max_retries=5, timeout=60)
        resp = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            max_tokens=config.MAX_TOKENS,
            messages=[{"role": "system", "content": system}, *messages],
        )
        return resp.choices[0].message.content

    raise RuntimeError("No LLM configured")
