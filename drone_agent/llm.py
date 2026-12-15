"""OpenAI-compatible client factory.

Works with any provider that speaks the OpenAI chat-completions API by setting env vars:
  LLM_API_KEY       (required to enable LLM features)
  LLM_BASE_URL      (optional; e.g. Gemini's or Groq's OpenAI-compatible endpoint)
  LLM_MODEL         (text/agent model, default gpt-4o-mini)
  LLM_VISION_MODEL  (vision model for real frames, defaults to LLM_MODEL)
Without a key, every LLM feature falls back to a deterministic path, so the app never breaks.
"""
from __future__ import annotations

import os


def get_client():
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    from openai import OpenAI

    return OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)


def text_model() -> str:
    return os.getenv("LLM_MODEL", "gpt-4o-mini")


def vision_model() -> str:
    return os.getenv("LLM_VISION_MODEL") or text_model()
