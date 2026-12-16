"""OpenAI-compatible client factory with key rotation.

Works with any provider that speaks the OpenAI chat-completions API, configured by env vars
(on Streamlit Cloud: the app's Secrets):
  LLM_API_KEY             first key (required to enable LLM features)
  LLM_API_KEY_2 ... _9    more keys, tried in order when one runs out of quota
  LLM_API_KEYS            alternatively, several keys separated by commas
  LLM_BASE_URL            optional; e.g. Gemini's or Groq's OpenAI-compatible endpoint
  LLM_MODEL               text/agent model, default gpt-4o-mini
  LLM_VISION_MODEL        vision model for real frames, defaults to LLM_MODEL
  LLM_FALLBACK_MODELS     optional, comma-separated: tried when every key is out of quota on a model
Without a key, every LLM feature falls back to a deterministic path, so the app never breaks.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Callable

RETRY_AFTER_S = 3600          # a key that hit its quota is skipped for an hour
QUOTA_STATUS = {429}          # rate limit / quota exhausted: try the next key
DEAD_STATUS = {401, 403}      # bad or disabled key: never try it again in this process

# Module-level so it survives Streamlit reruns: (key index, model) -> time it may be retried.
_cooldown: dict[tuple[int, str], float] = {}
_dead: set[int] = set()


def api_keys() -> list[str]:
    keys = [k.strip() for k in os.getenv("LLM_API_KEYS", "").replace("\n", ",").split(",")]
    keys += [os.getenv("LLM_API_KEY", "")] + [os.getenv(f"LLM_API_KEY_{n}", "") for n in range(2, 10)]
    keys += [os.getenv("OPENAI_API_KEY", "")]
    return list(dict.fromkeys(k.strip() for k in keys if k and k.strip()))


def fallback_models() -> list[str]:
    return [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]


def _status(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None and getattr(exc, "response", None) is not None:
        code = getattr(exc.response, "status_code", None)
    return code


class RotatingClient:
    """Looks like an OpenAI client (client.chat.completions.create) but spreads calls over several keys.

    On a quota error (429) the key is parked for an hour and the next key is tried; on 401/403 the key
    is dropped. If every key is out on the requested model, LLM_FALLBACK_MODELS are tried the same way.
    Any other error is raised at once, so callers keep their own offline fallbacks.
    """

    def __init__(self, keys: list[str], make_client: Callable[[str], object], models: list[str] | None = None):
        self._keys = keys
        self._make = make_client
        self._clients: dict[int, object] = {}
        self._fallbacks = models or []
        self.last_used: tuple[int, str] | None = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @property
    def key_count(self) -> int:
        return len(self._keys)

    def _client(self, i: int):
        if i not in self._clients:
            self._clients[i] = self._make(self._keys[i])
        return self._clients[i]

    def _create(self, **kwargs):
        last_exc: Exception | None = None
        for model in dict.fromkeys([kwargs.get("model")] + self._fallbacks):
            for i in range(len(self._keys)):
                if i in _dead or _cooldown.get((i, model), 0) > time.time():
                    continue
                try:
                    resp = self._client(i).chat.completions.create(**{**kwargs, "model": model})
                except Exception as exc:  # noqa: BLE001 - classify, then rotate or re-raise
                    code = _status(exc)
                    if code in QUOTA_STATUS:
                        _cooldown[(i, model)] = time.time() + RETRY_AFTER_S
                    elif code in DEAD_STATUS:
                        _dead.add(i)
                    else:
                        raise
                    last_exc = exc
                    continue
                self.last_used = (i, model)
                return resp
        raise last_exc or RuntimeError("Every API key is out of quota; using the offline path.")


def get_client():
    keys = api_keys()
    if not keys:
        return None
    from openai import OpenAI

    base_url = os.getenv("LLM_BASE_URL") or None
    return RotatingClient(keys, lambda k: OpenAI(api_key=k, base_url=base_url, max_retries=0),
                          fallback_models())


def text_model() -> str:
    return os.getenv("LLM_MODEL", "gpt-4o-mini")


def vision_model() -> str:
    return os.getenv("LLM_VISION_MODEL") or text_model()
