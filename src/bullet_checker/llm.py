"""A small Groq JSON wrapper: JSON mode, Pydantic validation, one corrective retry.

The client is injectable, so tests never call the network.
"""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_client: Any = None
last_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}


class LLMError(RuntimeError):
    pass


def get_client() -> Any:
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from groq import Groq

        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY is not set (copy .env.example to .env and add it).")
        _client = Groq(api_key=key, timeout=60, max_retries=3)
    return _client


def set_client(client: Any) -> None:
    global _client
    _client = client


def model_name() -> str:
    return os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"


def _ask(system: str, user: str, temperature: float) -> str:
    kwargs: dict[str, Any] = {
        "model": model_name(),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
    }
    if kwargs["model"].startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    try:
        reply = get_client().chat.completions.create(**kwargs)
    except Exception as exc:
        raise LLMError(f"Groq request failed: {exc}") from exc
    usage = getattr(reply, "usage", None)
    last_usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
    last_usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
    return (reply.choices[0].message.content or "").strip()


def reset_usage() -> None:
    last_usage["prompt_tokens"] = 0
    last_usage["completion_tokens"] = 0


def generate_json(system: str, user: str, schema: type[T], temperature: float = 0.7) -> T:
    raw = _ask(system, user, temperature)
    try:
        return schema.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as exc:
        retry = f"Your previous reply could not be used: {exc}\nReturn ONLY one valid JSON object.\n\n{user}"
        raw = _ask(system, retry, temperature)
        try:
            return schema.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as exc2:
            raise LLMError(f"Invalid JSON after one retry: {exc2}") from exc2
