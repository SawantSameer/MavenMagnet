"""One function to call any supported LLM provider, with response caching and retries.

Groq, Gemini and OpenRouter all offer an OpenAI-compatible API, so the `openai` package
talks to all three; switching provider only changes the base URL and the API key.
"""
import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import (OpenAI, AuthenticationError, BadRequestError,
                    NotFoundError, PermissionDeniedError)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "llm"
load_dotenv(ROOT / ".env")

PROVIDERS = {
    #  name          base URL                                                    env var with the key
    "groq":       ("https://api.groq.com/openai/v1",                          "GROQ_API_KEY"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1",                            "OPENROUTER_API_KEY"),
}

# Errors that retrying will not fix (bad key, wrong model name, malformed request).
_FATAL = (AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError)

_clients = {}


def _client(provider):
    if provider not in _clients:
        base_url, key_name = PROVIDERS[provider]
        key = os.getenv(key_name)
        if not key:
            raise RuntimeError(f"{key_name} is not set. Add it to {ROOT / '.env'}")
        _clients[provider] = OpenAI(base_url=base_url, api_key=key)
    return _clients[provider]


def call_llm(messages, model, provider="groq", temperature=0.0, json_mode=True, max_retries=6):
    """Send chat messages, return the reply text.
    Identical requests are answered from cache/llm/ so re-running a notebook costs no API calls."""
    request = {"provider": provider, "model": model, "messages": messages,
               "temperature": temperature, "json_mode": json_mode}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())["response"]

    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(max_retries):
        try:
            reply = _client(provider).chat.completions.create(**kwargs)
            text = reply.choices[0].message.content or ""
            break
        except _FATAL:
            raise
        except Exception as e:                  # rate limit, timeout, server error -> wait and retry
            if attempt == max_retries - 1:
                raise
            wait = min(60, 2 ** (attempt + 1))
            print(f"  {type(e).__name__}: retrying in {wait}s")
            time.sleep(wait)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**request, "response": text}, ensure_ascii=False, indent=1))
    return text
