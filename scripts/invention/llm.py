"""Minimal OpenAI-compatible LLM client.

Configure with standard environment variables:
    LLM_API_KEY (or OPENAI_API_KEY), LLM_BASE_URL, LLM_MODEL
No key value is ever printed.
"""
from __future__ import annotations

import os
import time

import requests

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def get_api_key() -> str:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY (or OPENAI_API_KEY) to use LLM features")
    return key


def chat(messages: list[dict], *, model: str = MODEL, temperature: float = 0.0,
         max_tokens: int = 60000, timeout: int = 400,
         reasoning_effort: str = "high", retries: int = 4) -> str:
    last: Exception | None = None
    resp = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {get_api_key()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    **({"reasoning_effort": reasoning_effort}
                       if os.environ.get("LLM_REASONING_EFFORT") else {}),
                },
                timeout=timeout,
            )
            break
        except (requests.ConnectionError, requests.Timeout) as exc:
            last = exc
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    if resp is None:
        raise RuntimeError(f"LLM request failed after {retries} attempts: {last}")
    if resp.status_code != 200:
        raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:600]}")
    msg = resp.json()["choices"][0]["message"]
    content = msg.get("content")
    if content is None:
        reasoning = msg.get("reasoning") or ""
        if isinstance(reasoning, list):
            reasoning = "".join(x.get("text", "") for x in reasoning)
        content = reasoning
    return content or ""


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "只回复两个字：可用"}], max_tokens=16))
