"""DeepSeek API wrapper using the OpenAI-compatible SDK."""

from __future__ import annotations

import json
import time
from typing import Any

from openai import OpenAI

from .config import load_settings, validate_thinking_mode


def call_llm_json(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 800,
    thinking: str = "disabled",
    retries: int = 3,
) -> dict[str, Any]:
    """Call DeepSeek and parse a JSON object response without exposing secrets."""
    validate_thinking_mode(thinking)
    settings = load_settings(require_api_key=True)
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=settings.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                stream=False,
                extra_body={"thinking": {"type": thinking}},
            )
            content = response.choices[0].message.content
            if not content:
                if attempt < retries - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                return {"ok": False, "raw": "", "parsed": None, "error": "Empty response content."}

            try:
                parsed = json.loads(content)
                return {"ok": True, "raw": content, "parsed": parsed, "error": None}
            except Exception as exc:
                return {"ok": False, "raw": content, "parsed": None, "error": f"JSON parse error: {exc}"}
        except Exception as exc:
            if attempt == retries - 1:
                return {"ok": False, "raw": "", "parsed": None, "error": f"API call failed: {exc}"}
            time.sleep(0.5 * (attempt + 1))

    return {"ok": False, "raw": "", "parsed": None, "error": "Unexpected API retry exhaustion."}

