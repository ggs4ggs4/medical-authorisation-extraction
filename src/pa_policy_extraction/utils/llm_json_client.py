from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

import requests

from pa_policy_extraction.utils.secrets import resolve_model_provider

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
_GEMINI_CLIENT_LOCAL = threading.local()
_REQUEST_DELAY_LOCK = threading.Lock()
_LAST_REQUEST_TS_BY_KEY: dict[str, float] = {}


def call_llm_json(
    *,
    model_name: str,
    api_key: str,
    prompt: str,
    schema: dict[str, Any],
    temperature: float = 0.0,
    timeout_s: int = 120,
    min_delay_seconds: float = 0.0,
    provider_override: str = "",
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    provider, resolved_model = resolve_model_provider(
        model_name,
        provider_override=provider_override,
    )
    waited_ms = _apply_min_delay(
        key=f"{provider}:{resolved_model}",
        min_delay_seconds=float(min_delay_seconds),
    )
    if provider == "groq":
        out = _call_groq_json(
            model_name=resolved_model,
            api_key=api_key,
            prompt=prompt,
            schema=schema,
            temperature=temperature,
            timeout_s=timeout_s,
        )
    elif provider == "aws":
        out = _call_aws_bedrock_json(
            model_name=resolved_model,
            prompt=prompt,
            schema=schema,
            temperature=temperature,
            timeout_s=timeout_s,
        )
    else:
        out = _call_gemini_json(
            model_name=resolved_model,
            api_key=api_key,
            prompt=prompt,
            schema=schema,
            temperature=temperature,
        )
    if out is None:
        return None
    payload, meta = out
    meta = dict(meta)
    meta["request_delay_ms"] = waited_ms
    return payload, meta


def _apply_min_delay(*, key: str, min_delay_seconds: float) -> int:
    delay_s = max(0.0, float(min_delay_seconds))
    if delay_s <= 0.0:
        return 0
    with _REQUEST_DELAY_LOCK:
        now = time.monotonic()
        last = _LAST_REQUEST_TS_BY_KEY.get(key)
        wait_s = 0.0
        if last is not None:
            wait_s = max(0.0, delay_s - (now - last))
        if wait_s > 0.0:
            time.sleep(wait_s)
        _LAST_REQUEST_TS_BY_KEY[key] = time.monotonic()
    return int(round(wait_s * 1000))


def _call_gemini_json(
    *,
    model_name: str,
    api_key: str,
    prompt: str,
    schema: dict[str, Any],
    temperature: float,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        from google import genai
        from google.genai import types
    except Exception:  # noqa: BLE001
        return None

    def _get_client() -> Any:
        cached = getattr(_GEMINI_CLIENT_LOCAL, "client", None)
        cached_key = getattr(_GEMINI_CLIENT_LOCAL, "api_key", None)
        if cached is None or cached_key != api_key:
            cached = genai.Client(api_key=api_key)
            setattr(_GEMINI_CLIENT_LOCAL, "client", cached)
            setattr(_GEMINI_CLIENT_LOCAL, "api_key", api_key)
        return cached

    started = time.perf_counter()
    try:
        response = _get_client().models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=schema,
                temperature=float(temperature),
            ),
        )
    except RuntimeError as exc:  # noqa: PERF203
        if "client has been closed" not in str(exc).lower():
            raise
        setattr(_GEMINI_CLIENT_LOCAL, "client", genai.Client(api_key=api_key))
        setattr(_GEMINI_CLIENT_LOCAL, "api_key", api_key)
        response = _get_client().models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=schema,
                temperature=float(temperature),
            ),
        )
    latency_ms = int((time.perf_counter() - started) * 1000)
    candidate_count = len(getattr(response, "candidates", []) or [])

    payload: dict[str, Any] | None = None
    parse_mode = "none"
    raw_text = ""
    if hasattr(response, "parsed") and isinstance(getattr(response, "parsed"), dict):
        payload = getattr(response, "parsed")
        parse_mode = "parsed_attr"
    else:
        raw_text = str(getattr(response, "text", "") or "")
        if raw_text.strip():
            payload = parse_json_loose(raw_text)
            parse_mode = "text_json"

    if payload is None:
        return None

    meta = {
        "candidate_count": candidate_count,
        "usage_metadata": safe_model_dump(getattr(response, "usage_metadata", None)),
        "latency_ms": latency_ms,
        "parse_mode": parse_mode,
        "prompt_chars": len(prompt),
        "response_text_chars": len(raw_text),
        "provider": "gemini",
    }
    return payload, meta


def _call_groq_json(
    *,
    model_name: str,
    api_key: str,
    prompt: str,
    schema: dict[str, Any],
    temperature: float,
    timeout_s: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    schema_contract = (
        "Return only a valid JSON object that follows this JSON Schema. "
        "Do not include markdown or any surrounding text.\n"
        f"JSON Schema:\n{json.dumps(schema, ensure_ascii=True)}"
    )
    full_prompt = f"{prompt}\n\n{schema_contract}"
    body = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise extraction engine. Respond with JSON only.",
            },
            {"role": "user", "content": full_prompt},
        ],
        "temperature": float(temperature),
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    started = time.perf_counter()
    resp = requests.post(
        GROQ_CHAT_COMPLETIONS_URL,
        headers=headers,
        json=body,
        timeout=timeout_s,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    resp.raise_for_status()
    payload = resp.json()
    choices = payload.get("choices", [])
    message = choices[0].get("message", {}) if isinstance(choices, list) and choices else {}
    content = message.get("content", "")
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                text_parts.append(str(part.get("text", "")))
            else:
                text_parts.append(str(part))
        raw_text = "\n".join([p for p in text_parts if p]).strip()
    else:
        raw_text = str(content or "").strip()

    parsed = parse_json_loose(raw_text)
    if not isinstance(parsed, dict):
        return None

    meta = {
        "candidate_count": len(choices) if isinstance(choices, list) else 0,
        "usage_metadata": payload.get("usage", {}),
        "latency_ms": latency_ms,
        "parse_mode": "text_json",
        "prompt_chars": len(full_prompt),
        "response_text_chars": len(raw_text),
        "provider": "groq",
    }
    return parsed, meta


def _call_aws_bedrock_json(
    *,
    model_name: str,
    prompt: str,
    schema: dict[str, Any],
    temperature: float,
    timeout_s: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        import boto3
        from botocore.config import Config as BotoConfig
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "AWS Bedrock client unavailable: install boto3 in the active environment."
        ) from exc

    region = (
        os.getenv("AWS_BEDROCK_REGION", "").strip()
        or os.getenv("AWS_REGION", "").strip()
        or os.getenv("AWS_DEFAULT_REGION", "").strip()
        or "us-east-1"
    )

    schema_contract = (
        "Return only a valid JSON object that follows this JSON Schema. "
        "Do not include markdown or any surrounding text.\n"
        f"JSON Schema:\n{json.dumps(schema, ensure_ascii=True)}"
    )
    full_prompt = f"{prompt}\n\n{schema_contract}"

    client = boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=BotoConfig(
            read_timeout=max(30, int(timeout_s)),
            connect_timeout=min(20, max(5, int(timeout_s / 4))),
            retries={"max_attempts": 2, "mode": "standard"},
        ),
    )

    started = time.perf_counter()
    response = client.converse(
        modelId=model_name,
        system=[{"text": "You are a precise extraction engine. Respond with JSON only."}],
        messages=[
            {
                "role": "user",
                "content": [{"text": full_prompt}],
            }
        ],
        inferenceConfig={
            "temperature": float(temperature),
            "maxTokens": 2048,
        },
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    output = response.get("output", {}) if isinstance(response, dict) else {}
    message = output.get("message", {}) if isinstance(output, dict) else {}
    content = message.get("content", []) if isinstance(message, dict) else []
    raw_text = ""
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                text_parts.append(str(part.get("text", "")))
            else:
                text_parts.append(str(part))
        raw_text = "\n".join([p for p in text_parts if p]).strip()
    elif isinstance(content, str):
        raw_text = content.strip()

    parsed = parse_json_loose(raw_text)
    if not isinstance(parsed, dict):
        return None

    usage = response.get("usage", {}) if isinstance(response, dict) else {}
    meta = {
        "candidate_count": 1,
        "usage_metadata": usage,
        "latency_ms": latency_ms,
        "parse_mode": "text_json",
        "prompt_chars": len(full_prompt),
        "response_text_chars": len(raw_text),
        "provider": "aws",
        "region": region,
        "bedrock_model_id": model_name,
    }
    return parsed, meta


def parse_json_loose(text: str) -> dict[str, Any] | None:
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        return None


def safe_model_dump(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:  # noqa: BLE001
            return str(obj)
    return obj
