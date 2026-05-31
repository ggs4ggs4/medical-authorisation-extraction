from __future__ import annotations

import os
from typing import Final

ENV_CANDIDATES: Final[tuple[str, ...]] = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
GROQ_ENV_CANDIDATES: Final[tuple[str, ...]] = ("GROQ_API_KEY",)
GROQ_ALLOWED_MODELS: Final[tuple[str, ...]] = (
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
)
GROQ_ALLOWED_MODELS_LOWER: Final[set[str]] = {m.lower() for m in GROQ_ALLOWED_MODELS}
AWS_BEDROCK_LLAMAS: Final[dict[str, str]] = {
    "llama-3.1-8b-instant": "us.meta.llama3-1-8b-instruct-v1:0",
    "llama-3.3-70b-versatile": "us.meta.llama3-3-70b-instruct-v1:0",
}
AWS_BEDROCK_LLAMAS_LOWER: Final[dict[str, str]] = {
    key.lower(): value for key, value in AWS_BEDROCK_LLAMAS.items()
}
BEDROCK_GEO_PREFIXES: Final[set[str]] = {"us", "eu", "apac", "global"}


def resolve_google_api_key() -> tuple[str, str]:
    for key_name in ENV_CANDIDATES:
        key = os.getenv(key_name, "").strip()
        if key:
            return key, f"process_env:{key_name}"

    if os.name == "nt":
        win_key = _resolve_google_api_key_windows()
        if win_key:
            return win_key

    return "", ""


def resolve_groq_api_key() -> tuple[str, str]:
    for key_name in GROQ_ENV_CANDIDATES:
        key = os.getenv(key_name, "").strip()
        if key:
            return key, f"process_env:{key_name}"

    if os.name == "nt":
        win_key = _resolve_groq_api_key_windows()
        if win_key:
            return win_key

    return "", ""


def resolve_aws_auth_hint() -> tuple[str, str]:
    profile = os.getenv("AWS_PROFILE", "").strip()
    if profile:
        return "__aws_auth__", "process_env:AWS_PROFILE"

    access_key = os.getenv("AWS_ACCESS_KEY_ID", "").strip()
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
    if access_key and secret_key:
        return "__aws_auth__", "process_env:AWS_ACCESS_KEY_ID"

    return "__aws_auth__", "aws_default_credentials_chain"


def resolve_llm_api_key(
    model_name: str,
    provider_override: str = "",
) -> tuple[str, str]:
    provider, _ = resolve_model_provider(model_name, provider_override=provider_override)
    if provider == "groq":
        return resolve_groq_api_key()
    if provider == "aws":
        return resolve_aws_auth_hint()
    return resolve_google_api_key()


def resolve_model_provider(
    model_name: str,
    provider_override: str = "",
) -> tuple[str, str]:
    raw = str(model_name or "").strip()
    provider = _normalize_provider(provider_override)
    if not raw:
        if provider == "aws":
            return "aws", _map_llama_to_bedrock_model_id("llama-3.3-70b-versatile")
        return "groq", "llama-3.3-70b-versatile"

    lowered = raw.lower()
    if lowered.startswith("groq/"):
        return "groq", raw.split("/", 1)[1].strip()
    if lowered.startswith("gemini/"):
        return "gemini", raw.split("/", 1)[1].strip()
    if lowered.startswith("aws/"):
        model = raw.split("/", 1)[1].strip()
        return "aws", _map_llama_to_bedrock_model_id(model)
    if lowered.startswith("bedrock/"):
        model = raw.split("/", 1)[1].strip()
        return "aws", _map_llama_to_bedrock_model_id(model)

    if lowered in GROQ_ALLOWED_MODELS_LOWER:
        for allowed in GROQ_ALLOWED_MODELS:
            if lowered == allowed.lower():
                if provider == "aws":
                    return "aws", _map_llama_to_bedrock_model_id(allowed)
                return "groq", allowed
    if lowered.startswith("llama"):
        if provider == "aws":
            return "aws", _map_llama_to_bedrock_model_id(raw)
        return "groq", raw

    if _looks_like_bedrock_model_id(raw):
        return "aws", raw

    if provider == "aws":
        return "aws", _map_llama_to_bedrock_model_id(raw)
    return "groq", raw


def validate_llm_model_selection(
    model_name: str,
    provider_override: str = "",
) -> tuple[bool, str]:
    provider, resolved_model = resolve_model_provider(
        model_name,
        provider_override=provider_override,
    )
    if provider == "groq":
        if resolved_model in GROQ_ALLOWED_MODELS:
            return True, ""
        allowed = ", ".join(GROQ_ALLOWED_MODELS)
        return False, f"Unsupported Groq model '{resolved_model}'. Allowed: {allowed}"
    if provider == "aws":
        if not str(resolved_model).strip():
            return False, "AWS Bedrock model id is empty."
        return True, ""
    return True, ""


def _normalize_provider(raw_value: str) -> str:
    raw = str(raw_value or "").strip().lower()
    if raw in {"grok", "groq"}:
        return "groq"
    if raw in {"aws", "bedrock"}:
        return "aws"
    if raw in {"gemini", "google"}:
        return "gemini"
    return ""


def _looks_like_bedrock_model_id(model_name: str) -> bool:
    lowered = str(model_name or "").strip().lower()
    if lowered.startswith("arn:aws:bedrock:"):
        return True
    if lowered.startswith("meta.llama"):
        return True
    for prefix in BEDROCK_GEO_PREFIXES:
        if lowered.startswith(f"{prefix}.meta.llama"):
            return True
    return False


def _map_llama_to_bedrock_model_id(model_name: str) -> str:
    raw = str(model_name or "").strip()
    if not raw:
        return raw
    lowered = raw.lower()
    if lowered in AWS_BEDROCK_LLAMAS_LOWER:
        return AWS_BEDROCK_LLAMAS_LOWER[lowered]
    for prefix in BEDROCK_GEO_PREFIXES:
        if lowered.startswith(f"{prefix}.meta.llama"):
            return raw
    if lowered.startswith("meta.llama"):
        profile_prefix = _resolve_bedrock_profile_prefix()
        return f"{profile_prefix}.{raw}"
    if _looks_like_bedrock_model_id(raw):
        return raw
    return raw


def _resolve_bedrock_profile_prefix() -> str:
    raw = str(os.getenv("AWS_BEDROCK_LLAMA_PROFILE_PREFIX", "us") or "").strip().lower()
    if raw in BEDROCK_GEO_PREFIXES:
        return raw
    return "us"


def _resolve_google_api_key_windows() -> tuple[str, str]:
    try:
        import winreg
    except Exception:  # noqa: BLE001
        return "", ""

    registry_paths = (
        (winreg.HKEY_CURRENT_USER, r"Environment", "windows_registry_user"),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            "windows_registry_machine",
        ),
    )

    for hive, path, source in registry_paths:
        for key_name in ENV_CANDIDATES:
            value = _read_registry_string(hive=hive, path=path, name=key_name, winreg_mod=winreg)
            if value:
                return value, f"{source}:{key_name}"
    return "", ""


def _resolve_groq_api_key_windows() -> tuple[str, str]:
    try:
        import winreg
    except Exception:  # noqa: BLE001
        return "", ""

    registry_paths = (
        (winreg.HKEY_CURRENT_USER, r"Environment", "windows_registry_user"),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            "windows_registry_machine",
        ),
    )

    for hive, path, source in registry_paths:
        for key_name in GROQ_ENV_CANDIDATES:
            value = _read_registry_string(hive=hive, path=path, name=key_name, winreg_mod=winreg)
            if value:
                return value, f"{source}:{key_name}"
    return "", ""


def _read_registry_string(hive: object, path: str, name: str, winreg_mod: object) -> str:
    try:
        with winreg_mod.OpenKey(hive, path) as handle:
            raw, kind = winreg_mod.QueryValueEx(handle, name)
        if kind in {
            getattr(winreg_mod, "REG_SZ", None),
            getattr(winreg_mod, "REG_EXPAND_SZ", None),
        }:
            return str(raw).strip()
        return str(raw).strip() if raw is not None else ""
    except Exception:  # noqa: BLE001
        return ""
