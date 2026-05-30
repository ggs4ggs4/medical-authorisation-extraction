from __future__ import annotations

import os
from typing import Final

ENV_CANDIDATES: Final[tuple[str, ...]] = ("GOOGLE_API_KEY", "GEMINI_API_KEY")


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
