from __future__ import annotations

import logging
import os
from pathlib import Path

_LOGGER_REGISTRY: dict[str, logging.Logger] = {}
_FILE_HANDLER: logging.FileHandler | None = None


def _build_formatter() -> logging.Formatter:
    return logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def configure_file_logging(logfile: str | Path, level_name: str | None = None) -> Path:
    global _FILE_HANDLER
    logfile_path = Path(logfile)
    logfile_path.parent.mkdir(parents=True, exist_ok=True)

    level_raw = (level_name or os.getenv("PA_LOG_LEVEL", "INFO")).upper()
    level = getattr(logging, level_raw, logging.INFO)
    formatter = _build_formatter()

    old_handler = _FILE_HANDLER
    if old_handler is not None:
        for logger in _LOGGER_REGISTRY.values():
            if old_handler in logger.handlers:
                logger.removeHandler(old_handler)
        try:
            old_handler.close()
        except Exception:  # noqa: BLE001
            pass

    file_handler = logging.FileHandler(logfile_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    _FILE_HANDLER = file_handler

    for logger in _LOGGER_REGISTRY.values():
        logger.addHandler(file_handler)
        logger.setLevel(level)
    return logfile_path


def get_logger(name: str) -> logging.Logger:
    existing = _LOGGER_REGISTRY.get(name)
    if existing is not None:
        return existing

    logger = logging.getLogger(name)
    if logger.handlers:
        _LOGGER_REGISTRY[name] = logger
        return logger

    level_name = os.getenv("PA_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    handler = logging.StreamHandler()
    handler.setLevel(level)
    formatter = _build_formatter()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    if _FILE_HANDLER is not None:
        logger.addHandler(_FILE_HANDLER)

    logger.propagate = False
    _LOGGER_REGISTRY[name] = logger

    logfile = os.getenv("PA_LOG_FILE", "").strip()
    if logfile and _FILE_HANDLER is None:
        configure_file_logging(logfile, level_name=level_name)
    return logger
