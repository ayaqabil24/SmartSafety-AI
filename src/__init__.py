"""Coeur applicatif SmartSafety AI : detection EPI et conformite."""

from src.config import (
    CONFIG_PATH,
    DATASET_SOURCES_PATH,
    PROJECT_ROOT,
    ConfigError,
    load_config,
    load_dataset_catalog,
    resolve_path,
)

__version__ = "0.1.0"

__all__ = [
    "CONFIG_PATH",
    "DATASET_SOURCES_PATH",
    "PROJECT_ROOT",
    "ConfigError",
    "load_config",
    "load_dataset_catalog",
    "resolve_path",
    "__version__",
]
