"""Chargement et resolution de la configuration SmartSafety AI."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DATASET_SOURCES_PATH = PROJECT_ROOT / "configs" / "dataset_sources.yaml"


class ConfigError(RuntimeError):
    """Configuration absente, illisible ou invalide."""


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML invalide dans {path} : {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Le fichier {path} doit contenir un mapping YAML.")
    return data


@lru_cache(maxsize=None)
def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Charge configs/config.yaml (ou un chemin explicite)."""
    return _load_yaml(Path(path))


@lru_cache(maxsize=None)
def load_dataset_catalog(path: str | Path = DATASET_SOURCES_PATH) -> dict[str, Any]:
    """Charge le catalogue verifie des sources de datasets."""
    return _load_yaml(Path(path))


def resolve_path(relative: str | Path, root: str | Path = PROJECT_ROOT) -> Path:
    """Resout un chemin relatif du projet par rapport a sa racine."""
    candidate = Path(relative)
    return candidate if candidate.is_absolute() else Path(root) / candidate
