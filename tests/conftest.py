"""Fixtures partagees pour la suite de tests SmartSafety AI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for extra in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if extra not in sys.path:
        sys.path.insert(0, extra)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config() -> dict:
    from src.config import load_config

    return load_config(PROJECT_ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def dataset_catalog() -> dict:
    from src.config import load_dataset_catalog

    return load_dataset_catalog(PROJECT_ROOT / "configs" / "dataset_sources.yaml")
