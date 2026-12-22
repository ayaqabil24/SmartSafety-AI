"""Verification de l'arborescence et des modules du projet."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

REQUIRED_DIRECTORIES = [
    "app",
    "api",
    "src",
    "src/preprocessing",
    "src/features",
    "src/training",
    "src/inference",
    "src/compliance",
    "src/evaluation",
    "data/raw",
    "data/processed",
    "data/samples",
    "models",
    "notebooks",
    "configs",
    "artifacts",
    "reports",
    "tests",
    "scripts",
    "docs",
]

REQUIRED_FILES = [
    "requirements.txt",
    ".gitignore",
    "README.md",
    "pytest.ini",
    "configs/config.yaml",
    "configs/dataset_sources.yaml",
    "scripts/diagnose.py",
    "tests/conftest.py",
]

PACKAGES = [
    "app",
    "api",
    "src",
    "src.config",
    "src.preprocessing",
    "src.features",
    "src.training",
    "src.inference",
    "src.compliance",
    "src.evaluation",
]


@pytest.mark.parametrize("relative", REQUIRED_DIRECTORIES)
def test_required_directory_exists(project_root: Path, relative: str) -> None:
    assert (project_root / relative).is_dir(), f"Dossier manquant : {relative}"


@pytest.mark.parametrize("relative", REQUIRED_FILES)
def test_required_file_exists(project_root: Path, relative: str) -> None:
    path = project_root / relative
    assert path.is_file(), f"Fichier manquant : {relative}"
    assert path.stat().st_size > 0, f"Fichier vide : {relative}"


@pytest.mark.parametrize("module", PACKAGES)
def test_package_importable(module: str) -> None:
    importlib.import_module(module)


def test_pipeline_phases_present(project_root: Path) -> None:
    for phase in ("preprocessing", "features", "training", "inference", "evaluation"):
        init_file = project_root / "src" / phase / "__init__.py"
        assert init_file.is_file() and init_file.stat().st_size > 0
