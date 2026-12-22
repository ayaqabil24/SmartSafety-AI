"""Verification de l'environnement Python et des bibliotheques installees."""

from __future__ import annotations

import importlib.metadata as metadata
import re
import sys
from pathlib import Path

import pytest

PIN_RE = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s#;]+)")


def _pins(project_root: Path) -> list[tuple[str, str]]:
    pins = []
    for line in (project_root / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = PIN_RE.match(line.strip())
        if match:
            pins.append((match.group(1), match.group(2)))
    return pins


def test_python_is_311() -> None:
    assert sys.version_info[:2] == (3, 11), f"Python 3.11 attendu, recu {sys.version}"


def test_running_inside_project_venv(project_root: Path) -> None:
    assert sys.prefix != sys.base_prefix, "Le venv du projet doit etre actif"
    assert Path(sys.prefix).resolve() == (project_root / ".venv").resolve()


def test_requirements_are_pinned(project_root: Path) -> None:
    pins = _pins(project_root)
    names = {name.lower() for name, _ in pins}
    assert len(pins) >= 15
    for required in ("torch", "torchvision", "ultralytics", "opencv-python", "fastapi", "streamlit", "pytest"):
        assert required in names, f"Dependance non epinglee : {required}"


def test_installed_versions_match_requirements(project_root: Path) -> None:
    mismatches = []
    for name, expected in _pins(project_root):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            mismatches.append(f"{name}: absent")
            continue
        if installed != expected and not installed.startswith(expected + "+"):
            mismatches.append(f"{name}: attendu {expected}, installe {installed}")
    assert not mismatches, "Ecarts requirements.txt / environnement : " + "; ".join(mismatches)


@pytest.mark.slow
def test_torch_is_cpu_build() -> None:
    import torch

    assert "+cpu" in torch.__version__ or not torch.cuda.is_available()
    assert torch.cuda.is_available() is False
    x = torch.zeros((1, 3, 416, 416))
    assert tuple(x.shape) == (1, 3, 416, 416)


def test_opencv_available_and_resizes_to_416() -> None:
    import cv2
    import numpy as np

    assert cv2.__version__.startswith("4.")
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    resized = cv2.resize(image, (416, 416))
    assert resized.shape == (416, 416, 3)


@pytest.mark.slow
def test_ultralytics_importable() -> None:
    import ultralytics

    assert ultralytics.__version__.split(".")[0] == "8"


def test_web_and_data_stack_importable() -> None:
    import fastapi
    import pandas
    import plotly
    import psutil
    import streamlit
    import yaml

    assert fastapi.__version__ and streamlit.__version__ and pandas.__version__
    assert plotly.__version__ and psutil.__version__ and yaml.__version__
