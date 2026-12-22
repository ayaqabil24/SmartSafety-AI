"""Tests du script de diagnostic automatise."""

from __future__ import annotations

import json
from pathlib import Path

import diagnose


def test_run_diagnostics_structure(project_root: Path) -> None:
    report = diagnose.run_diagnostics(project_root, include_torch=False)

    for key in ("generated_at", "project_root", "system", "python", "layout", "data_state", "checks", "ok"):
        assert key in report

    system = report["system"]
    assert system["cpu_logical_cores"] >= 1
    assert system["cpu_physical_cores"] >= 1
    assert system["ram_total_gb"] > 0
    assert system["disk_total_gb"] > 0
    assert system["disk_free_gb"] >= 0
    assert system["gpu"]["torch_device"] == "cpu"

    python_info = report["python"]
    assert python_info["version_info"][:2] == [3, 11]
    assert python_info["in_virtualenv"] is True
    assert python_info["packages"]["ultralytics"] is not None
    assert python_info["packages"]["torch"] is not None


def test_run_diagnostics_checks(project_root: Path) -> None:
    report = diagnose.run_diagnostics(project_root, include_torch=False)
    checks = report["checks"]
    assert checks["venv_active"] is True
    assert checks["python_311"] is True
    assert checks["all_packages_installed"] is True
    assert checks["nvidia_gpu_absent"] is True
    assert checks["git_installed"] is True
    assert report["ok"] is True


def test_layout_and_data_state(project_root: Path) -> None:
    layout = diagnose.check_layout(project_root)
    assert layout["ok"] is True, layout
    state = diagnose.check_data_state(project_root)
    raw = state["raw"]
    assert raw["exists"] is True
    assert state["dataset_downloaded"] == (raw["files"] > 0)


def test_cli_writes_json_report(tmp_path: Path) -> None:
    output = tmp_path / "diag.json"
    code = diagnose.main(["--output", str(output), "--no-torch", "--quiet"])
    assert code == 0
    assert output.is_file()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["project_root"] == str(diagnose.PROJECT_ROOT)


def test_dataset_available_at_step3(project_root: Path) -> None:
    state = diagnose.check_data_state(project_root)
    assert state["dataset_downloaded"]
    assert state["processed"]["files"] >= 260
