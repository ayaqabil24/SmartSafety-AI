#!/usr/bin/env python3
"""Diagnostic automatise de l'environnement SmartSafety AI.

Collecte les informations materielles et logicielles (OS, CPU, RAM, disque, GPU,
Python, Git, paquets), verifie la structure du projet et l'etat des dossiers de
donnees, puis ecrit un rapport JSON.

Usage :
    .venv\\Scripts\\python.exe scripts\\diagnose.py
    .venv\\Scripts\\python.exe scripts\\diagnose.py --no-torch --output artifacts\\diagnostics\\diag.json
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_DIRECTORIES = (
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
)

EXPECTED_FILES = (
    "requirements.txt",
    ".gitignore",
    "README.md",
    "configs/config.yaml",
    "configs/dataset_sources.yaml",
    "scripts/diagnose.py",
    "pytest.ini",
)

TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "ultralytics",
    "opencv-python",
    "numpy",
    "Pillow",
    "pandas",
    "streamlit",
    "plotly",
    "fastapi",
    "uvicorn",
    "pydantic",
    "python-multipart",
    "PyYAML",
    "requests",
    "psutil",
    "pytest",
)


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 10) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return proc.returncode, (proc.stdout or proc.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def git_info(root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": shutil.which("git") is not None,
        "version": None,
        "is_repository": (root / ".git").exists(),
        "branch": None,
        "last_commit": None,
    }
    if info["installed"]:
        code, out = _run(["git", "--version"])
        info["version"] = out if code == 0 else None
    if info["is_repository"]:
        code, out = _run(["git", "branch", "--show-current"], cwd=root)
        info["branch"] = out if code == 0 and out else None
        code, out = _run(["git", "rev-parse", "--short", "HEAD"], cwd=root)
        info["last_commit"] = out if code == 0 else None
    return info


def collect_system_info(root: Path, include_torch: bool = True) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk_anchor = Path(root).anchor or os.path.abspath(os.sep)
    disk = psutil.disk_usage(disk_anchor)
    cpu_freq = psutil.cpu_freq()

    gpu: dict[str, Any] = {
        "nvidia_gpu_detected": False,
        "nvidia_devices": [],
        "cuda_available": None,
        "torch_device": "cpu",
    }
    if shutil.which("nvidia-smi"):
        code, out = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=5)
        if code == 0 and out:
            gpu["nvidia_gpu_detected"] = True
            gpu["nvidia_devices"] = [line.strip() for line in out.splitlines() if line.strip()]

    if include_torch:
        try:
            import torch

            torch.set_num_threads(min(2, os.cpu_count() or 1))
            cuda = bool(torch.cuda.is_available())
            gpu["cuda_available"] = cuda
            gpu["torch_device"] = "cuda" if cuda else "cpu"
            gpu["torch_build"] = torch.__version__
        except Exception as exc:  # pragma: no cover - depend de l'environnement
            gpu["torch_error"] = str(exc)

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_default_on_path": shutil.which("python"),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_frequency_mhz": _round(cpu_freq.max) if cpu_freq else None,
        "cpu_usage_percent_snapshot": psutil.cpu_percent(interval=0.5),
        "ram_total_gb": _round(vm.total / 1024**3),
        "ram_available_gb": _round(vm.available / 1024**3),
        "ram_used_percent": vm.percent,
        "disk_path": str(disk_anchor),
        "disk_total_gb": _round(disk.total / 1024**3),
        "disk_used_gb": _round(disk.used / 1024**3),
        "disk_free_gb": _round(disk.free / 1024**3),
        "disk_free_percent": _round(disk.free / disk.total * 100, 1),
        "gpu": gpu,
    }


def collect_python_info(root: Path, include_torch: bool = True) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None

    info: dict[str, Any] = {
        "version": platform.python_version(),
        "version_info": list(sys.version_info[:3]),
        "executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "venv_prefix": sys.prefix,
        "packages": packages,
        "git": git_info(root),
    }

    if include_torch and packages.get("torch"):
        try:
            import torch

            info["torch_cuda_available"] = bool(torch.cuda.is_available())
            info["torch_num_threads"] = int(torch.get_num_threads())
            info["torch_cpu_build"] = "+cpu" in torch.__version__
        except Exception as exc:  # pragma: no cover - depend de l'environnement
            info["torch_error"] = str(exc)

    return info


def check_layout(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = Path(root)
    dirs = {rel: (root / rel).is_dir() for rel in EXPECTED_DIRECTORIES}
    files = {rel: (root / rel).is_file() for rel in EXPECTED_FILES}
    return {
        "directories": dirs,
        "files": files,
        "missing_directories": [k for k, ok in dirs.items() if not ok],
        "missing_files": [k for k, ok in files.items() if not ok],
        "ok": all(dirs.values()) and all(files.values()),
    }


def _dir_stats(base: Path) -> dict[str, Any]:
    if not base.is_dir():
        return {"exists": False, "files": 0, "size_mb": 0.0}
    files = [p for p in base.rglob("*") if p.is_file() and p.name != ".gitkeep"]
    size_mb = sum(p.stat().st_size for p in files) / 1e6
    return {"exists": True, "files": len(files), "size_mb": _round(size_mb, 3)}


def check_data_state(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = Path(root)
    models_dir = root / "models"
    weights = (
        sorted(
            p.name
            for p in models_dir.glob("*")
            if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".onnx", ".engine"} and p.name != ".gitkeep"
        )
        if models_dir.is_dir()
        else []
    )
    raw = _dir_stats(root / "data/raw")
    return {
        "raw": raw,
        "processed": _dir_stats(root / "data/processed"),
        "samples": _dir_stats(root / "data/samples"),
        "model_weights": weights,
        "dataset_downloaded": raw["files"] > 0,
    }


def run_diagnostics(root: Path = PROJECT_ROOT, include_torch: bool = True) -> dict[str, Any]:
    root = Path(root)
    system = collect_system_info(root, include_torch)
    python_info = collect_python_info(root, include_torch)
    layout = check_layout(root)
    data_state = check_data_state(root)

    missing = sorted(name for name, ver in python_info["packages"].items() if ver is None)
    cuda_available = system["gpu"].get("cuda_available")
    checks = {
        "venv_active": python_info["in_virtualenv"],
        "python_311": python_info["version_info"][:2] == [3, 11],
        "all_packages_installed": not missing,
        "layout_complete": layout["ok"],
        "cpu_only_device": (cuda_available is False) if include_torch else None,
        "nvidia_gpu_absent": not system["gpu"]["nvidia_gpu_detected"],
        "git_installed": python_info["git"]["installed"],
    }
    evaluated = [bool(v) for v in checks.values() if v is not None]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(root),
        "system": system,
        "python": python_info,
        "layout": layout,
        "data_state": data_state,
        "checks": checks,
        "missing_packages": missing,
        "ok": all(evaluated),
    }


def _print_summary(report: dict[str, Any]) -> None:
    s = report["system"]
    p = report["python"]
    d = report["data_state"]
    gpu = s["gpu"]
    print("=" * 64)
    print(" SmartSafety AI - Diagnostic de l'environnement (etape 1)")
    print("=" * 64)
    print(f" Date UTC        : {report['generated_at']}")
    print(f" Racine projet   : {report['project_root']}")
    print(f" OS              : {s['os']} {s['os_release']} ({s['architecture']})")
    print(f" CPU             : {s['cpu_physical_cores']} coeurs / {s['cpu_logical_cores']} threads @ {s['cpu_frequency_mhz']} MHz")
    print(f" CPU usage       : {s['cpu_usage_percent_snapshot']} % (instantane)")
    print(f" RAM             : {s['ram_total_gb']} Go total, {s['ram_available_gb']} Go disponibles ({s['ram_used_percent']} % utilises)")
    print(f" Disque {str(s['disk_path']):<8} : {s['disk_free_gb']} Go libres / {s['disk_total_gb']} Go ({s['disk_free_percent']} %)")
    print(f" GPU / CUDA      : nvidia={gpu['nvidia_gpu_detected']} | cuda_disponible={gpu.get('cuda_available')} | device={gpu['torch_device']}")
    print(f" Python          : {p['version']} | venv={p['in_virtualenv']}")
    git = p["git"]
    print(f" Git             : {git['version']} | depot_local={git['is_repository']} | branche={git['branch']} | commit={git['last_commit']}")
    print("-" * 64)
    print(" Paquets :")
    for name, ver in p["packages"].items():
        print(f"   {name:<18} {ver if ver else 'ABSENT'}")
    print("-" * 64)
    print(f" Structure projet: {'OK' if report['layout']['ok'] else 'INCOMPLETE'}")
    if not report["layout"]["ok"]:
        print(f"   manquants     : dirs={report['layout']['missing_directories']} files={report['layout']['missing_files']}")
    print(
        " Donnees locales : "
        f"raw={d['raw']['files']} fichier(s), processed={d['processed']['files']}, "
        f"samples={d['samples']['files']}, poids_modeles={len(d['model_weights'])}"
    )
    checks = ", ".join(f"{k}={v}" for k, v in report["checks"].items())
    print(f" Verifications   : {checks}")
    print(f" Resultat global : {'OK' if report['ok'] else 'ECHEC'}")
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnostic de l'environnement SmartSafety AI")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "diagnostics" / "diagnostic_report.json",
        help="Chemin du rapport JSON a ecrire",
    )
    parser.add_argument(
        "--no-torch",
        action="store_true",
        help="Ne pas importer PyTorch (diagnostic plus leger en RAM)",
    )
    parser.add_argument("--quiet", action="store_true", help="Aucune sortie sauf erreur")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    report = run_diagnostics(PROJECT_ROOT, include_torch=not args.no_torch)

    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if not args.quiet:
        _print_summary(report)
        print(f" Rapport JSON ecrit : {output}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
