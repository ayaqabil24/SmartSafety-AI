"""Verification de la configuration centrale et du catalogue de datasets."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ConfigError, load_config, load_dataset_catalog, resolve_path


def test_project_identity(config: dict) -> None:
    project = config["project"]
    assert project["name"] == "SmartSafety AI"
    assert project["language"] == "fr"
    assert project["step"] == 7


def test_preprocessing_uses_416(config: dict) -> None:
    prep = config["preprocessing"]
    assert prep["image_size"] == 416
    assert prep["channels"] == 3
    assert prep["image_size"] % prep["stride"] == 0


def test_model_is_yolov8nano_on_cpu(config: dict) -> None:
    model = config["model"]
    assert model["name"] == "yolov8n"
    assert model["weights"] == "yolov8n.pt"
    assert model["device"] == "cpu"
    assert model["image_size"] == 416


def test_target_classes(config: dict) -> None:
    assert config["classes"] == ["person", "helmet", "vest"]
    assert set(config["labels_fr"]) == set(config["classes"])
    assert config["labels_fr"]["helmet"] == "Casque"
    assert config["labels_fr"]["vest"] == "Gilet"


def test_configured_paths_exist(project_root: Path, config: dict) -> None:
    for key, relative in config["paths"].items():
        if key == "database":
            continue
        path = resolve_path(relative, project_root)
        assert path.is_dir(), f"Chemin configure absent pour {key} : {relative}"


def test_compliance_flags(config: dict) -> None:
    compliance = config["compliance"]
    assert compliance["helmet_required"] is True
    assert compliance["vest_required"] is True


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "absent.yaml")


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("project: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_empty_yaml_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(empty)


def test_dataset_catalog_structure(dataset_catalog: dict) -> None:
    assert dataset_catalog["verified_on"] == "2026-12-20"
    sources = dataset_catalog["sources"]
    assert len(sources) >= 5
    ids = [s["id"] for s in sources]
    assert len(ids) == len(set(ids)), "Identifiants de sources dupliques"
    for source in sources:
        assert source["id"]
        assert source["url"].startswith("https://")
        assert source["license"]
        assert source["annotation_format"]
        assert isinstance(source["classes"], list) and source["classes"], f"Classes absentes pour {source['id']}"
        assert source["evidence"], f"Preuve de verification absente pour {source['id']}"


def test_catalog_is_offline_copy_compatible(dataset_catalog: dict) -> None:
    reloaded = load_dataset_catalog(Path("configs/dataset_sources.yaml"))
    assert reloaded["assessment"]["suggested_dataset"] == dataset_catalog["assessment"]["suggested_dataset"]


