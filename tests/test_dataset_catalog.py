"""Verification des sources de datasets et de leur adequation au projet."""

from __future__ import annotations

import pytest


def _source(dataset_catalog: dict, source_id: str) -> dict:
    for source in dataset_catalog["sources"]:
        if source["id"] == source_id:
            return source
    raise AssertionError(f"Source absente du catalogue : {source_id}")


def test_hard_hat_workers_classes_are_verified(dataset_catalog: dict) -> None:
    hhw = _source(dataset_catalog, "hard_hat_workers_roboflow")
    assert hhw["classes"] == ["head", "helmet", "person"]
    assert "vest" not in hhw["classes"]
    assert hhw["missing_for_project"] == ["vest"]
    assert hhw["license"] == "Public Domain (CC0 1.0)"


def test_suggested_dataset_cannot_cover_vest(dataset_catalog: dict) -> None:
    assessment = dataset_catalog["assessment"]
    assert assessment["suggested_dataset"] == "hard_hat_workers_roboflow"
    assert assessment["suggested_dataset_classes"] == ["head", "helmet", "person"]
    assert assessment["covers_person"] is True
    assert assessment["covers_helmet"] is True
    assert assessment["covers_vest"] is False


def test_original_dataverse_source_is_identified(dataset_catalog: dict) -> None:
    original = _source(dataset_catalog, "hardhat_dataverse_original")
    assert "10.7910/DVN/7CBGOS" in original["url"]
    assert original["license"] == "CC0 1.0"
    assert original["size_mb"] == pytest.approx(268.4, abs=0.1)


def test_construction_site_safety_provides_all_three_classes(dataset_catalog: dict) -> None:
    css = _source(dataset_catalog, "construction_site_safety")
    for required in ("Person", "Hardhat", "Safety Vest", "NO-Hardhat", "NO-Safety Vest"):
        assert required in css["classes"], f"Classe attendue absente : {required}"
    assert css["missing_for_project"] == []
    assert "CC BY 4.0" in css["license"]


def test_hardhat_vest_v3_has_no_person_class(dataset_catalog: dict) -> None:
    hv = _source(dataset_catalog, "hardhat_vest_v3")
    assert hv["classes"] == ["Helmet", "Vest", "Head"]
    assert "person" in hv["missing_for_project"]
    assert hv["classes_instances"]["Vest"] == 10024


def test_shwd_semantics_are_documented(dataset_catalog: dict) -> None:
    shwd = _source(dataset_catalog, "shwd")
    assert shwd["classes"] == ["hat", "person"]
    assert "person_entiere" in shwd["missing_for_project"]
    assert "non precisee" in shwd["license"].lower()


def test_sh17_license_is_non_commercial(dataset_catalog: dict) -> None:
    sh17 = _source(dataset_catalog, "sh17")
    assert "NC" in sh17["license"]
    for required in ("Person", "Helmet", "Safety-vest"):
        assert required in sh17["classes"]


def test_at_least_one_source_covers_vest(dataset_catalog: dict) -> None:
    covering = [s["id"] for s in dataset_catalog["sources"] if "vest" in s["provides"]]
    assert covering, "Aucune source verifiee ne fournit la classe gilet"
    assert "construction_site_safety" in covering
