"""Tests for detection defaults, class_map validation, role normalization and config warnings."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from pitchvision.api import jobs as jobs_module
from pitchvision.config import AppConfig, DetectionConfig, TrackingConfig, load_config
from pitchvision.tracking import detector as detector_module
from pitchvision.tracking.detector import FrameDetections, ObjectDetector, validate_class_map
from pitchvision.tracking.tracker import SegmentTracker

REPO_ROOT = Path(__file__).resolve().parents[1]
FOOTBALL_NAMES = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}


class _FakeYOLO:
    """Stand-in for ultralytics.YOLO that only exposes ``names``."""

    def __init__(self, path: str, names: dict[int, str]) -> None:
        self.path = path
        self.names = names


def _install_fake_yolo(monkeypatch: pytest.MonkeyPatch, names: dict[int, str]) -> None:
    monkeypatch.setattr(
        detector_module,
        "YOLO",
        lambda path: _FakeYOLO(path, names),
    )


def _write_weights(tmp_path: Path) -> Path:
    weights = tmp_path / "modelo.pt"
    weights.write_bytes(b"not-a-real-model")
    return weights


# --- defaults -----------------------------------------------------------------------------


def test_code_default_detection_matches_default_yaml() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    from_yaml = DetectionConfig.model_validate(raw["detection"])

    code_default = AppConfig().detection

    assert code_default.model_dump() == from_yaml.model_dump()
    assert code_default.model_path == "weights/footballdetm2.pt"
    assert code_default.class_map == {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}


# --- class_map vs model.names --------------------------------------------------------------


def test_validate_class_map_accepts_ids_present_in_model() -> None:
    validate_class_map({0: "player", 3: "ball"}, FOOTBALL_NAMES)


def test_validate_class_map_rejects_id_missing_from_model() -> None:
    with pytest.raises(ValueError, match="ids que o modelo não tem"):
        validate_class_map({0: "player", 32: "ball"}, FOOTBALL_NAMES)


def test_object_detector_raises_when_class_map_id_not_in_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: COCO-style model (ball is 32) against the football profile (ball is 3)
    _install_fake_yolo(monkeypatch, {0: "person", 32: "sports ball"})
    config = DetectionConfig(model_path=str(_write_weights(tmp_path)))

    # Act / Assert
    with pytest.raises(ValueError, match="ids que o modelo não tem"):
        ObjectDetector(config, device="cpu")


def test_object_detector_accepts_matching_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_yolo(monkeypatch, FOOTBALL_NAMES)
    config = DetectionConfig(model_path=str(_write_weights(tmp_path)))

    detector = ObjectDetector(config, device="cpu")

    assert detector.model.names == FOOTBALL_NAMES


def test_object_detector_missing_weights_gives_clear_error(tmp_path: Path) -> None:
    config = DetectionConfig(model_path=str(tmp_path / "nao_existe.pt"))

    with pytest.raises(FileNotFoundError, match="README") as excinfo:
        ObjectDetector(config, device="cpu")

    assert "nao_existe.pt" in str(excinfo.value)


# --- role normalization and validation -----------------------------------------------------


def test_class_map_roles_are_normalized_to_lowercase() -> None:
    config = DetectionConfig(class_map={0: " Player ", 3: "BALL"})

    assert config.class_map == {0: "player", 3: "ball"}


def test_unknown_role_is_configuration_error() -> None:
    with pytest.raises(ValidationError, match="papel desconhecido"):
        DetectionConfig(class_map={0: "player", 4: "other"})


def test_empty_class_map_is_configuration_error() -> None:
    with pytest.raises(ValidationError, match="não pode ser vazio"):
        DetectionConfig(class_map={})


def test_tracker_rejects_unknown_role_instead_of_treating_it_as_person() -> None:
    tracker = SegmentTracker(fps=25.0, config=TrackingConfig(gmc_method="none"), device="cpu")
    frame = FrameDetections(
        xyxy=np.array([[10.0, 10.0, 50.0, 90.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([7], dtype=np.int32),
        roles=["spectator"],
    )

    with pytest.raises(ValueError, match="Papel desconhecido no tracking"):
        tracker.update(frame)


# --- missing configuration file warnings ---------------------------------------------------


def test_load_config_without_default_file_logs_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.WARNING, logger="pitchvision.config"):
        cfg = load_config(None)

    assert cfg.detection.model_path == "weights/footballdetm2.pt"
    assert any("configs/default.yaml" in rec.getMessage() for rec in caplog.records)


def test_resolve_config_for_job_without_preset_file_logs_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    job = SimpleNamespace(preset="default", device="cpu", render_video=False)

    with caplog.at_level(logging.WARNING, logger=jobs_module.logger.name):
        cfg = jobs_module._resolve_config_for_job(job)

    assert cfg.runtime.device == "cpu"
    assert cfg.export.render_video is False
    assert any(rec.levelno == logging.WARNING and "default" in rec.getMessage() for rec in caplog.records)
