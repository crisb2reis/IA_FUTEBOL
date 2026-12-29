"""Object detector wrapper around Ultralytics YOLO."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from pitchvision.config import DetectionConfig


@dataclass
class FrameDetections:
    """Normalized detections for a single video frame."""

    xyxy: np.ndarray        # shape (N, 4), float32
    confidence: np.ndarray  # shape (N,), float32
    class_id: np.ndarray    # shape (N,), int32
    roles: list[str]        # len N: one of DETECTION_ROLES (player, goalkeeper, referee, ball)

    @classmethod
    def empty(cls) -> FrameDetections:
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            class_id=np.empty((0,), dtype=np.int32),
            roles=[],
        )


def validate_class_map(class_map: Mapping[int, str], model_names: Mapping[int, str]) -> None:
    """Fail fast when a class_map id does not exist in the loaded model.

    ``model_names`` is the ``model.names`` mapping of the Ultralytics model. An id in
    ``class_map`` that the model does not have is a configuration bug: the class would never
    be detected, and the pipeline would run silently without that role.
    """
    missing = sorted(cid for cid in class_map if cid not in model_names)
    if not missing:
        return
    available = ", ".join(f"{cid}: {name}" for cid, name in sorted(model_names.items()))
    wanted = ", ".join(f"{cid}: {class_map[cid]}" for cid in missing)
    raise ValueError(
        f"detection.class_map usa ids que o modelo não tem ({wanted}). "
        f"Classes do modelo: {available or 'nenhuma'}. "
        "Ajuste detection.class_map em configs/default.yaml (veja docs/guia-ajuste-modelo.md)."
    )


def resolve_device(requested: str = "auto") -> str:
    """Resolve runtime device safely without assuming CUDA availability."""
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


class ObjectDetector:
    """YOLO-based detector supporting dual thresholds for players and ball."""

    def __init__(self, config: DetectionConfig | None = None, device: str = "auto") -> None:
        self.config = config or DetectionConfig()
        self.device = resolve_device(device)
        model_file = Path(self.config.model_path)
        if not model_file.is_file():
            raise FileNotFoundError(
                f"Pesos de detecção não encontrados em '{self.config.model_path}' "
                f"(diretório atual: {Path.cwd()}). Coloque o arquivo nesse caminho ou ajuste "
                "detection.model_path em configs/default.yaml. Veja a seção "
                "'Modelo de detecção' do README."
            )
        self.model = YOLO(str(model_file))
        validate_class_map(self.config.class_map, self.model.names)
        self._allowed_ids = sorted(self.config.class_map.keys())

    def detect_frame(self, frame_bgr: np.ndarray) -> FrameDetections:
        """Run inference on a single BGR frame and apply role-specific thresholds."""
        min_conf = min(self.config.person_conf, self.config.ball_conf)
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.config.imgsz,
            conf=min_conf,
            iou=self.config.iou_threshold,
            classes=self._allowed_ids,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return FrameDetections.empty()

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = boxes.conf.cpu().numpy().astype(np.float32)
        cls_ids = boxes.cls.cpu().numpy().astype(np.int32)

        keep_indices: list[int] = []
        roles: list[str] = []
        for idx, (cid, score) in enumerate(zip(cls_ids, conf)):
            role = self.config.class_map.get(int(cid))
            if role is None:
                continue
            thresh = self.config.ball_conf if role == "ball" else self.config.person_conf
            if float(score) >= thresh:
                keep_indices.append(idx)
                roles.append(role)

        if not keep_indices:
            return FrameDetections.empty()

        idx_arr = np.array(keep_indices, dtype=np.int32)
        return FrameDetections(
            xyxy=xyxy[idx_arr],
            confidence=conf[idx_arr],
            class_id=cls_ids[idx_arr],
            roles=roles,
        )
