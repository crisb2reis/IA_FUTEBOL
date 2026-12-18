"""Technical video quality gate and framing limitation warnings."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from pitchvision.config import CameraGateConfig

logger = logging.getLogger(__name__)


@dataclass
class CameraGateResult:
    """Result of pre-validating input video resolution, FPS, and spatial scale."""

    mode: str
    passed: bool
    width: int
    height: int
    fps: float
    estimated_px_per_m: float
    framing_type: str = "unknown"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_video_gate(
    width: int,
    height: int,
    fps: float,
    config: CameraGateConfig | None = None,
    pitch_length_m: float = 105.0,
) -> CameraGateResult:
    """Pre-validate resolution, FPS, and estimated pixels/meter against FIFA 105m x 68m pitch."""
    cfg = config or CameraGateConfig()
    px_per_m = float(width) / max(1.0, float(pitch_length_m))
    warnings: list[str] = []

    if width < cfg.min_width or height < cfg.min_height:
        warnings.append(
            f"Resolução ({width}x{height}) abaixo do mínimo recomendado "
            f"({cfg.min_width}x{cfg.min_height}). Detecção de bola e calibração podem degradar."
        )
    if fps < cfg.min_fps:
        warnings.append(
            f"FPS ({fps:.2f}) abaixo do mínimo recomendado ({cfg.min_fps:.1f}). "
            "Rastreamento rápido da bola e métricas de velocidade/aceleração ficam menos confiáveis."
        )
    if px_per_m < cfg.min_px_per_m_athletes:
        warnings.append(
            f"Escala estimada ({px_per_m:.1f} px/m) abaixo do mínimo para atletas "
            f"({cfg.min_px_per_m_athletes:.1f} px/m em campo de {pitch_length_m:.0f}m)."
        )
    elif px_per_m < cfg.min_px_per_m_ball:
        warnings.append(
            f"Escala estimada ({px_per_m:.1f} px/m) abaixo do ideal para bola "
            f"({cfg.min_px_per_m_ball:.1f} px/m em plano panorâmico)."
        )

    passed = len(warnings) == 0
    result = CameraGateResult(
        mode=cfg.mode,
        passed=passed,
        width=int(width),
        height=int(height),
        fps=round(float(fps), 2),
        estimated_px_per_m=round(px_per_m, 2),
        warnings=warnings,
    )

    if not passed:
        joined = " | ".join(warnings)
        if cfg.mode == "strict":
            raise ValueError(f"Gate técnico de vídeo falhou (modo strict): {joined}")
        logger.warning("Gate técnico de vídeo com alertas (modo warn): %s", joined)

    return result


def classify_framing_warnings(
    total_segments: int,
    wide_segments: int,
    gate_result: CameraGateResult,
    framing_source: str = "auto",
) -> tuple[str, list[str]]:
    """Classify video framing type and return explicit limitation warnings."""
    if framing_source in ("panoramic_fixed", "tv_broadcast_cuts"):
        framing_type = framing_source
    elif total_segments > 1 or wide_segments < total_segments:
        framing_type = "tv_broadcast_cuts"
    elif total_segments == 1 and wide_segments == 1:
        framing_type = "panoramic_fixed"
    else:
        framing_type = "unknown"

    warnings = list(gate_result.warnings)
    if framing_type == "tv_broadcast_cuts":
        warnings.append(
            "Fonte detectada/informada como transmissão de TV com cortes (tv_broadcast_cuts): "
            "jogadores fora do quadro e mudanças de ângulo limitam métricas coletivas, "
            "compactação, Pitch Control e distâncias totais."
        )
    elif framing_type == "panoramic_fixed" and gate_result.estimated_px_per_m < 12.0:
        warnings.append(
            "Câmera panorâmica fixa com baixa densidade espacial: recomende calibração "
            "de distorção de lente antes da homografia."
        )
    gate_result.framing_type = framing_type
    gate_result.warnings = warnings
    return framing_type, warnings
