"""Cut a time-bounded clip from a locally uploaded video using ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pitchvision.ingestion.youtube import format_hhmmss


def cut_local_clip(
    input_path: str | Path,
    output_path: str | Path,
    start_time_s: float = 0.0,
    duration_s: float = 20.0,
) -> Path:
    """Re-encode ``[start, start + duration)`` of ``input_path`` into an H.264 MP4 clip.

    Re-encoding (instead of stream copy) keeps the cut frame-accurate and makes the
    output format predictable for the pipeline, whatever the uploaded container was.
    """
    src = Path(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        format_hhmmss(start_time_s),
        "-i",
        str(src),
        "-t",
        f"{max(1.0, float(duration_s)):.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg falhou ao cortar o vídeo enviado: {proc.stderr.strip()[-400:]}")
    return out
