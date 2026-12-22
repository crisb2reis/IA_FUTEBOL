"""YouTube video clip ingestion using yt-dlp and ffmpeg."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from pitchvision.config import IngestionConfig

logger = logging.getLogger(__name__)


def parse_timestamp_seconds(ts: str | float) -> float:
    """Parse 'HH:MM:SS', 'MM:SS', or numeric seconds into float seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    raw = ts.strip()
    if ":" not in raw:
        return float(raw)
    parts = [float(p) for p in raw.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Unsupported timestamp format: {ts!r}")


def format_hhmmss(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    total_ms = round(max(0.0, seconds) * 1000)
    ms = total_ms % 1000
    total_s = total_ms // 1000
    hrs = total_s // 3600
    mins = (total_s % 3600) // 60
    secs = total_s % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def _runtime_env() -> dict[str, str]:
    """Environment for yt-dlp: the venv's bin folder goes first so the `deno` binary is found."""
    env = dict(os.environ)
    venv_bin = str(Path(sys.executable).parent)
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    return env


def download_youtube_clip(
    url: str,
    output_path: str | Path,
    start_time: str | float = 0.0,
    duration_s: float = 20.0,
    config: IngestionConfig | None = None,
) -> Path:
    """Download a time-bounded MP4 clip from YouTube via yt-dlp.

    Uses yt-dlp `--download-sections` to avoid fetching full match broadcasts.
    """
    cfg = config or IngestionConfig()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    start_sec = parse_timestamp_seconds(start_time)
    end_sec = start_sec + max(1.0, float(duration_s))
    section = f"*{format_hhmmss(start_sec)}-{format_hhmmss(end_sec)}"

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        # YouTube needs a JS runtime (deno) and the challenge solver. The solver is
        # downloaded from GitHub by yt-dlp; without it formats fail with HTTP 403.
        "--js-runtimes",
        "deno",
        "--remote-components",
        "ejs:github",
        "-f",
        cfg.format_selector,
        "--download-sections",
        section,
        "--force-keyframes-at-cuts",
        "--merge-output-format",
        "mp4",
        "-o",
        str(out),
        "--force-overwrites",
        url,
    ]
    logger.info("Downloading YouTube clip section %s to %s", section, out)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=_runtime_env())
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(
            f"yt-dlp failed (code {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return out
