"""The yt-dlp command must request the deno runtime and the remote challenge solver."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pitchvision.ingestion import youtube


class _Captured:
    cmd: list[str] = []
    env: dict[str, str] | None = None


def _fake_run(cmd, capture_output, text, check, env):  # noqa: ANN001
    _Captured.cmd = cmd
    _Captured.env = env
    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="stub")


def test_command_uses_deno_and_remote_solver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(youtube.subprocess, "run", _fake_run)
    with pytest.raises(RuntimeError):
        youtube.download_youtube_clip("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path / "c.mp4")
    cmd = _Captured.cmd
    assert cmd[cmd.index("--js-runtimes") + 1] == "deno"
    assert cmd[cmd.index("--remote-components") + 1] == "ejs:github"
    assert "--no-playlist" in cmd


def test_env_puts_venv_bin_first_on_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(youtube.subprocess, "run", _fake_run)
    monkeypatch.setenv("PATH", "/usr/bin")
    with pytest.raises(RuntimeError):
        youtube.download_youtube_clip("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path / "c.mp4")
    assert _Captured.env is not None
    assert _Captured.env["PATH"].split(":")[0] == str(Path(sys.executable).parent)
    assert _Captured.env["PATH"].endswith("/usr/bin")
