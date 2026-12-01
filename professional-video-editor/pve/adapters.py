"""Adapters to the user's existing ffmpeg-skill tools (kept, not duplicated).

pve never re-implements what ffmpeg-skill already does well: platform compliance
(`check.py`) and visual inspection (`look.py`: contact sheets and safe-zone
guides) are called as-is and their JSON is attached to the review."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def skill_dir() -> Path | None:
    env = os.environ.get("PVE_FFMPEG_SKILL")
    cands = [Path(env)] if env else []
    here = Path(__file__).resolve()
    cands.append(here.parents[3] / "ffmpeg-skill")                   # <workspace>/youtube-automation-agent/professional-video-editor/pve -> <workspace>/ffmpeg-skill
    cands.append(Path.home() / ".claude" / "skills" / "ffmpeg-skill")
    for c in cands:
        if (c / "scripts" / "check.py").exists() and (c / "scripts" / "look.py").exists():
            return c
    return None


def _run(script: str, args: list[str], timeout: int = 600) -> dict:
    d = skill_dir()
    if not d:
        return {"available": False}
    cp = subprocess.run([sys.executable, str(d / "scripts" / script), *args], capture_output=True, timeout=timeout)
    out = cp.stdout.decode("utf-8", "replace")
    try:
        doc = json.loads(out)
    except ValueError:
        doc = {"raw": out[-800:], "stderr": cp.stderr.decode("utf-8", "replace")[-400:]}
    return {"available": True, "exit": cp.returncode, "doc": doc}


def platform_check(video: str | Path, platform: str) -> dict:
    return _run("check.py", [str(video), "--platform", platform, "--json-brief"])


def contact_sheet(video: str | Path, out_png: str | Path, platform: str | None = None, tiles: str = "4x2") -> dict:
    args = [str(video), "-o", str(out_png), "--tiles", tiles, "--overwrite", "--json-brief"]
    if platform:
        args += ["--safe", platform]
    return _run("look.py", args)
