"""Small shared helpers: process running, ffprobe, hashing, JSON, path escaping."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence


class PveError(RuntimeError):
    """Raised for conditions the caller can act on (missing tool, bad input)."""


def which(name: str, env: str | None = None) -> str | None:
    if env and os.environ.get(env):
        return os.environ[env]
    return shutil.which(name)


def ffmpeg_bin() -> str:
    p = which("ffmpeg", "PVE_FFMPEG")
    if not p:
        raise PveError("ffmpeg not found on PATH (set PVE_FFMPEG to override)")
    return p


def ffprobe_bin() -> str:
    p = which("ffprobe", "PVE_FFPROBE")
    if not p:
        raise PveError("ffprobe not found on PATH (set PVE_FFPROBE to override)")
    return p


def run(cmd: Sequence[str], *, check: bool = True, capture: bool = True,
        timeout: float | None = None, input: bytes | None = None) -> subprocess.CompletedProcess:
    """Run a command WITHOUT a shell. Output is bytes-decoded leniently."""
    cp = subprocess.run(list(map(str, cmd)), capture_output=capture, timeout=timeout,
                        input=input, check=False)
    if check and cp.returncode != 0:
        tail = (cp.stderr or b"").decode("utf-8", "replace")[-1800:]
        raise PveError(f"command failed ({cp.returncode}): {' '.join(map(str, cmd))[:300]}\n{tail}")
    return cp


def probe(path: str | Path) -> dict[str, Any]:
    """Return a compact, typed description of a media file."""
    cp = run([ffprobe_bin(), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    d = json.loads(cp.stdout.decode())
    v = next((s for s in d.get("streams", []) if s["codec_type"] == "video"), None)
    a = next((s for s in d.get("streams", []) if s["codec_type"] == "audio"), None)
    out: dict[str, Any] = {"path": str(path), "duration": float(d["format"].get("duration", 0) or 0),
                           "has_video": v is not None, "has_audio": a is not None}
    if v:
        num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        w, h = int(v["width"]), int(v["height"])
        if abs(rot) in (90, 270):
            w, h = h, w
        out.update(width=w, height=h, fps=round(fps, 3), vcodec=v.get("codec_name"),
                   pix_fmt=v.get("pix_fmt"), rotation=rot,
                   color_space=v.get("color_space"), v_bitrate=int(v.get("bit_rate") or 0),
                   v_duration=float(v.get("duration") or out["duration"]),
                   v_start=float(v.get("start_time") or 0))
    if a:
        out.update(acodec=a.get("codec_name"), sample_rate=int(a.get("sample_rate") or 0),
                   channels=int(a.get("channels") or 0),
                   a_duration=float(a.get("duration") or out["duration"]),
                   a_start=float(a.get("start_time") or 0))
    return out


def sha256(path: str | Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
            if limit and n >= limit:
                break
    return h.hexdigest()


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def ff_path(p: str | Path) -> str:
    """Escape a path for use INSIDE a filtergraph option value (Windows safe).

    Backslashes become slashes, the drive colon and quotes are escaped. The
    result must still be wrapped in single quotes by the caller."""
    s = str(p).replace("\\", "/")
    s = s.replace(":", r"\:").replace("'", r"\'")
    return s


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
