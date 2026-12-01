"""The editable timeline: the single source of truth for every editing decision.

It is plain JSON (``pve.timeline/1``). Nothing downstream re-derives a decision:
render, captions and review all read this file, so a human (or an agent) can open
it, change one number and re-render. Source media is referenced, never modified.
"""
from __future__ import annotations

import copy
from typing import Any

from .util import PveError, probe, sha256

SCHEMA = "pve.timeline/1"


def new_timeline(src: str, out_w: int, out_h: int, fps: float, profile: str) -> dict[str, Any]:
    info = probe(src)
    return {
        "schema": SCHEMA,
        "source": {"path": str(src), "sha256": sha256(src, 64 << 20), **{k: info.get(k) for k in
                  ("duration", "width", "height", "fps", "has_audio", "has_video")}},
        "output": {"width": out_w, "height": out_h, "fps": fps or info.get("fps") or 30.0, "profile": profile},
        "clips": [],           # {id, src_in, src_out, reason}
        "video": {"reframe": {"mode": "none", "keys": []}, "zoom": [], "color": {}},
        "captions": {"enabled": True, "style": {}, "vocabulary": {}},
        "audio": {"voice": {}, "music": None, "sfx": [], "target_lufs": -14.0, "true_peak": -1.5},
        "decisions": [],       # every automatic choice with its reason
        "review": [],          # post-render findings and the fixes applied
        "provenance": {"tool": "pve", "notes": []},
    }


def clip_offsets(tl: dict) -> list[float]:
    """Output start time of each clip."""
    offs, t = [], 0.0
    for c in tl["clips"]:
        offs.append(t)
        t += c["src_out"] - c["src_in"]
    return offs


def total_duration(tl: dict) -> float:
    return sum(c["src_out"] - c["src_in"] for c in tl["clips"])


def src_to_out(tl: dict, t: float) -> float | None:
    """Map a source time to output time, or None if the moment was cut."""
    offs = clip_offsets(tl)
    for c, o in zip(tl["clips"], offs):
        if c["src_in"] - 1e-6 <= t <= c["src_out"] + 1e-6:
            return o + (t - c["src_in"])
    return None


def out_to_src(tl: dict, t: float) -> tuple[int, float] | None:
    offs = clip_offsets(tl)
    for i, (c, o) in enumerate(zip(tl["clips"], offs)):
        if o - 1e-6 <= t <= o + (c["src_out"] - c["src_in"]) + 1e-6:
            return i, c["src_in"] + (t - o)
    return None


def cut_points(tl: dict) -> list[float]:
    """Output times where two clips meet (the audible/visible edits)."""
    offs = clip_offsets(tl)
    return [offs[i] for i in range(1, len(tl["clips"]))]


def validate(tl: dict) -> list[str]:
    errs: list[str] = []
    if tl.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA}")
    dur = tl["source"].get("duration") or 0
    prev_out = -1.0
    for i, c in enumerate(tl["clips"]):
        if c["src_out"] <= c["src_in"]:
            errs.append(f"clip {i}: empty or reversed")
        if c["src_in"] < -1e-6 or c["src_out"] > dur + 0.05:
            errs.append(f"clip {i}: outside source [0,{dur:.2f}]")
        if c["src_in"] < prev_out - 1e-6:
            errs.append(f"clip {i}: overlaps or precedes the previous clip (unsupported)")
        prev_out = c["src_out"]
    total = total_duration(tl)
    for z in tl["video"]["zoom"]:
        if not (0 <= z["clip"] < len(tl["clips"])):
            errs.append(f"zoom refers to missing clip {z['clip']}")
            continue
        cl = tl["clips"][z["clip"]]
        if z["t1"] > (cl["src_out"] - cl["src_in"]) + 1e-3 or z["t0"] < 0:
            errs.append(f"zoom on clip {z['clip']} leaves the clip")
        if not (1.0 <= z["to"] <= 2.0 and 1.0 <= z["from"] <= 2.0):
            errs.append(f"zoom on clip {z['clip']}: scale out of 1..2")
    for s in tl["audio"]["sfx"]:
        if s.get("t_out") is not None and not (0 <= s["t_out"] <= total + 0.01):
            errs.append(f"sfx at {s['t_out']} is outside the output ({total:.2f}s)")
    return errs


def require_valid(tl: dict) -> None:
    errs = validate(tl)
    if errs:
        raise PveError("invalid timeline:\n  " + "\n  ".join(errs))


def snapshot(tl: dict) -> dict:
    return copy.deepcopy(tl)


def add_decision(tl: dict, kind: str, action: str, reason: str, *, t_src: tuple[float, float] | None = None,
                 conf: float = 1.0, review: bool = False, **extra: Any) -> None:
    d = {"kind": kind, "action": action, "reason": reason, "confidence": round(conf, 2)}
    if t_src:
        d["src"] = [round(t_src[0], 3), round(t_src[1], 3)]
    if review:
        d["needs_review"] = True
    d.update(extra)
    tl["decisions"].append(d)


def reconcile(tl: dict) -> list[str]:
    """Keep dependent data valid after clips moved: clamp zooms into their clip, drop what cannot fit."""
    notes = []
    keep = []
    for z in tl["video"]["zoom"]:
        if not (0 <= z["clip"] < len(tl["clips"])):
            notes.append(f"dropped zoom on missing clip {z['clip']}")
            continue
        c = tl["clips"][z["clip"]]
        ln = c["src_out"] - c["src_in"]
        if z["t1"] > ln:
            z["t1"] = round(ln, 3)
            notes.append(f"zoom on clip {z['clip']} shortened to fit")
        if z["t1"] - z["t0"] < max(0.3, z["ease_in"] + z["ease_out"] * 0.5) and z["kind"] != "jumpcut_punch":
            notes.append(f"dropped zoom on clip {z['clip']}: no room left")
            continue
        keep.append(z)
    tl["video"]["zoom"] = keep
    total = total_duration(tl)
    tl["audio"]["sfx"] = [s for s in tl["audio"]["sfx"] if s.get("t_out") is None or s["t_out"] <= total]
    return notes
