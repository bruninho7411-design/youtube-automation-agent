"""Visual action analysis for footage where the *picture* carries the story (placing objects, hands, product moments).

Transcript and silence say nothing about a shoe landing on a shelf. This module turns the picture into numbers the
agent can reason about, and into frame strips the agent can LOOK at:

  motion_energy      per-frame change (mean absolute difference at 90x160 grey): where something moves
  activity           merge motion into intervals: when does an action start / end
  hand_track         (optional, mediapipe) frames where a hand is in shot
  settle_time        inside an interval, the frame where the motion drops sharply after its peak (an object stopping)
  strip / sheet      frames around a time as PNG/JPG strips with exact timestamps: the agent verifies the contact frame by eye

Rule used by the skill: numbers propose, eyes decide. A seat/contact time is only written to the timeline after the strip
around it has been looked at (the heuristics were 1-3 frames off in about half the events on real footage).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .util import PveError, ffmpeg_bin, probe, run


def load_gray(video: str | Path, size: tuple[int, int] = (90, 160)) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise PveError(f"cannot open {video}")
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.stack(out)


def motion_energy(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    m = np.zeros(len(g), np.float32)
    m[1:] = np.abs(g[1:] - g[:-1]).mean((1, 2))
    return np.convolve(m, np.ones(3) / 3, "same")


def activity(m: np.ndarray, fps: float, thr: float = 1.3, merge_gap_s: float = 0.35, min_s: float = 0.3) -> list[tuple[float, float]]:
    """Intervals where motion exceeds ``thr``; gaps shorter than ``merge_gap_s`` are bridged."""
    act = m > thr
    gap = int(merge_gap_s * fps)
    out, i = [], 0
    while i < len(act):
        if act[i]:
            last = i
            j = i
            while j < len(act) and j - last <= gap:
                if act[j]:
                    last = j
                j += 1
            if (last + 1 - i) / fps >= min_s:
                out.append((i / fps, (last + 1) / fps))
            i = last + 1
        else:
            i += 1
    return out


def settle_time(m: np.ndarray, fps: float, a: float, b: float) -> float:
    """Frame time (s) of the sharpest fall of motion after the interval's peak: an object coming to rest."""
    i, j = int(a * fps), int(b * fps)
    seg = m[i:j]
    if len(seg) < 6:
        return a
    pk = int(np.argmax(seg))
    d = seg[:-3] - seg[3:]
    d[:pk] = -1e9
    return a + (int(np.argmax(d)) + 3) / fps


def hand_track(video: str | Path, step: int = 3, model: str | None = None) -> list[dict]:
    """Frames with a hand in shot (needs mediapipe + the hand_landmarker model, optional)."""
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
    except ImportError as e:
        raise PveError("hand tracking needs mediapipe (optional)") from e
    from .models import ensure_model
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=model or str(ensure_model("hand_landmarker"))), num_hands=2,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rows, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            rows.append({"t": round(i / fps, 3), "hands": len(r.hand_landmarks)})
        i += 1
    return rows


def strip(video: str | Path, times: dict[str, float], out_png: str | Path, half_frames: int = 3, thumb: tuple[int, int] = (135, 240)) -> str:
    """One row per event, columns = frames t-half .. t+half (centre column = the time given). Look at it."""
    info = probe(video)
    fps = info["fps"] or 30
    sel = sorted({round(t * fps) + d for t in times.values() for d in range(-half_frames, half_frames + 1) if round(t * fps) + d >= 0})
    vf = "+".join(f"eq(n\\,{n})" for n in sel)
    cols = 2 * half_frames + 1
    run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(video), "-vf", f"select='{vf}',scale={thumb[0]}:{thumb[1]},tile={cols}x{len(times)}",
         "-frames:v", "1", str(out_png)])
    return str(out_png)
