"""Pinned model downloads. A model is used only if its SHA-256 matches the pin.

Rationale (supply chain): several reference projects load weights or code from
the network at run time (``torch.hub.load(..., trust_repo=True)``, unpinned
HF downloads). We never do: every file is fetched over HTTPS from a fixed URL
and rejected unless the digest matches."""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

from .util import PveError

MODELS = {
    "yunet": {
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "license": "MIT (opencv_zoo)", "file": "face_detection_yunet_2023mar.onnx"},
    "face_landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "license": "Apache-2.0 (MediaPipe)", "file": "face_landmarker.task"},
    "hand_landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        "license": "Apache-2.0 (MediaPipe)", "file": "hand_landmarker.task"},
    "blazeface": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "sha256": "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        "license": "Apache-2.0 (MediaPipe)", "file": "blaze_face_short_range.tflite"},
}


def cache_dir() -> Path:
    base = os.environ.get("PVE_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "pve")
    p = Path(base) / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_model(name: str) -> Path:
    m = MODELS[name]
    dest = cache_dir() / m["file"]
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == m["sha256"]:
        return dest
    tmp = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(m["url"], timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
    except Exception as e:  # noqa: BLE001
        raise PveError(f"cannot download model {name}: {e}") from e
    got = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if got != m["sha256"]:
        tmp.unlink(missing_ok=True)
        raise PveError(f"model {name}: digest mismatch (got {got[:16]}…); refusing to use it")
    os.replace(tmp, dest)
    return dest
