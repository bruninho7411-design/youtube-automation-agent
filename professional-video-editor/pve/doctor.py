"""Environment diagnosis. Reports facts only; never installs anything."""
from __future__ import annotations

import importlib
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from .util import ffmpeg_bin, run, which


def _nvidia_smi() -> dict:
    exe = which("nvidia-smi")
    if not exe:
        return {"present": False}
    try:
        cp = run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], timeout=15)
        rows = [r.strip() for r in cp.stdout.decode().splitlines() if r.strip()]
        return {"present": True, "gpus": rows}
    except Exception as e:  # noqa: BLE001
        return {"present": True, "error": str(e)[:200]}


def _nvenc_works(encoder: str) -> bool:
    """A listed encoder is not a working one: try to encode one frame."""
    try:
        with tempfile.TemporaryDirectory() as td:
            cp = subprocess.run([ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                                 "-c:v", encoder, "-frames:v", "3", "-f", "null", "-"],
                                capture_output=True, timeout=30, cwd=td)
            return cp.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _mod(name: str) -> dict:
    try:
        m = importlib.import_module(name)
        return {"installed": True, "version": getattr(m, "__version__", "?")}
    except Exception as e:  # noqa: BLE001
        return {"installed": False, "why": type(e).__name__}


def diagnose() -> dict:
    rep: dict = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        ff = ffmpeg_bin()
        ver = run([ff, "-version"]).stdout.decode().splitlines()[0]
        enc = run([ff, "-hide_banner", "-encoders"]).stdout.decode()
        filt = run([ff, "-hide_banner", "-filters"]).stdout.decode()
        rep["ffmpeg"] = {"version": ver,
                         "libx264": "libx264" in enc, "libx265": "libx265" in enc,
                         "filters": {f: (f" {f} " in filt) for f in
                                     ("ass", "subtitles", "loudnorm", "sidechaincompress", "arnndn", "afftdn",
                                      "zoompan", "blackdetect", "freezedetect", "ebur128", "lut3d", "acrossfade")}}
    except Exception as e:  # noqa: BLE001
        rep["ffmpeg"] = {"error": str(e)[:300]}
    gpu = _nvidia_smi()
    gpu["nvenc_h264_works"] = _nvenc_works("h264_nvenc") if gpu.get("present") else False
    gpu["nvenc_hevc_works"] = _nvenc_works("hevc_nvenc") if gpu.get("present") else False
    rep["gpu"] = gpu
    ct = _mod("ctranslate2")
    if ct["installed"]:
        try:
            import ctranslate2
            ct["cuda_devices"] = ctranslate2.get_cuda_device_count()
        except Exception:  # noqa: BLE001
            ct["cuda_devices"] = 0
    rep["python_modules"] = {m: _mod(m) for m in
                             ("numpy", "cv2", "faster_whisper", "scenedetect", "mediapipe", "whisperx",
                              "torch", "onnxruntime", "PIL")}
    rep["python_modules"]["ctranslate2"] = ct
    rep["external"] = {"deep-filter": bool(which("deep-filter", "PVE_DEEPFILTER")),
                       "auto-editor": bool(which("auto-editor")),
                       "fc-list": bool(shutil.which("fc-list"))}
    notes = []
    if not gpu.get("present"):
        notes.append("No NVIDIA GPU visible: transcription runs on CPU (int8) and encoding on libx264.")
    elif not (gpu["nvenc_h264_works"] or gpu["nvenc_hevc_works"]):
        notes.append("GPU present but NVENC test encode failed: using libx264.")
    if rep["python_modules"]["faster_whisper"]["installed"] and ct.get("cuda_devices", 0) == 0 and gpu.get("present"):
        notes.append("GPU present but ctranslate2 sees no CUDA device: install cuBLAS/cuDNN 9 for CUDA 12.")
    rep["notes"] = notes
    rep["recommended"] = {
        "asr_device": "cuda" if ct.get("cuda_devices", 0) > 0 else "cpu",
        "asr_compute_type": "float16" if ct.get("cuda_devices", 0) > 0 else "int8",
        "encoder": ("hevc_nvenc" if gpu.get("nvenc_hevc_works") else
                    "h264_nvenc" if gpu.get("nvenc_h264_works") else "libx264"),
    }
    return rep


def main() -> None:
    print(json.dumps(diagnose(), indent=2))
