"""Analysis layer: transcript, audio envelope, scenes, faces, exposure.

Every function is pure with respect to the source file (read-only) and caches
its result as JSON keyed by the source hash, so re-planning is instant."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .util import PveError, ffmpeg_bin, probe, read_json, run, sha256, write_json

ENV_SR = 16000
ENV_HOP = 0.01  # seconds


# ---------------------------------------------------------------- audio ----
def decode_mono(path: str | Path, sr: int = ENV_SR, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = [ffmpeg_bin(), "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    cp = run(cmd)
    return np.frombuffer(cp.stdout, dtype="<f4").copy()


def envelope_db(x: np.ndarray, sr: int = ENV_SR, hop: float = ENV_HOP, win: float = 0.025) -> np.ndarray:
    """Short-time RMS in dBFS, one value per ``hop`` seconds (centered window)."""
    h, w = int(sr * hop), int(sr * win)
    if len(x) < w:
        return np.full(1, -120.0)
    pad = w // 2
    xp = np.pad(x.astype(np.float64) ** 2, (pad, pad))
    c = np.concatenate([[0.0], np.cumsum(xp)])
    n = max(1, (len(x) - 1) // h + 1)
    idx = np.arange(n) * h
    e = (c[np.minimum(idx + w, len(xp))] - c[idx]) / w
    return 10 * np.log10(np.maximum(e, 1e-12))


def noise_floor_db(env: np.ndarray) -> float:
    """Robust room-tone estimate: low percentile of the envelope."""
    return float(np.percentile(env, 10))


def speech_level_db(env: np.ndarray) -> float:
    return float(np.percentile(env, 90))


def env_at(env: np.ndarray, t: float, hop: float = ENV_HOP) -> float:
    i = int(round(t / hop))
    return float(env[min(max(i, 0), len(env) - 1)])


# ----------------------------------------------------------- transcript ----
def _pick_device(device: str, compute_type: str) -> tuple[str, str]:
    if device != "auto":
        return device, (compute_type if compute_type != "auto" else ("float16" if device == "cuda" else "int8"))
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16" if compute_type == "auto" else compute_type
    except Exception:  # noqa: BLE001
        pass
    return "cpu", "int8" if compute_type == "auto" else compute_type


def transcribe(src: str | Path, *, model: str = "small", language: str | None = None,
               device: str = "auto", compute_type: str = "auto", cache_dir: str | Path,
               initial_prompt: str | None = None, vad: bool = True) -> dict[str, Any]:
    """Word-level transcript using faster-whisper (CTranslate2). Cached."""
    cache_dir = Path(cache_dir)
    key = f"{sha256(src, 64 << 20)}-{model}-{language or 'auto'}-{int(vad)}-{__import__("hashlib").sha1((initial_prompt or "").encode()).hexdigest()[:8]}"
    cf = cache_dir / f"transcript-{key[:48]}.json"
    if cf.exists():
        return read_json(cf)
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise PveError("faster-whisper is not installed (pip install faster-whisper)") from e
    dev, ct = _pick_device(device, compute_type)
    wm = WhisperModel(model, device=dev, compute_type=ct)
    # Decode with our own ffmpeg call: faster-whisper 1.2.1 + PyAV>=19 fails to open
    # files (``metadata_errors`` kwarg removed), and a float32 array sidesteps PyAV.
    audio = decode_mono(src, 16000)
    segs, info = wm.transcribe(audio, language=language, word_timestamps=True,
                               vad_filter=vad, vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 120},
                               condition_on_previous_text=False, initial_prompt=initial_prompt,
                               beam_size=5, temperature=0.0)
    words: list[dict] = []
    for s in segs:
        for w in (s.words or []):
            words.append({"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                          "p": round(float(w.probability), 3)})
    out = {"language": info.language, "language_probability": round(float(info.language_probability), 3),
           "duration": round(float(info.duration), 3), "model": model, "device": dev, "compute_type": ct,
           "words": words}
    write_json(cf, out)
    return out


def refine_alignment(src: str | Path, transcript: dict, device: str = "auto") -> dict[str, Any]:
    """Replace Whisper's cross-attention word times by wav2vec2 forced alignment (whisperX, OPTIONAL).

    Measured on ground truth (benchmarks): median start error 304 ms -> 42 ms. Words the aligner cannot time
    (digits, symbols) keep their original time, clamped between their neighbours. Text is never changed."""
    try:
        import whisperx
    except ImportError as e:
        raise PveError("alignment refinement needs whisperx (optional): pip install whisperx") from e
    words = transcript["words"]
    dev, _ = _pick_device(device, "auto")
    lang = transcript["language"]
    audio = decode_mono(src, 16000)
    # segments = sentences / long pauses so the CTC trellis stays small
    segs, cur = [], []
    for w in words:
        if cur and (cur[-1]["w"].rstrip()[-1:] in ".!?…" or w["start"] - cur[-1]["end"] > 1.0 or len(cur) >= 40):
            segs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        segs.append(cur)
    model, meta = whisperx.load_align_model(language_code=lang, device=dev)
    asr_segments = [{"text": " ".join(w["w"] for w in sg), "start": sg[0]["start"], "end": sg[-1]["end"]} for sg in segs]
    res = whisperx.align(asr_segments, model, meta, audio, dev, return_char_alignments=False)
    out, n_aligned = [], 0
    for sg, rs in zip(segs, res["segments"]):
        aw = rs.get("words", [])
        if len(aw) != len(sg):          # tokenisation differs: keep this segment untouched rather than mis-assign times
            out += [dict(w) for w in sg]
            continue
        for w, a in zip(sg, aw):
            n = dict(w)
            if "start" in a and "end" in a:
                n["start"], n["end"], n["aligned"] = round(float(a["start"]), 3), round(float(a["end"]), 3), True
                n_aligned += 1
            out.append(n)
    for i in range(1, len(out)):                       # keep order and non-negative durations
        if out[i]["start"] < out[i - 1]["end"] - 1e-3:
            out[i - 1]["end"] = max(out[i - 1]["start"] + 0.02, out[i]["start"])
    new = dict(transcript)
    new.update(words=out, alignment={"engine": "whisperx", "aligned_words": n_aligned, "total_words": len(out), "device": dev})
    return new


# --------------------------------------------------------------- scenes ----
def detect_scenes(src: str | Path, threshold: float = 27.0, min_scene_len_s: float = 0.6) -> list[dict]:
    """Hard cuts via PySceneDetect (ContentDetector); fallback to ffmpeg select."""
    try:
        from scenedetect import ContentDetector, detect
        fps = probe(src).get("fps") or 25
        sl = detect(str(src), ContentDetector(threshold=threshold, min_scene_len=max(1, int(min_scene_len_s * fps))))
        return [{"start": round(a.get_seconds(), 3), "end": round(b.get_seconds(), 3)} for a, b in sl] or \
               [{"start": 0.0, "end": probe(src)["duration"]}]
    except ImportError:
        pass
    cp = subprocess.run([ffmpeg_bin(), "-v", "info", "-nostdin", "-i", str(src), "-vf",
                         f"select='gt(scene,0.30)',showinfo", "-an", "-f", "null", "-"],
                        capture_output=True)
    import re
    ts = [float(m.group(1)) for m in re.finditer(r"pts_time:([0-9.]+)", cp.stderr.decode("utf-8", "replace"))]
    dur = probe(src)["duration"]
    edges = [0.0] + ts + [dur]
    return [{"start": round(a, 3), "end": round(b, 3)} for a, b in zip(edges, edges[1:]) if b - a > 0.05]


# ---------------------------------------------------------------- faces ----
class _FaceBackend:
    """Uniform ``detect(bgr) -> (x, y, w, h, conf) | None`` in pixels of the frame given."""
    name = "?"

    def detect(self, bgr):  # pragma: no cover - interface
        raise NotImplementedError


class _YuNet(_FaceBackend):
    name = "yunet"

    def __init__(self, W, H):
        import cv2
        from .models import ensure_model
        self.cv2 = cv2
        self.det = cv2.FaceDetectorYN.create(str(ensure_model("yunet")), "", (W, H), 0.6, 0.3, 5000)
        self.size = (W, H)

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        if (w, h) != self.size:
            self.det.setInputSize((w, h))
            self.size = (w, h)
        _, faces = self.det.detect(bgr)
        if faces is None or not len(faces):
            return None
        f = max(faces, key=lambda r: r[2] * r[3])
        return float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])


class _BlazeFace(_FaceBackend):
    name = "mediapipe"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        from .models import ensure_model
        self.mp = mp
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(ensure_model("blazeface"))),
            min_detection_confidence=0.5))

    def detect(self, bgr):
        import cv2
        res = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if not res.detections:
            return None
        d = max(res.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
        b = d.bounding_box
        return float(b.origin_x), float(b.origin_y), float(b.width), float(b.height), float(d.categories[0].score)


class _Haar(_FaceBackend):
    name = "haar"

    def __init__(self):
        import cv2
        if not hasattr(cv2, "CascadeClassifier"):
            raise ImportError("this OpenCV build has no CascadeClassifier (removed in OpenCV 5)")
        self.cv2 = cv2
        self.c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(self, bgr):
        g = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2GRAY)
        f = self.c.detectMultiScale(g, 1.1, 6, minSize=(40, 40))
        if not len(f):
            return None
        x, y, w, h = max(f, key=lambda r: r[2] * r[3])
        return float(x), float(y), float(w), float(h), 0.7


def make_face_backend(name: str, W: int, H: int) -> _FaceBackend:
    order = {"auto": ["yunet", "mediapipe", "haar"]}.get(name, [name])
    errs = []
    for n in order:
        try:
            return {"yunet": lambda: _YuNet(W, H), "mediapipe": _BlazeFace, "haar": _Haar}[n]()
        except Exception as e:  # noqa: BLE001
            errs.append(f"{n}: {type(e).__name__}: {str(e)[:120]}")
    raise PveError("no face backend available: " + "; ".join(errs))


def track_faces(src: str | Path, sample_fps: float = 4.0, backend: str = "auto",
                max_seconds: float | None = None, det_width: int = 960) -> dict[str, Any]:
    """Sample frames and detect the dominant face. Boxes are normalised (0..1)."""
    import cv2
    info = probe(src)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise PveError(f"cannot open video: {src}")
    W, H = info["width"], info["height"]
    fps = info["fps"] or 30
    step = max(1, int(round(fps / sample_fps)))
    sc = min(1.0, det_width / W)
    det = make_face_backend(backend, int(W * sc), int(H * sc))
    samples: list[dict] = []
    i, limit = 0, int((max_seconds or 1e9) * fps)
    while i <= limit:
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if sc < 1.0:
                frame = cv2.resize(frame, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
            r = det.detect(frame)
            fh, fw = frame.shape[:2]
            box = [round(r[0] / fw, 4), round(r[1] / fh, 4), round(r[2] / fw, 4), round(r[3] / fh, 4)] if r else None
            samples.append({"t": round(i / fps, 3), "box": box, "conf": round(r[4], 3) if r else 0.0})
        i += 1
    cap.release()
    found = sum(1 for s in samples if s["box"])
    return {"backend": det.name, "sample_fps": sample_fps, "frame_w": W, "frame_h": H,
            "detection_rate": round(found / max(1, len(samples)), 3), "samples": samples}


def expression_track(src: str | Path, sample_fps: float = 5.0, max_seconds: float | None = None) -> dict[str, Any]:
    """Facial expressiveness over time (OPTIONAL, needs ``mediapipe``): smile, brow raise, jaw open, blink.

    Returns per-sample blendshape scores plus ``energy`` = how much the face is changing (a z-scored,
    smoothed sum of absolute differences), used by the planner as one more vote for emphasis."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
    except ImportError as e:
        raise PveError("expression analysis needs mediapipe (optional): pip install mediapipe") from e
    import cv2
    from .models import ensure_model
    info = probe(src)
    cap = cv2.VideoCapture(str(src))
    fps = info["fps"] or 30
    step = max(1, int(round(fps / sample_fps)))
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(ensure_model("face_landmarker"))),
        output_face_blendshapes=True, num_faces=1))
    keys = {"smile": ("mouthSmileLeft", "mouthSmileRight"), "brow_up": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
            "jaw_open": ("jawOpen",), "blink": ("eyeBlinkLeft", "eyeBlinkRight")}
    rows, i = [], 0
    limit = int((max_seconds or 1e9) * fps)
    while i <= limit and cap.grab():
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            sc = min(1.0, 640 / fr.shape[1])
            if sc < 1:
                fr = cv2.resize(fr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            if res.face_blendshapes:
                bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
                rows.append({"t": round(i / fps, 3), **{k: round(float(np.mean([bs[n] for n in names])), 3) for k, names in keys.items()}})
        i += 1
    cap.release()
    if len(rows) < 4:
        return {"samples": rows, "energy": []}
    M = np.array([[r["smile"], r["brow_up"], r["jaw_open"]] for r in rows])
    d = np.abs(np.diff(M, axis=0, prepend=M[:1])).sum(1)
    d = np.convolve(d, np.ones(3) / 3, "same")
    z = (d - d.mean()) / (d.std() + 1e-6)
    for r, e in zip(rows, z):
        r["energy_z"] = round(float(e), 2)
    return {"sample_fps": sample_fps, "samples": rows}


# ------------------------------------------------------------- exposure ----
def sample_exposure(src: str | Path, n: int = 12, face_samples: list[dict] | None = None) -> dict[str, Any]:
    """Mean luma / clipping / colour cast on ``n`` evenly spaced frames."""
    import cv2
    info = probe(src)
    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(info["duration"] * (info["fps"] or 30))
    rows = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, fr = cap.read()
        if not ok:
            continue
        small = cv2.resize(fr, (320, int(320 * fr.shape[0] / fr.shape[1])))
        ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y = ycc[..., 0] / 255.0
        b, g, r = [small[..., i].astype(np.float32).mean() for i in range(3)]
        rows.append({"luma": float(y.mean()), "p2": float(np.percentile(y, 2)), "p98": float(np.percentile(y, 98)),
                     "clip_hi": float((y > 0.97).mean()), "clip_lo": float((y < 0.03).mean()),
                     "gw_r": float(r / max(1e-6, g)), "gw_b": float(b / max(1e-6, g))})
    cap.release()
    if not rows:
        return {"frames": 0}
    agg = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    agg["frames"] = len(rows)
    agg["luma_std_over_time"] = float(np.std([r["luma"] for r in rows]))
    return agg
