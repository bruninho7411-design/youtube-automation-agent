"""Learn a reusable editorial profile from a reference video.

Everything here is *measured* from the pixels and the sound track (no cloud, no OCR):
shot rhythm, speech pacing and pauses, face scale/composition and zoom activity,
burned-in caption presence/position/size/accent colour/pace, loudness, bed music
and effect density, colour look. The result is a config fragment that
``--reference-profile`` merges over a base profile, plus ``reference.measured`` for
inspection. Each estimate carries a confidence note; weak ones are not applied."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import analyze as A
from . import audio as AU
from .util import probe


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))


def shot_rhythm(src: str, dur: float) -> dict[str, Any]:
    hard = A.detect_scenes(src, threshold=27.0, min_scene_len_s=0.4)
    soft = A.detect_scenes(src, threshold=15.0, min_scene_len_s=0.4)   # catches jump cuts / punch-ins (benchmarks: 15 = 4/4, 0 false; 10 = 2 false)
    def stats(sc):
        L = np.array([s["end"] - s["start"] for s in sc])
        return {"cuts": len(sc) - 1, "per_min": round((len(sc) - 1) / max(dur / 60, 1e-6), 1),
                "asl_s": round(float(L.mean()), 2), "median_s": round(float(np.median(L)), 2),
                "p10_s": round(float(np.percentile(L, 10)), 2), "p90_s": round(float(np.percentile(L, 90)), 2)}
    return {"hard": stats(hard), "incl_jump_cuts": stats(soft)}


def speech_profile(src: str, model: str, language: str | None, cache: Path) -> dict[str, Any]:
    tr = A.transcribe(src, model=model, language=language, cache_dir=cache, vad=True)
    w = tr["words"]
    if len(w) < 8:
        return {"words": len(w), "note": "too little speech to measure pacing"}
    gaps = np.array([b["start"] - a["end"] for a, b in zip(w, w[1:])])
    sent = np.array([b["start"] - a["end"] for a, b in zip(w, w[1:]) if a["w"].rstrip()[-1:] in ".!?…"])
    nonsent = np.array([g for (a, b), g in zip(zip(w, w[1:]), gaps) if a["w"].rstrip()[-1:] not in ".!?…" and g > 0.12])
    span = w[-1]["end"] - w[0]["start"]
    return {"language": tr["language"], "words": len(w), "wpm": round(len(w) / span * 60, 0),
            "pause_gt_0.3s_per_min": round(float((gaps > 0.3).sum() / span * 60), 1),
            "sentence_pause_median_s": round(float(np.median(sent)), 2) if len(sent) else None,
            "clause_pause_median_s": round(float(np.median(nonsent)), 2) if len(nonsent) else None,
            "longest_pause_s": round(float(gaps.max()), 2), "words_list": [(x["start"], x["end"]) for x in w]}


def face_and_zoom(src: str, dur: float, cut_times: list[float] | None = None) -> dict[str, Any]:
    cut_times = cut_times or []
    try:
        f = A.track_faces(src, sample_fps=4.0, max_seconds=min(dur, 180))
    except Exception as e:  # noqa: BLE001
        return {"note": f"no face backend: {e}"}
    s = [x for x in f["samples"] if x["box"]]
    if len(s) < 8:
        return {"detection_rate": f["detection_rate"], "note": "no stable face: composition not measured"}
    cx = np.array([x["box"][0] + x["box"][2] / 2 for x in s])
    cy = np.array([x["box"][1] + x["box"][3] / 2 for x in s])
    h = np.array([x["box"][3] for x in s])
    t = np.array([x["t"] for x in s])
    # zoom events: a slow, smooth growth of the face height (>=5 % within 0.6-3 s) away from cuts.
    # Face height is median-smoothed first: raw detector jitter alone is ~2-3 %, which would be miscounted as zoom.
    k = 5
    hp = np.pad(h, (k // 2, k // 2), mode="edge")
    hs = np.median(np.stack([hp[i:i + len(h)] for i in range(k)]), axis=0)
    cuts = np.array(cut_times) if len(cut_times) else np.array([-9.0])
    ev, amps, i = 0, [], 0
    while i < len(hs) - 2:
        j = i
        while j + 1 < len(hs) and hs[j + 1] >= hs[j] * 0.99 and t[j + 1] - t[i] <= 3.0:
            j += 1
        dur_ev = t[j] - t[i]
        near_cut = bool(np.any((cuts > t[i] - 0.35) & (cuts < t[j] + 0.35)))
        if dur_ev >= 0.6 and hs[j] / hs[i] >= 1.05 and not near_cut:
            ev += 1
            amps.append(float(hs[j] / hs[i]))
            i = j + 1
        else:
            i += 1
    span = t[-1] - t[0]
    return {"detection_rate": f["detection_rate"], "face_height_frac_median": round(float(np.median(h)), 3),
            "face_center_x_median": round(float(np.median(cx)), 3), "face_center_y_median": round(float(np.median(cy)), 3),
            "zoom_events_per_min": round(ev / max(span / 60, 1e-6), 1), "zoom_amp_median": round(float(np.median(amps)), 3) if amps else None,
            "motion_x_std": round(float(cx.std()), 3)}


def captions_profile(src: str, dur: float) -> dict[str, Any]:
    """Find burned-in captions: wide clusters of near-white / saturated glyph-sized blobs in the lower 60 %."""
    import cv2
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    step = max(1, int(round(fps / 6)))
    n, i = 0, 0
    present, ys, hs, states, accents, whites = 0, [], [], [], [], []
    while i < fps * min(dur, 120):
        if not cap.grab():
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            n += 1
            sc = 480 / fr.shape[1]
            fr = cv2.resize(fr, (480, int(fr.shape[0] * sc)))
            hh, ww = fr.shape[:2]
            hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
            bright = ((hsv[..., 2] > 225) & (hsv[..., 1] < 50)) | ((hsv[..., 2] > 190) & (hsv[..., 1] > 150))
            m = bright.copy()
            m[: int(hh * 0.4)] = False
            m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, ww // 40), 3)))
            nl, lab, st, _ = cv2.connectedComponentsWithStats(m)
            boxes = [st[k] for k in range(1, nl) if st[k][2] > ww * 0.18 and 0.012 * hh < st[k][3] < 0.12 * hh and st[k][2] / st[k][3] > 2.5]
            if boxes:
                present += 1
                x, y, w, h_, _ = max(boxes, key=lambda b: b[2] * b[3])
                ys.append((y + h_ / 2) / hh)
                hs.append(h_ / hh)
                roi = hsv[y:y + h_, x:x + w]
                sat = (roi[..., 1] > 150) & (roi[..., 2] > 150)
                if sat.sum() > 20:
                    hue = int(np.median(roi[..., 0][sat]))
                    accents.append(hue)
                    states.append(hash((x // 6, y // 6, w // 6, hue // 6)))
                else:
                    states.append(hash((x // 6, y // 6, w // 6)))
                    whites.append(1)
            else:
                states.append(None)
        i += 1
    cap.release()
    if n == 0:
        return {"present": False}
    ratio = present / n
    changes = sum(1 for a, b in zip(states, states[1:]) if a != b and a is not None and b is not None)
    secs = n * step / fps
    out = {"present_ratio": round(ratio, 2), "present": bool(ratio > 0.25)}
    if out["present"]:
        out.update(y_center_frac=round(float(np.median(ys)), 3), line_height_frac=round(float(np.median(hs)), 3),
                   state_changes_per_s=round(changes / max(secs, 1e-6), 2),
                   accent_hue_deg=round(float(np.median(accents)) * 2) if len(accents) > 5 else None,
                   highlight_style="word-by-word colour" if len(accents) > 5 else "single colour")
    return out


def audio_profile(src: str, words: list[tuple[float, float]] | None) -> dict[str, Any]:
    lo = AU.measure_loudness(src)
    x = A.decode_mono(src, 16000)
    env = A.envelope_db(x)
    floor = A.noise_floor_db(env)
    out: dict[str, Any] = {"lufs": round(lo["lufs"], 1), "lra": round(lo["lra"], 1), "true_peak": round(lo["true_peak"], 1),
                           "noise_floor_db": round(floor, 1)}
    if words:
        speech = np.zeros(len(env), bool)
        for a, b in words:
            speech[max(0, int((a - 0.3) * 100)):int((b + 0.3) * 100) + 1] = True    # dilated: onsets of words are not effects
        ns, sp = env[~speech], env[speech]
        if len(ns) > 100 and len(sp) > 100:
            bed = float(np.percentile(ns, 50) - floor)
            out["nonspeech_level_over_floor_db"] = round(bed, 1)
            out["voice_over_bed_db"] = round(float(np.percentile(sp, 75) - np.percentile(ns, 50)), 1)
            out["bed_music_likely"] = bool(bed > 12 and out["voice_over_bed_db"] < 40)
            # effect-like transients: >12 dB rise within 40 ms outside speech and shorter than 1.5 s
            d = env[4:] - env[:-4]
            onset = np.nonzero((d > 12) & ~speech[4:])[0]
            events, last = 0, -999
            for k in onset:
                if k - last > 100:
                    events += 1
                last = k
            out["sfx_like_events_per_min"] = round(events / max(len(env) / 100 / 60, 1e-6), 1)
    return out


def color_profile(src: str) -> dict[str, Any]:
    e = A.sample_exposure(src, n=16)
    if not e.get("frames"):
        return {}
    return {"luma": round(e["luma"], 3), "contrast_p2_p98": round(e["p98"] - e["p2"], 3), "warmth_r_over_g": round(e["gw_r"], 3), "blue_over_g": round(e["gw_b"], 3)}


def analyze_reference(video: str | Path, name: str, model: str = "small", language: str | None = None) -> dict[str, Any]:
    import tempfile
    info = probe(video)
    dur = info["duration"]
    src = str(video)
    with tempfile.TemporaryDirectory() as td:
        shots = shot_rhythm(src, dur)
        sp = speech_profile(src, model, language, Path(td))
        words = sp.pop("words_list", None)
        cut_t = [sc["start"] for sc in A.detect_scenes(src, threshold=15.0, min_scene_len_s=0.4)][1:]
        fz = face_and_zoom(src, dur, cut_t)
        cp = captions_profile(src, dur)
        au = audio_profile(src, words)
        col = color_profile(src)
    measured = {"duration_s": round(dur, 1), "resolution": f"{info['width']}x{info['height']}", "fps": info["fps"], "shots": shots,
                "speech": sp, "face": fz, "captions": cp, "audio": au, "colour": col}
    notes: list[str] = []
    P: dict[str, Any] = {}
    # ---- map measurements to parameters (only when the measurement is trustworthy) ----
    pl: dict[str, Any] = {}
    if sp.get("sentence_pause_median_s") is not None:
        pl.setdefault("pause", {})["sentence_keep"] = round(_clamp(sp["sentence_pause_median_s"], 0.18, 0.7), 2)
    if sp.get("clause_pause_median_s") is not None:
        pl.setdefault("pause", {})["clause_keep"] = round(_clamp(sp["clause_pause_median_s"], 0.1, 0.4), 2)
    if sp.get("longest_pause_s") is not None:
        pl.setdefault("pause", {})["dead_air_keep"] = round(_clamp(sp["longest_pause_s"] * 0.5, 0.3, 0.8), 2)
    zpm = fz.get("zoom_events_per_min")
    if zpm is not None and fz.get("detection_rate", 0) > 0.6:
        z = {"per_min_max": int(_clamp(round(zpm), 1, 10)), "min_spacing_s": round(_clamp(60 / max(zpm, 1) * 0.8, 3.0, 12.0), 1)}
        if fz.get("zoom_amp_median"):
            z["max"] = round(_clamp(fz["zoom_amp_median"] + 0.03, 1.05, 1.25), 2)
        pl["zoom"] = z
    else:
        notes.append("zoom activity not applied: no stable face track in the reference")
    asl = shots["incl_jump_cuts"]["asl_s"]
    pl.setdefault("zoom", {})["jumpcut_punch_enabled"] = bool(shots["incl_jump_cuts"]["per_min"] > 12)
    if au.get("sfx_like_events_per_min") is not None:
        pl["sfx"] = {"per_min_max": int(_clamp(round(au["sfx_like_events_per_min"]), 0, 6))}
    P["planner"] = pl
    cc: dict[str, Any] = {}
    if cp.get("present"):
        cc["size_frac"] = round(_clamp(cp["line_height_frac"] * 1.3, 0.03, 0.08), 3)   # calibrated on a known render: glyph-blob height ~ 0.77 x font size
        bottom = _clamp(1 - cp["y_center_frac"] - cp["line_height_frac"], 0.08, 0.35)
        cc["safe"] = {"bottom": round(bottom, 2)}
        if cp["state_changes_per_s"] > 2.2:
            cc["max_chars_line"] = 14
            cc["max_cue_s"] = 1.2
        if cp.get("accent_hue_deg") is not None:
            import colorsys
            r, g, b = colorsys.hsv_to_rgb(cp["accent_hue_deg"] / 360, 0.95, 1.0)
            cc["active"] = "%02X%02X%02X" % (int(r * 255), int(g * 255), int(b * 255))
    else:
        notes.append("no burned-in captions detected: caption style left at the base profile")
    P["captions"] = cc
    a: dict[str, Any] = {}
    if au.get("lufs") is not None and -22 < au["lufs"] < -9:
        a["target_lufs"] = round(au["lufs"], 1)
    P["audio"] = a
    if fz.get("face_height_frac_median"):
        P["visual"] = {"reframe": {"headroom": round(_clamp(fz["face_center_y_median"], 0.28, 0.5), 2)}}
    if not words:
        notes.append("speech not measurable (music-only or silent reference)")
    return {"reference": {"name": name, "source": Path(src).name, "measured": measured, "notes": notes}, **P,
            "measured": measured, "notes": notes}
