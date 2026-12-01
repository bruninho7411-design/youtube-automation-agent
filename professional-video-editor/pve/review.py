"""Post-render reviewer: objective checks, each with evidence and (when safe) a fix.

Philosophy: only things that can be *measured* are auto-fixed. Judgement calls
(is this caption phrase well chosen?) are reported, never silently changed."""
from __future__ import annotations

import difflib
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import analyze as A
from . import audio as AU
from . import captions as CAP
from .planner import norm
from .timeline import clip_offsets, cut_points, total_duration
from .util import PveError, deep_merge, ffmpeg_bin, probe, read_json, run, write_json


def _issue(issues: list, kind: str, severity: str, message: str, t: float | None = None, fix: dict | None = None, **ev: Any) -> None:
    issues.append({"id": len(issues) + 1, "kind": kind, "severity": severity, "message": message, "t": None if t is None else round(t, 3),
                   "fix": fix, "evidence": ev})


# ---------------------------------------------------------------- probes ----
def _detect_black_freeze(video: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    cp = subprocess.run([ffmpeg_bin(), "-hide_banner", "-nostdin", "-i", str(video), "-an", "-vf",
                         "blackdetect=d=0.10:pix_th=0.08,freezedetect=n=-55dB:d=0.8", "-f", "null", "-"], capture_output=True)
    txt = cp.stderr.decode("utf-8", "replace")
    black = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", txt)]
    fs = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", txt)]
    fe = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", txt)]
    dur = probe(video)["duration"]
    freeze = [(a, fe[i] if i < len(fe) else dur) for i, a in enumerate(fs)]
    return black, freeze


def _caption_geometry(ass: Path, W: int, H: int, times: list[float]) -> list[tuple[float, tuple[int, int, int, int] | None]]:
    """Render the ASS file alone on black and return the bounding box of lit pixels at each time."""
    from .util import ff_path
    out = []
    for t in times:
        cp = subprocess.run([ffmpeg_bin(), "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:d=1:r=25",
                             "-vf", f"ass=filename='{ff_path(ass)}'", "-ss", f"{t:.3f}", "-frames:v", "1", "-f", "rawvideo",
                             "-pix_fmt", "gray", "-"], capture_output=True)
        # -ss after -i on a lavfi source seeks by decoding: the subtitle clock follows the timestamp
        if len(cp.stdout) != W * H:
            out.append((t, None))
            continue
        g = np.frombuffer(cp.stdout, np.uint8).reshape(H, W)
        ys, xs = np.nonzero(g > 40)
        out.append((t, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None))
    return out


def _frames(video: Path, times: list[float], w: int = 270) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t * fps))))
        ok, fr = cap.read()
        if ok:
            out.append(cv2.resize(fr, (w, int(w * fr.shape[0] / fr.shape[1]))))
    cap.release()
    return out


# ----------------------------------------------------------------- review ----
def review(tl: dict, cfg: dict, video: str | Path, workdir: str | Path, *, asr: bool = True, model: str = "small",
           analysis_dir: str | Path | None = None, draft: bool = False) -> dict[str, Any]:
    cfg = deep_merge(cfg, tl.get("cfg_overrides", {}))
    rc = cfg["review"]
    video, wd = Path(video), Path(workdir)
    issues: list[dict] = []
    m: dict[str, Any] = {}
    info = probe(video)
    total = total_duration(tl)
    out = tl["output"]

    # 1. container / stream integrity ------------------------------------------
    sc = cfg["render"]["draft_scale"] if draft else 1.0
    ew, eh = int(round(out["width"] * sc / 2) * 2), int(round(out["height"] * sc / 2) * 2)
    if (info["width"], info["height"]) != (ew, eh):
        _issue(issues, "resolution_mismatch", "high", f"output is {info['width']}x{info['height']}, profile wants {ew}x{eh}")
    if abs(info["a_duration"] - info["v_duration"]) > 0.05:
        _issue(issues, "av_duration_mismatch", "high", f"audio {info['a_duration']:.3f}s vs video {info['v_duration']:.3f}s")
    if abs(info["duration"] - total) > 0.1:
        _issue(issues, "duration_mismatch", "medium", f"file is {info['duration']:.2f}s, timeline says {total:.2f}s")
    if abs(info["a_start"] - info["v_start"]) > 0.04:
        _issue(issues, "av_start_offset", "high", f"audio starts {info['a_start']:.3f}s, video {info['v_start']:.3f}s")
    bpp = info["v_bitrate"] / max(1, info["width"] * info["height"] * (info["fps"] or 30))
    m["bits_per_pixel"] = round(bpp, 4)
    if bpp < rc["min_bits_per_pixel"] and info["v_bitrate"] > 0:
        _issue(issues, "low_bitrate", "medium", f"{bpp:.3f} bits/pixel is below {rc['min_bits_per_pixel']} (blocking risk)",
               fix={"op": "crf_down", "by": 3})

    # 2. black / frozen frames --------------------------------------------------------
    black, freeze = _detect_black_freeze(video)
    for a, b in black:
        _issue(issues, "black_frames", "high", f"black frames {a:.2f}-{b:.2f}s", t=a,
               fix={"op": "trim_edge", "side": "start" if a < 0.2 else "end" if b > total - 0.2 else "none", "seconds": b - a} if (a < 0.2 or b > total - 0.2) else None)
    for a, b in freeze:
        _issue(issues, "frozen_frames", "medium", f"picture frozen {a:.2f}-{b:.2f}s ({b - a:.1f}s)", t=a)

    # 3. loudness / clipping ------------------------------------------------------------
    lo = AU.measure_loudness(video)
    m["loudness"] = lo
    target = tl["audio"]["target_lufs"]
    if abs(lo["lufs"] - target) > rc["loudness_tol_lu"]:
        _issue(issues, "loudness_off", "medium", f"{lo['lufs']:.1f} LUFS, target {target}", fix={"op": "gain_trim", "delta": target - lo["lufs"]})
    if lo["true_peak"] > tl["audio"]["true_peak"] + 0.3:
        _issue(issues, "true_peak_high", "high", f"true peak {lo['true_peak']:.1f} dBTP > {tl['audio']['true_peak']}", fix={"op": "gain_trim", "delta": -(lo["true_peak"] - tl["audio"]["true_peak"] + 0.5)})
    pcm = A.decode_mono(video, 48000)
    clips_n = int(np.sum(np.abs(pcm) >= 0.999))
    m["clipped_samples"] = clips_n
    if clips_n > 3:
        _issue(issues, "clipping", "high", f"{clips_n} clipped samples", fix={"op": "gain_trim", "delta": -2.0})

    # 4. cuts: energy at the edit, clicks, and cuts landing inside words ---------------------
    env = A.envelope_db(pcm, 48000)
    floor = A.noise_floor_db(env)
    speech = A.speech_level_db(env)
    m["noise_floor_db"] = round(floor, 1)
    cuts = cut_points(tl)
    d_all = np.abs(np.diff(pcm))
    ref_d = float(np.percentile(d_all, 99.5)) if len(d_all) else 1e-6
    for i, t in enumerate(cuts, 1):
        s = int(t * 48000)
        a, b = env[int(max(0, t - 0.03) * 100)], env[min(len(env) - 1, int((t + 0.03) * 100))]
        local = np.abs(np.diff(pcm[max(0, s - 240):s + 240]))
        click_db = 20 * np.log10(max(local.max() if len(local) else 1e-9, 1e-9) / max(ref_d, 1e-9))
        if max(a, b) > floor + 0.65 * (speech - floor) + 3:
            _issue(issues, "cut_in_speech", "high", f"cut {i} at {t:.2f}s lands on loud audio ({max(a, b):.0f} dB)", t=t,
                   fix={"op": "shift_cut", "cut": i})
        elif click_db > -6 and max(a, b) < floor + 15:
            _issue(issues, "cut_click", "medium", f"possible click at cut {i} ({t:.2f}s)", t=t, fix={"op": "xfade", "seconds": 0.025})
    # static check against original word extents
    an_dir = Path(analysis_dir) if analysis_dir else None
    if an_dir and (an_dir / "transcript.json").exists():
        words = read_json(an_dir / "transcript.json")["words"]
        for i, c in enumerate(tl["clips"]):
            for edge, name in ((c["src_in"], "in"), (c["src_out"], "out")):
                if (name == "in" and i == 0) or (name == "out" and i == len(tl["clips"]) - 1):
                    continue
                for w in words:
                    if w["start"] + 0.04 < edge < w["end"] - 0.04 and float(A.env_at(np.load(an_dir / "envelope.npy"), edge)) > floor + 10:
                        _issue(issues, "cut_inside_word", "high", f"clip {i} {name}-point {edge:.2f}s falls inside '{w['w']}' ({w['start']:.2f}-{w['end']:.2f})",
                               t=edge, fix={"op": "shift_cut", "cut": i if name == "in" else i + 1})
                        break

    # 5. captions: safe area, reading speed -------------------------------------------------
    cap_json = wd / "captions.json"
    cues = read_json(cap_json)["cues"] if cap_json.exists() else []
    if cues:
        capc = deep_merge(cfg["captions"], tl["captions"].get("style", {}))
        safe = capc["safe"]
        W, H = out["width"], out["height"]
        times = [(c["start"] + c["end"]) / 2 for c in cues[:: max(1, len(cues) // 8)]]
        bad = []
        for t, bb in _caption_geometry(wd / "captions.ass", W, H, times):
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            if x0 < W * safe["left"] - 2 or x1 > W * (1 - safe["right"]) + 2 or y0 < H * safe["top"] - 2 or y1 > H * (1 - safe["bottom"]) + 2:
                bad.append((t, bb))
        m["caption_boxes_checked"] = len(times)
        if bad:
            aw, ah = W * (1 - safe["left"] - safe["right"]), H * (1 - safe["top"] - safe["bottom"])
            need = min(min(aw / max(1, bb[2] - bb[0]), ah / max(1, bb[3] - bb[1])) for _, bb in bad)
            _issue(issues, "caption_outside_safe_area", "high", f"{len(bad)}/{len(times)} sampled cues leave the safe area (first at {bad[0][0]:.1f}s, box {bad[0][1]})",
                   t=bad[0][0], fix={"op": "caption_shrink", "factor": round(max(0.5, min(0.95, need * 0.94)), 3), "from": capc["size_frac"]})
        fast = [c for c in cues if len(c["text"].replace("\n", " ")) / max(0.2, c["end"] - c["start"]) > rc["max_cps"]]
        if fast:
            _issue(issues, "caption_too_fast", "low", f"{len(fast)} cues exceed {rc['max_cps']} chars/s", t=fast[0]["start"])

    # 6. zooms ------------------------------------------------------------------------------------
    for z in tl["video"]["zoom"]:
        ei = max(z["ease_in"], 1e-3)
        speed = 1.5 * (z["to"] - 1.0) / ei if z["ease_in"] > 0 else 0.0
        if z["to"] > rc["max_zoom"]:
            _issue(issues, "zoom_too_deep", "medium", f"clip {z['clip']} zoom {z['to']:.2f} > {rc['max_zoom']}", fix={"op": "zoom_soften", "clip": z["clip"], "factor": 0.5})
        elif speed > rc["max_zoom_speed_per_s"]:
            _issue(issues, "zoom_too_fast", "medium", f"clip {z['clip']} zoom moves at {speed:.2f}/s (max {rc['max_zoom_speed_per_s']})", fix={"op": "zoom_soften", "clip": z["clip"], "factor": 0.8, "ease": 1.5})
    # subject kept in frame on the rendered picture
    if info["has_video"] and tl["video"]["reframe"].get("backend") is not None or tl["video"]["zoom"]:
        try:
            fa = A.track_faces(video, sample_fps=2.0)
            m["output_face_rate"] = fa["detection_rate"]
            lost = [s for s in fa["samples"] if not s["box"]]
            edge = [s for s in fa["samples"] if s["box"] and (s["box"][0] < 0.01 or s["box"][1] < 0.005 or s["box"][0] + s["box"][2] > 0.99)]
            if tl["video"]["reframe"].get("face_detection_rate", 0) > 0.8 and len(lost) > 0.25 * len(fa["samples"]):
                _issue(issues, "subject_lost", "high", f"face not found in {len(lost)}/{len(fa['samples'])} sampled frames of the render", t=lost[0]["t"],
                       fix={"op": "zoom_soften", "clip": -1, "factor": 0.0})
            if edge:
                _issue(issues, "subject_cropped", "medium", f"face touches the frame edge in {len(edge)} samples", t=edge[0]["t"],
                       fix={"op": "zoom_soften", "clip": -1, "factor": 0.5})
        except PveError:
            pass

    # 7. mix: music vs voice, SFX density ---------------------------------------------------------------
    voice_stem, music_stem, sfx_stem = wd / "stem_voice.wav", wd / "stem_music.wav", wd / "stem_sfx.wav"
    if voice_stem.exists() and tl["audio"].get("music") and tl["audio"]["music"].get("file"):
        vx = A.decode_mono(voice_stem, 16000)
        mx = A.decode_mono(music_stem, 16000)
        n = min(len(vx), len(mx))
        venv = A.envelope_db(vx[:n])
        talk = venv > (A.noise_floor_db(venv) + 20)
        w = 160
        vs = np.sqrt(np.convolve(vx[:n] ** 2, np.ones(w) / w, "same"))[::160][:len(talk)]
        ms = np.sqrt(np.convolve(mx[:n] ** 2, np.ones(w) / w, "same"))[::160][:len(talk)]
        talk = talk[:len(vs)]
        if talk.sum() > 20:
            vm = 20 * np.log10(np.sqrt(np.mean(vs[talk] ** 2)) + 1e-9)
            mm = 20 * np.log10(np.sqrt(np.mean(ms[talk] ** 2)) + 1e-9)
            m["voice_over_music_db"] = round(float(vm - mm), 1)
            if vm - mm < rc["min_voice_over_music_db"]:
                _issue(issues, "music_masks_voice", "high", f"during speech the voice is only {vm - mm:.1f} dB above the music (need {rc['min_voice_over_music_db']})",
                       fix={"op": "music_down", "delta": rc["min_voice_over_music_db"] - (vm - mm) + 1.0})
    sf = [s for s in tl["audio"]["sfx"] if s.get("file")]
    per_min = len(sf) / max(1e-6, total / 60)
    m["sfx_per_min"] = round(per_min, 1)
    if per_min > rc["max_sfx_per_min"] and len(sf) > 1:
        _issue(issues, "sfx_excess", "medium", f"{per_min:.1f} effects/min (max {rc['max_sfx_per_min']})", fix={"op": "drop_sfx", "keep": int(rc["max_sfx_per_min"] * total / 60)})

    # 8. visual consistency across cuts -----------------------------------------------------------------------
    if cuts and info["has_video"]:
        ts = [x for t in cuts for x in (max(0.0, t - 0.12), min(total - 0.05, t + 0.12))]
        fr = _frames(video, ts)
        import cv2
        if len(fr) == len(ts):
            for k, t in enumerate(cuts):
                a, b = fr[2 * k], fr[2 * k + 1]
                la, lb = float(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).mean()) / 255, float(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).mean()) / 255
                ca, cb = a.reshape(-1, 3).mean(0), b.reshape(-1, 3).mean(0)
                if abs(la - lb) > 0.10 or float(np.abs((ca - cb)).max()) / 255 > 0.08:
                    _issue(issues, "visual_jump", "low", f"brightness/colour changes across the cut at {t:.2f}s (dL={la - lb:+.2f})", t=t)

    # 9. ASR on the render: words interrupted, caption sync ------------------------------------------------------------------------
    if asr and cues:
        lang = None
        tr = A.transcribe(video, model=model, language=lang, cache_dir=wd, vad=False)
        try:                       # the same word-time engine as the captions, otherwise the check only measures ASR bias
            tr = A.refine_alignment(video, tr)
            m["review_alignment"] = tr["alignment"]["engine"]
        except Exception:  # noqa: BLE001  (whisperx not installed or model unavailable)
            m["review_alignment"] = "whisper-native"
        asr_w = [(norm(w["w"]), w) for w in tr["words"] if norm(w["w"])]
        cap_w = [(norm(w["w"]), w) for c in cues for w in c["words"] if norm(w["w"])]
        sm = difflib.SequenceMatcher(None, [a for a, _ in asr_w], [a for a, _ in cap_w], autojunk=False)
        offs = []
        mism = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    offs.append(asr_w[i1 + k][1]["start"] - cap_w[j1 + k][1]["start"])
            elif tag in ("replace", "delete", "insert"):
                mism.append((asr_w[i1:i2], cap_w[j1:j2]))
        m["asr_words"], m["caption_words"] = len(asr_w), len(cap_w)
        m["asr_match_ratio"] = round(sm.ratio(), 3)
        if offs:
            med, p90 = float(np.median(offs)), float(np.percentile(np.abs(offs), 90))
            m["caption_offset_median_s"], m["caption_offset_p90_s"] = round(med, 3), round(p90, 3)
            if abs(med) > rc["caption_sync_tol_s"] or p90 > rc["caption_sync_tol_s"] * 2.5:
                _issue(issues, "caption_desync", "high", f"captions are {med * 1000:+.0f} ms off the audio (p90 {p90 * 1000:.0f} ms)",
                       fix={"op": "caption_offset", "delta": med})
        for a, c in mism:
            if not a or not c:
                continue
            txt_a, txt_c = " ".join(x for x, _ in a), " ".join(x for x, _ in c)
            near = min(cuts, key=lambda q: abs(q - a[0][1]["start"])) if cuts else None
            if near is not None and abs(near - a[0][1]["start"]) < 0.5 and difflib.SequenceMatcher(None, txt_a, txt_c).ratio() > 0.4:
                _issue(issues, "word_interrupted", "high", f"around cut at {near:.2f}s the audio is heard as '{txt_a}' but the script word is '{txt_c}'",
                       t=near, fix={"op": "shift_cut", "cut": cuts.index(near) + 1, "widen": True})
            elif difflib.SequenceMatcher(None, txt_a, txt_c).ratio() < 0.6:
                _issue(issues, "caption_text_mismatch", "low", f"caption '{txt_c}' vs audio '{txt_a}'", t=c[0][1]["start"])
        low = read_json(cap_json).get("review", [])
        lowc = [r for r in low if r["low_confidence_words"]]
        if lowc:
            _issue(issues, "caption_proofread", "low", f"{len(lowc)} cues contain low-confidence words (proofread): " +
                   "; ".join(f"{r['start']:.1f}s {r['low_confidence_words']}" for r in lowc[:4]))
    # 10. the user's own ffmpeg-skill tools: platform compliance + a contact sheet with safe-zone guides
    from . import adapters
    plat = cfg.get("platform")
    if plat and not draft:
        pc = adapters.platform_check(video, plat)
        if pc.get("available"):
            m["ffmpeg_skill_check"] = pc["doc"] if isinstance(pc["doc"], dict) else {}
            if pc["exit"] == 1:
                _issue(issues, "platform_check_failed", "medium", f"ffmpeg-skill check.py --platform {plat} reports FAIL rows (see metrics.ffmpeg_skill_check)")
        sheet = wd / "review_contact_sheet.png"
        cs = adapters.contact_sheet(video, sheet, plat)
        if cs.get("available") and sheet.exists():
            m["contact_sheet"] = str(sheet)
    sev = {i["severity"] for i in issues}
    verdict = "fail" if "high" in sev else "warn" if sev else "pass"
    return {"verdict": verdict, "metrics": m, "issues": issues, "video": str(video)}


# --------------------------------------------------------------------- fixes ----
def _nearest_silence(env: np.ndarray, t: float, direction: int, max_dist: float = 0.8, margin_db: float = 9.0, min_len: int = 4) -> float | None:
    """Walk from ``t`` (direction -1 = earlier, +1 = later) to the nearest run of >= min_len quiet frames; return its quietest point."""
    floor = A.noise_floor_db(env)
    i = int(t / 0.01)
    lim = int(max_dist / 0.01)
    k = 0
    while 0 <= i + direction * k < len(env) and k <= lim:
        j = i + direction * k
        seg = env[j:j + min_len] if direction > 0 else env[max(0, j - min_len + 1):j + 1]
        if len(seg) == min_len and seg.max() < floor + margin_db:
            a = (j if direction > 0 else j - min_len + 1)
            return (a + int(np.argmin(seg))) / 100.0
        k += 1
    return None


def _quietest_shift(env: np.ndarray, t: float, span: float = 0.10) -> float:
    i0, i1 = int(max(0, t - span) * 100), int(min(len(env) - 1, t + span) * 100)
    seg = np.convolve(env[i0:i1 + 1], np.ones(3) / 3, "same")
    return (i0 + int(np.argmin(seg))) / 100.0


def apply_fixes(tl: dict, issues: list[dict], analysis_dir: str | Path | None, applied: set) -> list[str]:
    log: list[str] = []
    env = np.load(Path(analysis_dir) / "envelope.npy") if analysis_dir and (Path(analysis_dir) / "envelope.npy").exists() else None
    ov = tl.setdefault("cfg_overrides", {})
    for iss in issues:
        f = iss.get("fix")
        if not f:
            continue
        op = f["op"]
        key = (op, f.get("cut"), f.get("clip"))
        if key in applied and op not in ("gain_trim", "music_down", "caption_offset", "caption_shrink"):
            continue
        if op == "gain_trim":
            tl["audio"]["gain_trim_db"] = round(tl["audio"].get("gain_trim_db", 0.0) + f["delta"], 2)
            log.append(f"gain trim {f['delta']:+.2f} dB")
        elif op == "music_down" and tl["audio"].get("music"):
            tl["audio"]["music"]["rel_lufs"] = round(tl["audio"]["music"].get("rel_lufs", -11.0) - f["delta"], 1)
            log.append(f"music {-f['delta']:+.1f} dB")
        elif op == "drop_sfx":
            sf = sorted(tl["audio"]["sfx"], key=lambda s: (s.get("priority", 5), s["t_out"]))
            keep = {id(s) for s in sf[:max(0, f["keep"])]}
            n0 = len(tl["audio"]["sfx"])
            tl["audio"]["sfx"] = [s for s in tl["audio"]["sfx"] if id(s) in keep]
            log.append(f"dropped {n0 - len(tl['audio']['sfx'])} sfx")
        elif op == "xfade":
            tl["audio"]["voice"]["xfade_s"] = f["seconds"]
            log.append(f"audio crossfade {f['seconds'] * 1000:.0f} ms")
        elif op == "caption_offset":
            # delta = median(asr_start - caption_start): moving the captions by +delta aligns them with the audio
            tl["captions"]["offset_s"] = round(tl["captions"].get("offset_s", 0.0) + f["delta"], 3)
            log.append(f"captions shifted {f['delta'] * 1000:+.0f} ms")
        elif op == "caption_shrink":
            st = tl["captions"].setdefault("style", {})
            st["size_frac"] = round(st.get("size_frac", f["from"]) * f["factor"], 4)
            log.append(f"caption font x{f['factor']} (size {st['size_frac']})")
        elif op == "zoom_soften":
            for z in tl["video"]["zoom"]:
                if f["clip"] in (-1, z["clip"]):
                    z["to"] = round(1 + (z["to"] - 1) * f["factor"], 3)
                    z["from"] = min(z["from"], z["to"])
                    z["ease_in"] = round(z["ease_in"] * f.get("ease", 1.0), 3)
            if f["factor"] == 0.0:
                tl["video"]["zoom"] = [z for z in tl["video"]["zoom"] if z["kind"] == "jumpcut_punch" and False]
            log.append(f"zoom softened (clip {f['clip']})")
        elif op == "crf_down":
            r = ov.setdefault("render", {})
            from .config import load
            r["crf"] = (r.get("crf") or 17) - f["by"]
            log.append(f"crf {r['crf']}")
        elif op == "trim_edge":
            c = tl["clips"][0] if f["side"] == "start" else tl["clips"][-1]
            if f["side"] == "start":
                c["src_in"] = round(c["src_in"] + f["seconds"] + 0.05, 3)
            else:
                c["src_out"] = round(c["src_out"] - f["seconds"] - 0.05, 3)
            log.append(f"trimmed {f['seconds']:.2f}s black at {f['side']}")
        elif op == "shift_cut":
            i = f["cut"]                                   # cut i sits between clip i-1 and clip i
            if 1 <= i < len(tl["clips"]):
                a, b = tl["clips"][i - 1], tl["clips"][i]
                if f.get("widen") or env is None:
                    a["src_out"] = round(min(a["src_out"] + 0.06, b["src_in"] - 0.02), 3)
                    b["src_in"] = round(max(b["src_in"] - 0.06, a["src_out"] + 0.02), 3)
                    log.append(f"cut {i}: handles +60 ms each side")
                else:
                    # an out-point inside a word moves LATER to the silence after it; an in-point moves EARLIER to the silence before it
                    na = _nearest_silence(env, a["src_out"], +1) or _quietest_shift(env, a["src_out"])
                    nb = _nearest_silence(env, b["src_in"], -1) or _quietest_shift(env, b["src_in"])
                    na = min(na, b["src_out"] - 0.3)
                    nb = max(nb, na + 0.03)
                    a["src_out"], b["src_in"] = round(max(a["src_in"] + 0.2, na), 3), round(min(b["src_out"] - 0.2, nb), 3)
                    log.append(f"cut {i}: moved to the nearest silence ({a['src_out']:.2f}/{b['src_in']:.2f})")
        applied.add(key)
    return log


def fix_loop(tl: dict, cfg: dict, out: Path, workdir: Path, *, max_attempts: int = 3, model: str = "small", asr: bool = True,
             analysis_dir: str | Path | None = None, draft: bool = False) -> dict[str, Any]:
    from .render import render
    attempts, applied = [], set()
    res: dict = {}
    for k in range(max_attempts + 1):
        rep = render(tl, cfg, out, workdir, draft=draft)
        res = review(tl, cfg, out, workdir, asr=asr, model=model, analysis_dir=analysis_dir, draft=draft)
        entry = {"attempt": k, "verdict": res["verdict"], "issues": [(i["kind"], i["severity"], i["message"]) for i in res["issues"]], "render_s": rep["seconds"]}
        fixable = [i for i in res["issues"] if i.get("fix") and i["severity"] in ("high", "medium")]
        if not fixable or k == max_attempts:
            attempts.append(entry)
            break
        entry["fixes"] = apply_fixes(tl, fixable, analysis_dir, applied)
        attempts.append(entry)
        tl["review"].append({"attempt": k, "fixes": entry["fixes"]})
        if not entry["fixes"]:
            break
    return {"timeline": tl, "attempts": attempts, "final_review": res}
