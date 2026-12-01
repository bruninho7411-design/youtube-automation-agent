"""Timeline -> file. The source is only ever opened for reading."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import audio as AU
from . import captions as CAP
from . import visual as VIS
from .timeline import clip_offsets, reconcile, require_valid, total_duration
from .util import PveError, ffmpeg_bin, probe, run, write_json


def quantize_clips(tl: dict) -> None:
    """Snap clip edges to the output frame grid so audio and picture have identical lengths."""
    fps = float(tl["output"]["fps"])
    q = lambda t: round(t * fps) / fps  # noqa: E731
    prev = 0.0
    for c in tl["clips"]:
        c["src_in"] = round(max(q(c["src_in"]), prev), 5)
        c["src_out"] = round(max(q(c["src_out"]), c["src_in"] + 1 / fps), 5)
        prev = c["src_out"]
    for z in tl["video"]["zoom"]:
        pass


def pick_encoder(cfg: dict) -> str:
    want = cfg["render"]["encoder"]
    if want != "auto":
        return want
    from .doctor import _nvenc_works, _nvidia_smi
    if _nvidia_smi().get("present"):
        for e in ("hevc_nvenc", "h264_nvenc"):
            if _nvenc_works(e):
                return e
    return "libx264"


def video_args(enc: str, cfg: dict, draft: bool) -> list[str]:
    r = cfg["render"]
    common = ["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
              "-color_range", "tv"]
    if enc == "libx264":
        return ["-c:v", "libx264", "-crf", str(24 if draft else r["crf"]), "-preset", "veryfast" if draft else r["preset"],
                "-profile:v", "high", "-x264-params", "aq-mode=3"] + common
    if enc in ("h264_nvenc", "hevc_nvenc"):
        a = ["-c:v", enc, "-preset", "p4" if draft else "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(28 if draft else r["nvenc_cq"]),
             "-b:v", "0", "-spatial_aq", "1", "-temporal_aq", "1", "-rc-lookahead", "32"]
        if enc == "hevc_nvenc":
            a += ["-tag:v", "hvc1"]
        return a + common
    if enc == "libx265":
        return ["-c:v", "libx265", "-crf", str(30 if draft else 20), "-preset", "medium", "-tag:v", "hvc1"] + common
    raise PveError(f"unknown encoder {enc}")


def render(tl: dict, cfg: dict, out_path: str | Path, workdir: str | Path, *, draft: bool = False,
           music_lufs_hint: float | None = None) -> dict[str, Any]:
    t_start = time.time()
    quantize_clips(tl)
    tl.setdefault("provenance", {}).setdefault("notes", []).extend(reconcile(tl))
    require_valid(tl)
    from .util import deep_merge
    cfg = deep_merge(cfg, tl.get("cfg_overrides", {}))
    out_path, wd = Path(out_path), Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    src = tl["source"]["path"]
    if Path(out_path).resolve() == Path(src).resolve():
        raise PveError("refusing to overwrite the source file")
    quantize_clips(tl)
    total = total_duration(tl)
    scale = cfg["render"]["draft_scale"] if draft else 1.0
    report: dict[str, Any] = {"draft": draft, "steps": {}}

    # 1. clean audio (cached by engine) --------------------------------------
    an = tl.get("analysis", {})
    snr = (an["speech_level_db"] - an["noise_floor_db"]) if "speech_level_db" in an and "noise_floor_db" in an else None
    eng = AU.choose_denoiser(tl["audio"]["voice"].get("denoise", "auto"), snr)
    clean = wd / f"audio_clean_{eng}.wav"
    if not clean.exists():
        t0 = time.time()
        floor = tl.get("analysis", {}).get("noise_floor_db", -55.0)
        used = AU.denoise(src, clean, eng, floor)
        report["steps"]["denoise"] = {"engine": used, "snr_db": None if snr is None else round(snr, 1), "s": round(time.time() - t0, 1)}
    else:
        report["steps"]["denoise"] = {"engine": eng, "cached": True}

    # 2. captions ----------------------------------------------------------------
    ass_path = None
    if tl["captions"]["enabled"]:
        cap = CAP.build(tl, cfg)
        ass_path = wd / "captions.ass"
        ass_path.write_text(cap["ass"], encoding="utf-8")
        (wd / "captions.srt").write_text(cap["srt"], encoding="utf-8")
        write_json(wd / "captions.json", {"cues": cap["cues"], "review": cap["review"], "style": cap["style"]})
        report["steps"]["captions"] = {"cues": len(cap["cues"]), "review_items": len(cap["review"])}

    # 3. audio mix -----------------------------------------------------------------
    vg, _ = AU.voice_graph(tl, "0:a")
    voice_wav = wd / "stem_voice_raw.wav"
    run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(clean), "-filter_complex", vg, "-map", "[voice]", "-ar", "48000",
         "-c:a", "pcm_f32le", str(voice_wav)])
    v_l = AU.measure_loudness(voice_wav)
    music = tl["audio"].get("music")
    inputs: list[str] = ["-i", str(voice_wav)]
    music_idx = None
    music_lufs = None
    if music and music.get("file") and Path(music["file"]).exists():
        music_lufs = AU.measure_loudness(music["file"])["lufs"]
        inputs += ["-i", str(music["file"])]
        music_idx = 1
    sfx = [s for s in tl["audio"]["sfx"] if s.get("file") and Path(s["file"]).exists()]
    first_sfx = 1 + (1 if music_idx else 0)
    for s in sfx:
        inputs += ["-i", str(s["file"])]
    # the voice stem is itself an input: re-label it as [voice] for the mix graph
    mg = "[0:a]anull[voice];\n" + AU.mix_graph(tl, total, v_l["lufs"], music_lufs, sfx, music_idx, first_sfx, cfg)
    mix_wav, mus_wav, sfx_wav, voice_stem = wd / "mix_raw.wav", wd / "stem_music.wav", wd / "stem_sfx.wav", wd / "stem_voice.wav"
    run([ffmpeg_bin(), "-v", "error", "-y", *inputs, "-filter_complex", mg, "-map", "[mix]", "-c:a", "pcm_f32le", "-ar", "48000", str(mix_wav),
         "-map", "[music_stem]", "-c:a", "pcm_f32le", "-ar", "48000", str(mus_wav),
         "-map", "[sfx_stem]", "-c:a", "pcm_f32le", "-ar", "48000", str(sfx_wav),
         "-map", "[voice_stem]", "-c:a", "pcm_f32le", "-ar", "48000", str(voice_stem)])
    final_wav = wd / "mix_master.wav"
    lo = AU.apply_loudness(mix_wav, final_wav, tl["audio"]["target_lufs"] + tl["audio"].get("gain_trim_db", 0.0), tl["audio"]["true_peak"])
    report["steps"]["audio"] = {"voice_lufs": round(v_l["lufs"], 2), "master": lo["after"], "gain_db": lo["gain_db"],
                                "sfx_mixed": len(sfx), "music": bool(music_idx)}

    # 4. picture -------------------------------------------------------------------
    cf = VIS.color_filter(tl["video"].get("color"))
    fonts = cfg["captions"].get("fonts_dir")
    graph, vlabel = VIS.build_video_graph(tl, cfg, scale=scale, ass_path=str(ass_path) if ass_path else None,
                                          fonts_dir=fonts, color_filter=cf)
    (wd / "video_graph.txt").write_text(graph, encoding="utf-8")
    enc = pick_encoder(cfg)
    vid = wd / "video_only.mp4"

    def encode(e: str) -> None:
        run([ffmpeg_bin(), "-v", "error", "-y", "-i", src, "-filter_complex_script", str(wd / "video_graph.txt"),
             "-map", f"[{vlabel}]", *video_args(e, cfg, draft), "-an", "-fps_mode", "passthrough",
             "-movflags", "+faststart", str(vid)], timeout=14400)
    t0 = time.time()
    try:
        encode(enc)
    except PveError:
        if enc == "libx264":
            raise
        report["steps"]["encoder_fallback"] = f"{enc} failed, used libx264"
        enc = "libx264"
        encode(enc)
    report["steps"]["video"] = {"encoder": enc, "s": round(time.time() - t0, 1), "filtergraph": str(wd / "video_graph.txt")}

    # 5. mux -------------------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(vid), "-i", str(final_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
         "-c:a", "aac", "-b:a", cfg["render"]["audio_bitrate"], "-ar", "48000", "-ac", "2",
         "-movflags", "+faststart", str(out_path)])
    info = probe(out_path)
    report.update(output=str(out_path), duration=round(info["duration"], 3), expected_duration=round(total, 3),
                  size=f"{info['width']}x{info['height']}", seconds=round(time.time() - t_start, 1),
                  stems={"voice": str(voice_stem), "music": str(mus_wav), "sfx": str(sfx_wav), "mix": str(final_wav)})
    write_json(wd / "render_report.json", report)
    return report
