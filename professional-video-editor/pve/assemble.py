"""Piece-based assembler for multi-shot edits from a large / HDR source (action cuts, stop-motion holds).

Why a second renderer: ``render.py`` builds ONE filtergraph from one input, which is right for talking heads. A 5-minute
4K HDR phone clip cut into 40 distant moments would make FFmpeg buffer enormous amounts of 4K frames. Here every clip
is rendered on its own (seek, decode only what is needed, tone-map, scale), then the pieces are joined, so memory stays small
and every cut is frame exact (integer frame counts at the output fps).

Timeline extensions understood here (all optional, the base schema is unchanged):
  clips[i].kind    "talk" | "action" | "hold"      ("hold" = one source frame held: the stop-motion state change)
  clips[i].zoom    [from, to]                      slow push over the clip (1.0 = none)
  clips[i].transition_in  {"type": "dissolve", "frames": 8}
  clips[i].audio   {"gain_db": -6, "voice": true}  voice=false skips the voice chain (natural sounds only)
  audio.sfx[k]     {"clip": i, "at": seconds_into_clip, "file": ..., "gain_db": ..., "peak_s": offset of the transient in the file}
  overlays[k]      {"type": "title", "image": png, "t0": s, "t1": s, "fade": s}   (output time)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from . import audio as AU
from .util import PveError, ffmpeg_bin, probe, run, write_json

FPS = 30
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}


def is_hdr(src: str) -> bool:
    cp = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer", "-of", "default=nw=1:nk=1", src])
    return cp.stdout.decode().strip() in HDR_TRANSFERS


def tonemap_chain(hdr: bool, size: tuple[int, int] | None, grade: str | None, color: dict | None = None) -> str:
    """Source -> delivery colour. ``color``:
       {"mode": "sdr", "tonemap": "hable", "npl": 203}  HLG/PQ -> BT.709 with HLG reference white (203 nits) at SDR 100 %:
                                                        mid-tones (skin) keep the camera's contrast, only highlights roll off.
       {"mode": "sdr", "tonemap": "mobius", "npl": 1000} the old default: darkens and flattens skin (rejected by a client).
       {"mode": "hdr"}                                    keep HLG/BT.2020 10-bit untouched (only resize).
    No grade is applied unless ``grade`` is given explicitly."""
    color = color or {"mode": "sdr", "tonemap": "hable", "npl": 203}
    parts = []
    if hdr and color.get("mode") == "hdr":
        if size:
            parts.append(f"zscale=w={size[0]}:h={size[1]}:filter=lanczos")
        parts.append("format=yuv420p10le")
        return ",".join(parts)
    if hdr:
        rs = f"w={size[0]}:h={size[1]}:filter=lanczos:" if size else ""
        parts += [f"zscale={rs}t=linear:npl={color.get('npl', 203)}", "format=gbrpf32le", "zscale=p=bt709",
                  f"tonemap=tonemap={color.get('tonemap', 'hable')}:desat=0", "zscale=t=bt709:m=bt709:r=tv"]
    elif size:
        parts.append(f"scale={size[0]}:{size[1]}:flags=lanczos")
    parts.append("format=yuv420p")
    if grade:
        parts.append(grade)
    return ",".join(parts)


def _color_tags(hdr_out: bool) -> list[str]:
    if hdr_out:
        return ["-pix_fmt", "yuv420p10le", "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-color_range", "tv"]
    return ["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def _zexpr(z0: float, z1: float, dur: float) -> str:
    x = f"clip(t/{dur:.4f},0,1)"
    return f"({z0:.5f}+({z1 - z0:.5f})*({x}*{x}*(3-2*{x})))"


def render_piece(src: str, hdr: bool, clip: dict, idx: int, out: Path, W: int, H: int, grade: str | None, crf: int = 11,
                 color: dict | None = None, lossless: bool = True) -> dict:
    n = max(1, round((clip["src_out"] - clip["src_in"]) * FPS))
    dur = n / FPS
    kind = clip.get("kind", "talk")
    z0, z1 = clip.get("zoom", [1.0, 1.0])
    ss = f"{clip['src_in']:.4f}"
    if kind == "hold":
        vf = f"fps={FPS},{tonemap_chain(hdr, (W, H), grade, color)},trim=end_frame=1,loop=loop={n - 1}:size=1:start=0,setpts=N/({FPS}*TB)"
        if abs(z1 - z0) > 1e-6:
            raise PveError("a held frame cannot zoom")
    elif abs(z1 - z0) > 1e-6 or z0 != 1.0:
        zz = _zexpr(z0, z1, dur)
        # scale straight from the master (never upscale), crop to the frame, then tone-map: sharp and sub-pixel smooth
        vf = (f"fps={FPS},scale=w='2*trunc({W}*{zz}/2)':h='2*trunc({H}*{zz}/2)':eval=frame:flags=lanczos,"
              f"crop={W}:{H}:x='(iw-{W})/2':y='(ih-{H})/2',{tonemap_chain(hdr, None, grade, color)}")
    else:
        vf = f"fps={FPS},{tonemap_chain(hdr, (W, H), grade, color)}"
    au = clip.get("audio", {})
    g = au.get("gain_db", 0.0)
    af = f"atrim=end={dur:.5f},asetpts=PTS-STARTPTS,volume={g}dB,apad=whole_dur={dur:.5f},afade=t=in:st=0:d=0.006,afade=t=out:st={max(0, dur - 0.006):.5f}:d=0.006"
    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-ss", ss, "-i", src, "-vf", vf, "-af", af, "-frames:v", str(n), "-r", str(FPS),
           *(["-c:v", "ffv1", "-level", "3", "-g", "1"] if lossless else ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast"]),
           *_color_tags(hdr and (color or {}).get("mode") == "hdr"),
           "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(out)]
    run(cmd, timeout=3600)
    return {"frames": n, "dur": dur, "file": str(out)}


def output_offsets(tl: dict, frames: list[int]) -> list[float]:
    """Output start time of each clip, accounting for dissolve overlaps."""
    offs, t = [], 0.0
    for i, c in enumerate(tl["clips"]):
        tr = c.get("transition_in")
        if i > 0 and tr and tr.get("type") == "dissolve":
            t -= tr["frames"] / FPS
        offs.append(t)
        t += frames[i] / FPS
    return offs


def assemble(tl: dict, cfg: dict, workdir: str | Path, out_path: str | Path, *, draft: bool = False, grade: str | None = None,
             color: dict | None = None) -> dict[str, Any]:
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    src = tl["source"]["path"]
    if Path(out_path).resolve() == Path(src).resolve():
        raise PveError("refusing to overwrite the source file")
    W, H = (540, 960) if draft else (tl["output"]["width"], tl["output"]["height"])
    hdr = is_hdr(src)
    pieces = []
    for i, c in enumerate(tl["clips"]):
        p = wd / f"piece_{i:03d}.mkv"
        key = json.dumps([c, W, H, grade, hdr, color, "ffv1"], sort_keys=True)
        marker = p.with_suffix(".key")
        if p.exists() and marker.exists() and marker.read_text() == key:
            n = max(1, round((c["src_out"] - c["src_in"]) * FPS))
            pieces.append({"frames": n, "dur": n / FPS, "file": str(p), "cached": True})
            continue
        pieces.append(render_piece(src, hdr, c, i, p, W, H, grade, color=color))
        marker.write_text(key)
    frames = [p["frames"] for p in pieces]
    offs = output_offsets(tl, frames)
    total = offs[-1] + frames[-1] / FPS

    # ---- join: hard cuts via concat, dissolves via xfade / acrossfade --------------------------------
    inputs = []
    for p in pieces:
        inputs += ["-i", p["file"]]
    groups, cur = [], [0]
    for i in range(1, len(pieces)):
        tr = tl["clips"][i].get("transition_in")
        if tr and tr.get("type") == "dissolve":
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    glen = [sum(frames[i] for i in idxs) / FPS for idxs in groups]
    fc = []
    for g, idxs in enumerate(groups):
        fc.append("".join(f"[{i}:v]" for i in idxs) + f"concat=n={len(idxs)}:v=1:a=0[gv{g}]")
    vcur, length = "gv0", glen[0]
    for g in range(1, len(groups)):
        d = tl["clips"][groups[g][0]]["transition_in"]["frames"] / FPS
        fc.append(f"[{vcur}][gv{g}]xfade=transition=fade:duration={d:.4f}:offset={length - d:.4f}[xv{g}]")
        vcur, length = f"xv{g}", length - d + glen[g]
    vlast, k = vcur, len(pieces)
    for o_i, o in enumerate(tl.get("overlays", [])):
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{o['t1'] + 0.5:.3f}", "-i", o["image"]]
        f = o.get("fade", 0.5)
        sc = f"scale={W}:{H}," if draft else ""
        conv = ("zscale=transferin=iec61966-2-1:primariesin=bt709:t=arib-std-b67:p=bt2020:npl=203,format=rgba," if (hdr and (color or {}).get("mode") == "hdr") else "")
        fc.append(f"[{k}:v]{sc}{conv}format=rgba,fade=t=in:st={o['t0']:.3f}:d={f}:alpha=1,fade=t=out:st={o['t1'] - f:.3f}:d={f}:alpha=1[ov{o_i}]")
        fc.append(f"[{vlast}][ov{o_i}]overlay=0:0:eof_action=pass:format=auto[ovo{o_i}]")
        vlast, k = f"ovo{o_i}", k + 1
    fc.append(f"[{vlast}]format=yuv420p[vout]")
    vid, aud = wd / "video_joined.mp4", wd / "audio_joined.wav"
    hdr_out = hdr and (color or {}).get("mode") == "hdr"
    rc = cfg["render"]
    if hdr_out:
        venc = ["-c:v", "libx265", "-preset", "slow" if not draft else "fast", "-crf", str(rc.get("crf_hdr", 16)), "-tag:v", "hvc1",
                "-x265-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:aq-mode=3:no-sao=1"]
    else:
        venc = ["-c:v", "libx264", "-crf", str(24 if draft else rc["crf"]), "-preset", "veryfast" if draft else rc["preset"]]
        if rc.get("tune"):
            venc += ["-tune", rc["tune"]]
    fc[-1] = fc[-1].replace("format=yuv420p[vout]", f"format={'yuv420p10le' if hdr_out else 'yuv420p'}[vout]")
    (wd / "join_graph.txt").write_text(";\n".join(fc), encoding="utf-8")
    run([ffmpeg_bin(), "-v", "error", "-y", *inputs, "-filter_complex_script", str(wd / "join_graph.txt"), "-map", "[vout]", "-an", "-r", str(FPS),
         *venc, *_color_tags(hdr_out), "-movflags", "+faststart", str(vid)], timeout=14400)
    a_inputs = []
    for p in pieces:
        a_inputs += ["-i", p["file"]]
    afc = []
    for g, idxs in enumerate(groups):
        afc.append("".join(f"[{i}:a]" for i in idxs) + f"concat=n={len(idxs)}:v=0:a=1[ga{g}]" if len(idxs) > 1 else f"[{idxs[0]}:a]anull[ga{g}]")
    acur = "ga0"
    for g in range(1, len(groups)):
        d = tl["clips"][groups[g][0]]["transition_in"]["frames"] / FPS
        afc.append(f"[{acur}][ga{g}]acrossfade=d={d:.4f}:c1=qsin:c2=qsin[xa{g}]")
        acur = f"xa{g}"
    (wd / "audio_graph.txt").write_text(";\n".join(afc), encoding="utf-8")
    run([ffmpeg_bin(), "-v", "error", "-y", *a_inputs, "-filter_complex_script", str(wd / "audio_graph.txt"), "-map", f"[{acur}]",
         "-c:a", "pcm_f32le", "-ar", "48000", str(aud)], timeout=3600)

    # ---- sound: voice chain on the joined track + SFX placed on exact frames ---------------------------
    chain = AU.voice_chain({"highpass_hz": 70, "presence_db": 1.2, "deess": True,
                            "comp": {"threshold_db": -22, "ratio": 2.2, "attack_ms": 15, "release_ms": 160, "makeup_db": 2}})
    sfx = []
    for s in tl["audio"].get("sfx", []):
        if not s.get("file") or not Path(s["file"]).exists():
            continue
        t = offs[s["clip"]] + s["at"] - s.get("peak_s", 0.0)
        sfx.append({**s, "t_out": round(t, 4)})
    mix_in = ["-i", str(aud)]
    vc = tl["audio"].get("voice_chain", True)
    parts = [f"[0:a]{chain if vc else 'anull'}[voice]"]
    labs = ["[voice]"]
    for j, s in enumerate(sfx):
        mix_in += ["-i", s["file"]]
        ms = max(0, int(round(s["t_out"] * 1000)))
        pre = "atrim=duration=2.5,asetpts=PTS-STARTPTS,"
        parts.append(f"[{j + 1}:a]{pre}volume={s.get('gain_db', -12)}dB,adelay={ms}|{ms}[sx{j}]")
        labs.append(f"[sx{j}]")
    parts.append("".join(labs) + f"amix=inputs={len(labs)}:normalize=0:dropout_transition=0,apad=whole_dur={total:.3f},atrim=duration={total:.3f}[mix]")
    mixed = wd / "audio_mix.wav"
    run([ffmpeg_bin(), "-v", "error", "-y", *mix_in, "-filter_complex", ";".join(parts), "-map", "[mix]", "-c:a", "pcm_f32le", "-ar", "48000", str(mixed)])
    master = wd / "audio_master.wav"
    lo = AU.apply_loudness(mixed, master, tl["audio"].get("target_lufs", -14.0) + tl["audio"].get("gain_trim_db", 0.0), tl["audio"].get("true_peak", -1.5))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(vid), "-i", str(master), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
         "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", str(out_path)])
    info = probe(out_path)
    rep = {"output": str(out_path), "duration": round(info["duration"], 3), "expected": round(total, 3), "size": f"{info['width']}x{info['height']}",
           "hdr_source": hdr, "pieces": len(pieces), "sfx_placed": [{"clip": s["clip"], "t_out": s["t_out"]} for s in sfx], "loudness": lo["after"],
           "clip_offsets": [round(o, 4) for o in offs]}
    write_json(wd / "assemble_report.json", rep)
    return rep
