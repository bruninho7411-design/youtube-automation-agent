"""Audio layer: denoise, voice chain, ducked music, sparse SFX, loudness.

The user's own sound libraries are *inputs*: the planner emits requests
(category / query / time) and any file the agent or the user supplies is mixed
here. Nothing in this module downloads or generates audio."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .util import PveError, ffmpeg_bin, run, which


# ------------------------------------------------------------ measuring ----
def measure_loudness(path: str | Path, start: float | None = None, dur: float | None = None) -> dict[str, float]:
    """Integrated loudness (LUFS), true peak (dBTP), LRA via ffmpeg's loudnorm analysis."""
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-vn", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"]
    cp = subprocess.run(cmd, capture_output=True)
    txt = cp.stderr.decode("utf-8", "replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", txt, re.S)
    if not m:
        raise PveError("loudness measurement failed:\n" + txt[-600:])
    d = json.loads(m.group(0))
    f = lambda k: float(d[k]) if d[k] not in ("-inf", "inf") else (-70.0 if "-" in str(d[k]) else 0.0)  # noqa: E731
    return {"lufs": f("input_i"), "true_peak": f("input_tp"), "lra": f("input_lra"), "threshold": f("input_thresh")}


# ------------------------------------------------------------- denoise ----
def choose_denoiser(pref: str, snr_db: float | None = None) -> str:
    """``auto`` is decided by the MEASURED speech-to-room-tone ratio (benchmarks/BENCHMARKS.md):
    clean studio audio (>= 38 dB) is left alone because any denoiser only adds artefacts there;
    noisier audio gets DeepFilterNet when installed (far better than FFT/NLM filters at 12 dB SNR), else afftdn."""
    if pref != "auto":
        return pref
    if snr_db is not None and snr_db >= 38.0:
        return "none"
    return "deepfilter" if which("deep-filter", "PVE_DEEPFILTER") else "afftdn"


def denoise(src: str | Path, dst: str | Path, engine: str, floor_db: float = -55.0) -> str:
    """Write a 48 kHz float WAV of the source audio, denoised. Returns the engine actually used."""
    src, dst = str(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    base = [ffmpeg_bin(), "-v", "error", "-nostdin", "-y", "-i", src, "-vn"]
    if engine == "deepfilter":
        exe = which("deep-filter", "PVE_DEEPFILTER")
        tmp = dst.with_name(dst.stem + ".in48.wav")
        run(base + ["-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(tmp)])
        outdir = dst.with_name(dst.stem + "_df")
        shutil.rmtree(outdir, ignore_errors=True)
        outdir.mkdir()
        run([exe, "-o", str(outdir), str(tmp)], timeout=3600)
        produced = next(outdir.glob("*.wav"))
        run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(produced), "-c:a", "pcm_f32le", str(dst)])
        tmp.unlink(missing_ok=True)
        shutil.rmtree(outdir, ignore_errors=True)
        return "deepfilter"
    if engine == "arnndn":
        model = os.environ.get("PVE_RNNOISE_MODEL")
        if not model or not Path(model).exists():
            raise PveError("arnndn needs a model file: set PVE_RNNOISE_MODEL=<path to .rnnn>")
        run(base + ["-af", f"arnndn=m='{model}'", "-ar", "48000", "-c:a", "pcm_f32le", str(dst)])
        return "arnndn"
    if engine == "afftdn":
        nf = max(-80.0, min(-20.0, floor_db))
        run(base + ["-af", f"afftdn=nr=14:nf={nf:.0f}:tn=1:nt=w", "-ar", "48000", "-c:a", "pcm_f32le", str(dst)])
        return "afftdn"
    if engine == "none":
        run(base + ["-ar", "48000", "-c:a", "pcm_f32le", str(dst)])
        return "none"
    raise PveError(f"unknown denoise engine: {engine}")


# --------------------------------------------------------- voice graph ----
def voice_chain(v: dict) -> str:
    comp = v["comp"]
    parts = [f"highpass=f={v['highpass_hz']}", "equalizer=f=250:t=q:w=1.0:g=-1.5"]
    if v.get("presence_db"):
        parts.append(f"equalizer=f=3500:t=q:w=1.2:g={v['presence_db']}")
    if v.get("deess"):
        parts.append("deesser=i=0.35:m=0.5:f=0.5:s=o")
    parts.append(f"acompressor=threshold={comp['threshold_db']}dB:ratio={comp['ratio']}:attack={comp['attack_ms']}:"
                 f"release={comp['release_ms']}:makeup={comp['makeup_db']}dB")
    return ",".join(parts)


def voice_graph(tl: dict, in_label: str = "0:a") -> tuple[str, str]:
    """Clips -> overlapped (cross-faded) concatenation -> voice chain. Length is preserved exactly."""
    x = float(tl["audio"]["voice"].get("xfade_s", 0.012))
    clips = tl["clips"]
    n = len(clips)
    parts = [f"[{in_label}]asplit={n}" + "".join(f"[s{i}]" for i in range(n))]
    for i, c in enumerate(clips):
        a = c["src_in"] - (x / 2 if i > 0 else 0.0)
        b = c["src_out"] + (x / 2 if i < n - 1 else 0.0)
        parts.append(f"[s{i}]atrim=start={max(0.0, a):.5f}:end={b:.5f},asetpts=PTS-STARTPTS[a{i}]")
    last = "a0"
    for i in range(1, n):
        parts.append(f"[{last}][a{i}]acrossfade=d={x:.5f}:c1=qsin:c2=qsin[j{i}]")
        last = f"j{i}"
    parts.append(f"[{last}]{voice_chain(tl['audio']['voice'])}[voice]")
    return ";\n".join(parts), "voice"


def mix_graph(tl: dict, total: float, voice_lufs: float, music_lufs: float | None, n_sfx_inputs: list[dict],
              music_input: int | None, sfx_first_input: int, cfg: dict) -> str:
    """Voice + ducked music + SFX. Inputs: [voice] label produced earlier is fed via the same graph."""
    mc = {**cfg["audio"]["music"], **(tl["audio"].get("music_cfg") or {}), **(((tl.get("cfg_overrides") or {}).get("audio") or {}).get("music") or {})}
    parts = []
    mix_in = ["[voice_m]"]
    has_music = music_input is not None and bool(tl["audio"].get("music"))
    outs = ["[voice_m]", "[voice_stem]"] + (["[voice_sc]"] if has_music else [])
    parts.append(f"[voice]asplit={len(outs)}" + "".join(outs))
    if has_music:
        m = tl["audio"]["music"]
        rel = m.get("rel_lufs", mc.get("rel_lufs", -11.0))
        gain = (voice_lufs + rel - (music_lufs if music_lufs is not None else -14.0))
        start = float(m.get("start", 0.0))
        fi, fo = mc["fade_in_s"], mc["fade_out_s"]
        parts.append(f"[{music_input}:a]aloop=loop=-1:size=2147483647,atrim=start={m.get('offset', 0.0):.3f}:duration={total:.3f},"
                     f"asetpts=PTS-STARTPTS,volume={gain:.2f}dB,afade=t=in:st=0:d={fi},afade=t=out:st={max(0.0, total - fo):.3f}:d={fo}[mus]")
        parts.append(f"[mus][voice_sc]sidechaincompress=threshold={mc['duck_threshold']}:ratio={mc['duck_ratio']}:"
                     f"attack={mc['duck_attack_ms']}:release={mc['duck_release_ms']}:makeup=1[musd]")
        parts.append("[musd]asplit=2[musd_m][music_stem]")
        mix_in.append("[musd_m]")
    else:
        parts.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={total:.3f}[music_stem]")
    sfx_labels = []
    for k, s in enumerate(n_sfx_inputs):
        idx = sfx_first_input + k
        ms = int(round(s["t_out"] * 1000))
        parts.append(f"[{idx}:a]atrim=duration=2.5,asetpts=PTS-STARTPTS,afade=t=out:st=1.9:d=0.6,volume={s['gain_db']}dB,"
                     f"adelay={ms}|{ms}[sfx{k}]")
        sfx_labels.append(f"[sfx{k}]")
    if sfx_labels:
        parts.append("".join(sfx_labels) + f"amix=inputs={len(sfx_labels)}:normalize=0:dropout_transition=0,"
                     f"apad=whole_dur={total:.3f},atrim=duration={total:.3f}[sfxbus]")
        parts.append("[sfxbus]asplit=2[sfx_m][sfx_stem]")
        mix_in.append("[sfx_m]")
    else:
        parts.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={total:.3f}[sfx_stem]")
    parts.append("".join(mix_in) + f"amix=inputs={len(mix_in)}:normalize=0:dropout_transition=0,"
                 f"apad=whole_dur={total:.3f},atrim=duration={total:.3f}[mix]")
    return ";\n".join(parts)


def apply_loudness(src_wav: str | Path, dst_wav: str | Path, target_lufs: float, true_peak: float) -> dict[str, float]:
    """Gain to the target, then a limiter; verifies and nudges once if the true peak overshoots."""
    m = measure_loudness(src_wav)
    gain = target_lufs - m["lufs"]
    ceiling = 10 ** ((true_peak - 1.0) / 20)          # 1 dB of headroom: alimiter acts on samples, not inter-sample peaks
    for attempt in range(3):
        af = f"volume={gain:.3f}dB,alimiter=limit={ceiling:.4f}:attack=3:release=60:level=disabled"
        run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(src_wav), "-af", af, "-ar", "48000", "-c:a", "pcm_f32le", str(dst_wav)])
        after = measure_loudness(dst_wav)
        if after["true_peak"] <= true_peak + 0.05 and abs(after["lufs"] - target_lufs) <= 0.6:
            break
        if after["true_peak"] > true_peak + 0.05:
            ceiling *= 10 ** (-(after["true_peak"] - true_peak + 0.3) / 20)
        else:
            gain += target_lufs - after["lufs"]
    return {"before": m, "after": after, "gain_db": round(gain, 2), "attempts": attempt + 1}
