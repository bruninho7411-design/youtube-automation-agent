"""Build test media with KNOWN ground truth (so editorial decisions can be scored).

* raw_pt.wav/.mp4  - Brazilian-Portuguese TTS (Piper) with planted flaws:
      filler, stumbled take + clean retake, stutter repeat, 3 s dead air, long tail pause
  and low room noise + 50 Hz hum underneath. ``raw_pt.truth.json`` lists every segment.
* The picture is a looped real webcam clip (face present) so reframing/zoom can be exercised.

Usage: make_fixtures.py OUT_DIR VOICES_DIR WEBCAM_DIR     (needs piper-tts, numpy, ffmpeg)
"""
import json, subprocess, sys, wave
from pathlib import Path
import numpy as np

out, voices, webcams = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
SR = 48000


def tts(text, voice="pt_BR-faber-medium"):
    tmp = out / "_t.wav"
    subprocess.run([sys.executable, "-m", "piper", "-m", str(voices / f"{voice}.onnx"), "-f", str(tmp), "--", text],
                   check=True, capture_output=True)
    with wave.open(str(tmp), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768
    tmp.unlink()
    # resample to 48 k (linear is fine for a test signal) and trim digital silence at the ends
    t = np.arange(int(len(x) * SR / sr)) * sr / SR
    x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    nz = np.nonzero(np.abs(x) > 0.004)[0]
    return x[nz[0]:nz[-1] + 1]


def silence(s):
    return np.zeros(int(s * SR), np.float32)


plan = [
    ("keep",  "sentence", "Hoje eu vou mostrar três dicas simples para melhorar os seus vídeos.", 0.50),
    ("remove", "filler",  "hum", 0.12),
    ("keep",  "sentence", "A primeira dica é cortar as pausas longas sem perder o ritmo natural da fala.", 0.55),
    ("remove", "retake",  "A segunda dica é usar legen", 0.60),
    ("keep",  "sentence", "A segunda dica é usar legendas claras, com palavras destacadas na hora certa.", 0.50),
    ("remove", "repeat",  "E a terceira,", 0.14),
    ("keep",  "sentence", "e a terceira, talvez a mais importante, é cuidar do áudio.", 3.00),     # followed by dead air
    ("keep",  "sentence", "Um áudio limpo faz o seu vídeo parecer profissional.", 0.50),
    ("keep",  "sentence", "Se você gostou, continue acompanhando para ver mais exemplos.", 1.20),
]
chunks, truth, t = [silence(0.6)], [], 0.6
for kind, sub, text, gap in plan:
    x = tts(text)
    truth.append({"kind": kind, "sub": sub, "text": text, "start": round(t, 3), "end": round(t + len(x) / SR, 3)})
    chunks += [x, silence(gap)]
    t += len(x) / SR + gap
speech = np.concatenate(chunks)
dur = len(speech) / SR
rng = np.random.default_rng(7)
noise = rng.standard_normal(len(speech)).astype(np.float32)
# pink-ish: cumulative filter then high-pass; level about -46 dBFS, plus 50 Hz hum
pink = np.convolve(noise, np.ones(8) / 8, "same")
tt = np.arange(len(speech)) / SR
bed = 0.0045 * pink + 0.0015 * np.sin(2 * np.pi * 50 * tt)
sig = speech * 0.5 + bed
sig = np.clip(sig, -1, 1)
with wave.open(str(out / "raw_pt.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((sig * 32767).astype("<i2").tobytes())
with wave.open(str(out / "raw_pt_clean.wav"), "wb") as w:         # speech only, for denoise scoring
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(speech * 0.5, -1, 1) * 32767).astype("<i2").tobytes())
json.dump({"duration": dur, "segments": truth}, open(out / "raw_pt.truth.json", "w"), indent=1, ensure_ascii=False)

# picture: loop real webcam clips to the needed length (1080p30, face present)
clips = sorted(webcams.glob("webcam*.mp4"))[:4]
lst = out / "_list.txt"
lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips * 8), encoding="utf-8")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(out / "raw_pt.wav"),
                "-map", "0:v:0", "-map", "1:a:0", "-vf", "fps=30,scale=1920:1080", "-c:v", "libx264", "-crf", "18",
                "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}",
                str(out / "raw_pt.mp4")], check=True)
lst.unlink()
print("built", out / "raw_pt.mp4", f"{dur:.1f}s", len(truth), "segments")
