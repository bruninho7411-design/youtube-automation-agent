"""Word-level timing ground truth: every word is synthesised alone (Piper pt_BR) and laid on a timeline, so
start/end of each word are exact. usage: bench_align_fixture.py OUT_DIR VOICES_DIR"""
import json, subprocess, sys, wave
from pathlib import Path
import numpy as np
out, voices = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SR = 16000
text = ("hoje eu vou mostrar três dicas simples para melhorar os seus vídeos a primeira dica é cortar as pausas longas "
        "sem perder o ritmo natural da fala a segunda dica é usar legendas claras com palavras destacadas na hora certa "
        "e a terceira talvez a mais importante é cuidar do áudio").split()
rng = np.random.default_rng(11)
chunks, truth, t = [np.zeros(int(0.5 * SR), np.float32)], [], 0.5
for w in text:
    tmp = out / "_w.wav"
    subprocess.run([sys.executable, "-m", "piper", "-m", str(voices / "pt_BR-faber-medium.onnx"), "-f", str(tmp), "--", w], check=True, capture_output=True)
    with wave.open(str(tmp), "rb") as f:
        sr = f.getframerate(); x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    x = np.interp(np.arange(int(len(x) * SR / sr)) * sr / SR, np.arange(len(x)), x).astype(np.float32)
    nz = np.nonzero(np.abs(x) > 0.01)[0]
    x = x[nz[0]:nz[-1] + 1]
    truth.append({"w": w, "start": round(t, 3), "end": round(t + len(x) / SR, 3)})
    gap = float(rng.uniform(0.06, 0.28))
    chunks += [x, np.zeros(int(gap * SR), np.float32)]
    t += len(x) / SR + gap
sig = np.concatenate(chunks) * 0.6
with wave.open(str(out / "align.wav"), "wb") as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes((sig * 32767).astype("<i2").tobytes())
json.dump(truth, open(out / "align.truth.json", "w"), ensure_ascii=False, indent=1)
print(len(truth), "words", round(t, 1), "s")
