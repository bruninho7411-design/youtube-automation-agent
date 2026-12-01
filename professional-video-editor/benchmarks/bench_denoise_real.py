"""Denoise engines on REAL speech (no clean reference): SNR gain and speech-band fidelity.
usage: bench_denoise_real.py VIDEO DEEP_FILTER_BIN OUT.json"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
video, df, outp = sys.argv[1:4]
td = Path(tempfile.mkdtemp())
src = td / "in.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(src)], check=True)
def rd(p):
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, "<f4").astype(np.float64)
x0 = rd(src)
w = 480
def frames_db(x): 
    n = len(x) // w; return 10 * np.log10(np.maximum((x[:n * w].reshape(n, w) ** 2).mean(1), 1e-12))
e0 = frames_db(x0); thr_s = np.percentile(e0, 80); thr_n = np.percentile(e0, 15)
sp, nz = e0 > thr_s, e0 < thr_n + 3
def spec(x, mask_frames):
    n = len(x) // w; fr = x[:n * w].reshape(n, w)[mask_frames[:n]] * np.hanning(w)
    S = np.abs(np.fft.rfft(fr, 960, axis=1)) ** 2; f = np.fft.rfftfreq(960, 1 / 48000); b = (f > 300) & (f < 4000)
    return 10 * np.log10(S[:, b] + 1e-12)
S0 = spec(x0, sp)
res = {}
def score(name, x, sec):
    e = frames_db(x); n = min(len(e), len(e0))
    S = spec(x, sp)
    lsd = float(np.sqrt(np.mean((S - S0[:len(S)]) ** 2)))
    res[name] = {"noise_floor_db": round(float(np.median(e[:n][nz[:n]])), 1), "speech_level_db": round(float(np.median(e[:n][sp[:n]])), 1),
                 "snr_db": round(float(np.median(e[:n][sp[:n]]) - np.median(e[:n][nz[:n]])), 1), "speech_band_LSD_db": round(lsd, 2), "seconds": sec}
score("input", x0, 0)
for name, af in (("afftdn nr14", "afftdn=nr=14:nf=-60:tn=1:nt=w"), ("afftdn nr24", "afftdn=nr=24:nf=-60:tn=1:nt=w"), ("anlmdn", "anlmdn=s=0.001")):
    t = time.time(); o = td / "o.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, str(o)], check=True)
    score(name, rd(o), round(time.time() - t, 2))
t = time.time(); d = td / "df"; d.mkdir(); subprocess.run([df, "-o", str(d), str(src)], check=True, capture_output=True)
score("DeepFilterNet3", rd(next(d.glob("*.wav"))), round(time.time() - t, 2))
json.dump(res, open(outp, "w"), indent=1)
for k, v in res.items(): print(f"{k:16s}", v)
