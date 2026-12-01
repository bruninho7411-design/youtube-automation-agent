"""Denoise engines vs a clean reference. usage: bench_denoise.py NOISY.wav CLEAN.wav DEEP_FILTER_BIN OUT.json"""
import json, subprocess, sys, tempfile, time, wave
from pathlib import Path
import numpy as np
noisy, clean, df, outp = sys.argv[1:5]

def rd(p):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, "<f4").astype(np.float64)

def sisdr(est, ref):
    """SI-SDR after removing the best global delay (found by FFT cross-correlation, +-0.3 s)."""
    n = min(len(est), len(ref)); est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    F = 1 << (2 * n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(est, F) * np.conj(np.fft.rfft(ref, F)), F)
    lags = np.concatenate([np.arange(0, 14400), np.arange(-14400, 0)])
    d = int(lags[np.argmax(np.concatenate([cc[:14400], cc[-14400:]]))])
    e = np.roll(est, -d)
    a = np.dot(e, ref) / (np.dot(ref, ref) + 1e-12); t = a * ref; r = e - t
    return round(float(10 * np.log10(np.dot(t, t) / (np.dot(r, r) + 1e-12))), 2)

def floor_db(x, ref):
    # level of the signal where the CLEAN reference is silent (pure residual noise)
    n = min(len(x), len(ref)); sil = np.abs(ref[:n]) < 1e-4
    w = 4800; k = n // w
    rms = [np.sqrt(np.mean(x[i * w:(i + 1) * w] ** 2)) for i in range(k) if sil[i * w:(i + 1) * w].mean() > 0.95]
    return round(float(20 * np.log10(np.median(rms) + 1e-9)), 1) if rms else None

ref = rd(clean)
res = {}
td = Path(tempfile.mkdtemp())
def eng(name, cmd, post=None):
    t = time.time(); o = td / f"{name}.wav"
    subprocess.run([a.replace("OUT", str(o)) for a in cmd], check=True, capture_output=True)
    x = rd(str(o)); res[name] = {"si_sdr_db": sisdr(x, ref), "residual_floor_dbfs": floor_db(x, ref), "seconds": round(time.time() - t, 2)}
res["noisy_input"] = {"si_sdr_db": sisdr(rd(noisy), ref), "residual_floor_dbfs": floor_db(rd(noisy), ref)}
eng("afftdn nr14", ["ffmpeg", "-v", "error", "-y", "-i", noisy, "-af", "afftdn=nr=14:nf=-48:tn=1:nt=w", "OUT"])
eng("afftdn nr24", ["ffmpeg", "-v", "error", "-y", "-i", noisy, "-af", "afftdn=nr=24:nf=-48:tn=1:nt=w", "OUT"])
eng("anlmdn", ["ffmpeg", "-v", "error", "-y", "-i", noisy, "-af", "anlmdn=s=0.001", "OUT"])
eng("highpass80+afftdn nr14", ["ffmpeg", "-v", "error", "-y", "-i", noisy, "-af", "highpass=f=80,afftdn=nr=14:nf=-48:tn=1:nt=w", "OUT"])
# deep-filter writes into a directory
t = time.time(); d = td / "df"; d.mkdir(); src48 = td / "n48.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", noisy, "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(src48)], check=True)
subprocess.run([df, "-o", str(d), str(src48)], check=True, capture_output=True)
x = rd(str(next(d.glob("*.wav")))); res["DeepFilterNet3 (deep-filter 0.5.6)"] = {"si_sdr_db": sisdr(x, ref), "residual_floor_dbfs": floor_db(x, ref), "seconds": round(time.time() - t, 2)}
json.dump(res, open(outp, "w"), indent=1); print(json.dumps(res, indent=1))
