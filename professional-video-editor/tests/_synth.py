"""Synthetic transcript + envelope builders (no media, no models) for deterministic planner tests."""
import numpy as np

HOP = 0.01


def build(spec, total=None, floor=-60.0, level=-20.0, seed=3):
    """spec: list of (text, start, end) in seconds. Returns (words, env). Each word is a voiced burst."""
    total = total or (max(e for _, _, e in spec) + 1.0)
    n = int(total / HOP) + 1
    rng = np.random.default_rng(seed)
    env = floor + rng.normal(0, 0.8, n)
    words = []
    for text, a, b in spec:
        i, j = int(a / HOP), int(b / HOP)
        env[i:j] = level + rng.normal(0, 1.5, j - i)
        env[i:i + 3] -= 8           # soft attack so quietest() has structure
        env[j - 3:j] -= 8
        words.append({"w": text, "start": a, "end": b, "p": 0.97})
    return words, env


def seq(texts, t0=0.2, wlen=0.30, gap=0.08, gaps=None):
    """Lay words one after another; ``gaps`` maps index -> gap AFTER that word."""
    out, t = [], t0
    gaps = gaps or {}
    for k, w in enumerate(texts):
        out.append((w, round(t, 3), round(t + wlen, 3)))
        t += wlen + gaps.get(k, gap)
    return out
