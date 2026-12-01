"""Score cut lists against the planted-defect ground truth (raw_pt.truth.json).
usage: bench_cuts.py TRUTH.json NAME=cuts.json ...   (cuts.json = {"kept": [[a,b],...]} in source seconds)"""
import json, sys
import numpy as np
truth = json.load(open(sys.argv[1]))
segs = truth["segments"]
dur = truth["duration"]
def overlap(kept, a, b):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in kept)
rows = {}
for spec in sys.argv[2:]:
    name, p = spec.split("=", 1)
    kept = sorted(map(tuple, json.load(open(p))["kept"]))
    r = {"output_s": round(sum(b - a for a, b in kept), 2)}
    keep_tot = sum(s["end"] - s["start"] for s in segs if s["kind"] == "keep")
    r["wanted_speech_kept_%"] = round(100 * sum(overlap(kept, s["start"], s["end"]) for s in segs if s["kind"] == "keep") / keep_tot, 1)
    for sub in ("filler", "retake", "repeat"):
        s = next(x for x in segs if x["sub"] == sub)
        r[f"{sub}_removed_%"] = round(100 * (1 - overlap(kept, s["start"], s["end"]) / (s["end"] - s["start"])), 0)
    # cuts landing inside speech: every kept-interval edge (except file start/end) inside any speech segment
    inside = 0
    edges = [e for a, b in kept for e in (a, b) if 0.05 < e < dur - 0.05]
    for e in edges:
        if any(s["start"] + 0.03 < e < s["end"] - 0.03 for s in segs):
            inside += 1
    r["cut_edges"] = len(edges); r["edges_inside_speech"] = inside
    # dead air: the 3.0 s gap after the 'talvez a mais importante' sentence
    g0 = next(s for s in segs if s["text"].startswith("e a terceira, talvez"))["end"]
    g1 = next(s for s in segs if s["text"].startswith("Um áudio"))["start"]
    r["dead_air_left_s"] = round(overlap(kept, g0, g1), 2)
    # natural 0.5 s pauses between kept sentences: how much silence survives (want >= 0.25 s but < original)
    pauses = []
    ks = [s for s in segs if s["kind"] == "keep"]
    for a, b in zip(ks, ks[1:]):
        if b["start"] - a["end"] < 0.7 and not (a["text"].startswith("A primeira") and False):
            pauses.append(overlap(kept, a["end"], b["start"]))
    r["natural_pause_kept_s_median"] = round(float(np.median(pauses)), 2) if pauses else None
    rows[name] = r
print(json.dumps(rows, indent=1))
