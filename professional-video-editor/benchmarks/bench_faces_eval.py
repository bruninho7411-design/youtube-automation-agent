import json, sys
import numpy as np
def load(p): return json.load(open(p))
def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)
rows = {}
for spec in sys.argv[1:]:
    name, *paths = spec.split("=")[0], *spec.split("=")[1].split(",")
    for p in paths:
        d = load(p); s = d["samples"]
        c = np.array([[x["box"][0] + x["box"][2] / 2, x["box"][1] + x["box"][3] / 2] for x in s if x["box"]])
        h = np.array([x["box"][3] for x in s if x["box"]])
        jit = float(np.median(np.linalg.norm(np.diff(c, axis=0), axis=1))) if len(c) > 3 else None
        rows.setdefault(name, []).append({"clip": p.split("/")[-1], "detect_%": round(100 * d["detection_rate"]), "median_step_px_norm": round(jit, 4) if jit else None,
                                          "face_h_median": round(float(np.median(h)), 3) if len(h) else None, "seconds": d["seconds"], "samples": len(s)})
print(json.dumps(rows, indent=1))
