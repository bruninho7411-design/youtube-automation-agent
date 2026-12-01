"""usage: bench_faces_run.py BACKEND VIDEO OUT.json   (run once per interpreter/venv)"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pve import analyze as A
be, vid, out = sys.argv[1:4]
t = time.time()
r = A.track_faces(vid, sample_fps=4.0, backend=be)
r["seconds"] = round(time.time() - t, 2)
json.dump(r, open(out, "w"))
print(be, Path(vid).name, "rate", r["detection_rate"], "s", r["seconds"])
