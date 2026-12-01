"""Shot-boundary detection vs ground truth. Builds: 3 different webcam clips (hard cuts) + 3 jump cuts inside one clip
(same shot, 1.07x punch-in alternation, the kind of cut a talking-head edit has).  usage: bench_scenes.py WEBCAM_DIR OUT.json"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pve import analyze as A
wc = sorted(Path(sys.argv[1]).glob("webcam*.mp4"))[:3]
td = Path(tempfile.mkdtemp())
parts, truth, t = [], [], 0.0
def norm(src, a, b, name, zoom=1.0):
    vf = f"fps=30,scale=1280:720,setsar=1" if zoom == 1.0 else f"fps=30,scale=iw*{zoom}:ih*{zoom},crop=1280:720,setsar=1"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a), "-t", str(b - a), "-i", str(src), "-vf", vf, "-an", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(td / name)], check=True)
    return td / name
cuts = []
# part 1: clip A seconds 0-3, jump cut (punch-in) to A 3.4-6, jump back to A 6.4-8
for i, (a, b, z) in enumerate([(0, 3, 1.0), (3.4, 6, 1.07), (6.4, 8, 1.0)]):
    parts.append(norm(wc[0], a, b, f"a{i}.mp4", z)); 
bounds = [3.0, 5.6]           # jump cuts at 3.0 and 3.0+2.6
# part 2: two other clips = hard cuts
parts.append(norm(wc[1], 0, 4, "b.mp4")); parts.append(norm(wc[2], 0, 4, "c.mp4"))
lens = [3.0, 2.6, 1.6, 4.0, 4.0]
cum = 0; truth = []
for k, L in enumerate(lens[:-1]):
    cum += L; truth.append({"t": round(cum, 2), "kind": "jump" if k < 2 else "hard"})
lst = td / "l.txt"; lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
out = td / "scenes.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
def score(det, tol=0.25):
    tp = {tuple(x.values()) for x in truth}
    hit, used = [], set()
    for g in truth:
        m = [d for d in det if abs(d - g["t"]) <= tol and d not in used]
        if m: used.add(m[0]); hit.append(g["kind"])
    return {"found": len(det), "true_positive": len(hit), "of": len(truth), "hard_found": hit.count("hard"), "jump_found": hit.count("jump"), "false_positive": len(det) - len(used)}
res = {"truth": truth}
for thr in (27.0, 15.0, 10.0):
    sc = A.detect_scenes(str(out), threshold=thr, min_scene_len_s=0.4)
    res[f"PySceneDetect Content thr={thr}"] = score([s["start"] for s in sc][1:])
for thr in (0.3, 0.1, 0.05):
    cp = subprocess.run(["ffmpeg", "-v", "info", "-nostdin", "-i", str(out), "-vf", f"select='gt(scene,{thr})',showinfo", "-an", "-f", "null", "-"], capture_output=True)
    ts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", cp.stderr.decode())]
    res[f"ffmpeg select scene>{thr}"] = score(ts)
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps(res, indent=1))
