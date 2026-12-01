"""Produce kept-interval JSON from a tool, for bench_cuts.py.  usage: cuts_from_tools.py TOOL SRC OUT.json [args]
TOOL: pve (timeline.json path as SRC) | ae (auto-editor v1 json) | silencedetect (media file)"""
import json, re, subprocess, sys
tool, src, out = sys.argv[1:4]
if tool == "pve":
    tl = json.load(open(src)); kept = [[c["src_in"], c["src_out"]] for c in tl["clips"]]
elif tool == "ae":
    d = json.load(open(src)); fps = float(d["timebase"].split("/")[0]) / float(d["timebase"].split("/")[1])
    kept = [[a / fps, b / fps] for a, b, sp in d["chunks"] if sp < 99999]
elif tool == "silencedetect":
    db, dmin = sys.argv[4], sys.argv[5]
    cp = subprocess.run(["ffmpeg", "-nostdin", "-i", src, "-af", f"silencedetect=n={db}dB:d={dmin}", "-f", "null", "-"], capture_output=True)
    t = cp.stderr.decode()
    ss = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", t)]; se = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", t)]
    dur = float(re.findall(r"Duration: (\d+):(\d+):([\d.]+)", t)[0][2]) + 60 * int(re.findall(r"Duration: (\d+):(\d+):([\d.]+)", t)[0][1])
    kept, cur = [], 0.0
    for a, b in zip(ss, se + [dur]):
        if a > cur: kept.append([cur, a])
        cur = b
    if cur < dur: kept.append([cur, dur])
json.dump({"kept": kept}, open(out, "w"))
print(tool, len(kept), "intervals")
