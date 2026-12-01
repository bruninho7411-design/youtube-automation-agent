"""Inject known defects into a planned timeline and check that the reviewer finds them and the bounded
fix loop repairs them. Output: evidence JSON.  usage: defect_injection.py PROJECT_DIR OUT.json [case ...]"""
import copy, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pve import config, review
from pve.util import read_json

proj, outp = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[3:]
cfg = config.load("shorts-vertical")
cfg["review"]["max_attempts"] = 3
base = read_json(proj / "timeline.json")
work = proj / "inject"
work.mkdir(exist_ok=True)


def synth_music(path, secs=40):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=f=220:d={secs},volume=0.4[a];anoisesrc=c=pink:a=0.2:d={secs}[b]" if False else f"sine=f=220:d={secs}",
                    "-f", "lavfi", "-i", f"sine=f=330:d={secs}", "-f", "lavfi", "-i", f"anoisesrc=c=pink:a=0.15:d={secs}",
                    "-filter_complex", "[0][1][2]amix=inputs=3:normalize=0,lowpass=f=2500,volume=-6dB", "-ar", "48000", str(path)], check=True)


def synth_sfx(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=900:d=0.5", "-af", "afade=t=out:d=0.4", str(path)], check=True)


music, sfx = work / "music.wav", work / "sfx.wav"
synth_music(music)
synth_sfx(sfx)


def case_cut_in_word(tl):
    tl["clips"][2]["src_in"] = 11.52           # inside "segunda" (11.40-11.68)
    return "moved clip 2 in-point into the word 'segunda'"


def case_desync(tl):
    tl["captions"]["offset_s"] = 0.35
    return "captions delayed by 350 ms"


def case_music_loud(tl):
    tl["audio"]["music"] = {"file": str(music), "start": 0.0, "offset": 0.0, "rel_lufs": -3.0}
    tl["cfg_overrides"] = {"audio": {"music": {"duck_ratio": 1}}}          # ducking off: the bed fights the voice
    return "music mixed only 3 LU under the voice, ducking disabled"


def case_loudness(tl):
    tl["audio"]["gain_trim_db"] = 5.0
    return "master pushed +5 dB over target"


def case_big_captions(tl):
    tl["captions"]["style"] = {"size_frac": 0.095}
    return "caption font enlarged to 9.5 % of height"


def case_sfx_spam(tl):
    tl["audio"]["sfx"] = [{"t_out": 2 + 3 * k, "file": str(sfx), "gain_db": -10, "category": "x", "priority": k, "reason": "injected"} for k in range(7)]
    return "7 sound effects in 22 s"


CASES = {"cut_in_word": case_cut_in_word, "caption_desync": case_desync, "music_masks_voice": case_music_loud,
         "loudness_off": case_loudness, "caption_outside_safe_area": case_big_captions, "sfx_excess": case_sfx_spam}
results = {}
for name, fn in CASES.items():
    if only and name not in only:
        continue
    tl = copy.deepcopy(base)
    what = fn(tl)
    t0 = time.time()
    res = review.fix_loop(tl, cfg, work / f"{name}.mp4", work / name, max_attempts=3, model="small",
                          analysis_dir=proj / "analysis", draft=True)
    results[name] = {"injected": what, "attempts": res["attempts"], "final_verdict": res["final_review"]["verdict"],
                     "final_issues": [i["kind"] for i in res["final_review"]["issues"]], "seconds": round(time.time() - t0)}
    print(name, "->", [(a["attempt"], a["verdict"], [i[0] for i in a["issues"]], a.get("fixes")) for a in res["attempts"]], flush=True)
outp.write_text(json.dumps(results, indent=2, ensure_ascii=False))
