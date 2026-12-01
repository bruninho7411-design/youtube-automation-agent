"""Command line: ``python -m pve <command>``. Every command is a thin wrapper over a module."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, analyze as A, config as C, planner, visual
from .timeline import require_valid, validate
from .util import PveError, log, probe, read_json, write_json


def _project(a) -> Path:
    p = Path(a.project)
    (p / "analysis").mkdir(parents=True, exist_ok=True)
    return p


def cmd_doctor(a):
    from .doctor import diagnose
    print(json.dumps(diagnose(), indent=2, ensure_ascii=False))


def cmd_analyze(a):
    cfg = C.load(a.profile)
    proj = _project(a)
    src = Path(a.input)
    if not src.exists():
        raise PveError(f"input not found: {src}")
    info = probe(src)
    an = proj / "analysis"
    t0 = time.time()
    x = A.decode_mono(src)
    env = A.envelope_db(x)
    np.save(an / "envelope.npy", env.astype("float32"))
    lang = a.language
    prompt = cfg["planner"]["verbatim_prompt"].get(lang or "en")
    tr = A.transcribe(src, model=a.model, language=lang, device=a.device, cache_dir=an, initial_prompt=prompt)
    if getattr(a, "align", "auto") != "none":
        try:
            tr = A.refine_alignment(src, tr, a.device)
        except PveError as e:
            if a.align == "whisperx":
                raise
            log(f"note: word alignment refinement skipped ({e})")
        except Exception as e:  # noqa: BLE001  (model download / torch problems must not kill the edit)
            if a.align == "whisperx":
                raise PveError(f"whisperx alignment failed: {e}") from e
            log(f"note: whisperx alignment failed, using Whisper timestamps ({type(e).__name__}: {str(e)[:120]})")
    write_json(an / "transcript.json", tr)
    out = {"source": info, "noise_floor_db": round(A.noise_floor_db(env), 1), "speech_level_db": round(A.speech_level_db(env), 1)}
    if info["has_video"]:
        out["scenes"] = A.detect_scenes(src)
        write_json(an / "scenes.json", out["scenes"])
        faces = A.track_faces(src, backend=a.face_backend)
        write_json(an / "faces.json", faces)
        out["faces"] = {"backend": faces["backend"], "detection_rate": faces["detection_rate"]}
        out["exposure"] = A.sample_exposure(src)
        try:
            ex = A.expression_track(src)
            write_json(an / "expression.json", ex)
            out["expression"] = {"samples": len(ex["samples"])}
        except PveError as e:
            out["expression"] = {"skipped": str(e)}
    out["asr"] = {k: tr[k] for k in ("language", "model", "device", "compute_type")}
    out["alignment"] = tr.get("alignment", {"engine": "whisper-native"})
    out["words"] = len(tr["words"])
    out["seconds"] = round(time.time() - t0, 1)
    write_json(an / "analysis.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def _load_cfg(a):
    extra = [a.reference_profile] if getattr(a, "reference_profile", None) else []
    if getattr(a, "config", None):
        extra.append(a.config)
    return C.load(a.profile, extra)


def cmd_plan(a):
    cfg = _load_cfg(a)
    proj = _project(a)
    an = proj / "analysis"
    meta = read_json(an / "analysis.json")
    src = meta["source"]["path"]
    ov = read_json(a.overrides) if a.overrides else (read_json(proj / "overrides.json") if (proj / "overrides.json").exists() else {})
    tl = planner.plan(src, read_json(an / "transcript.json"), np.load(an / "envelope.npy"), cfg,
                      faces=read_json(an / "faces.json") if (an / "faces.json").exists() else None,
                      scenes=read_json(an / "scenes.json") if (an / "scenes.json").exists() else None,
                      overrides=ov, expression=read_json(an / "expression.json") if (an / "expression.json").exists() else None,
                      out_size=(cfg["output"]["width"], cfg["output"]["height"]))
    tl["analysis"] = {"noise_floor_db": meta["noise_floor_db"], "speech_level_db": meta["speech_level_db"]}
    if meta.get("exposure"):
        tl["video"]["color"] = visual.plan_color(meta["exposure"], cfg)
    require_valid(tl)
    write_json(proj / "timeline.json", tl)
    print(json.dumps({"timeline": str(proj / "timeline.json"), **tl["stats"]}, indent=2))


def _apply_assets(tl: dict, a) -> None:
    if getattr(a, "music", None):
        tl["audio"]["music"] = {"file": str(a.music), "start": 0.0, "offset": 0.0}
    for spec in getattr(a, "sfx", None) or []:
        t, _, f = spec.partition("=")
        for s in tl["audio"]["sfx"]:
            if s.get("file") is None and f and abs(s["t_out"] - float(t)) < 1.0:
                s["file"] = f
                break


def cmd_render(a):
    from .render import render
    cfg = _load_cfg(a)
    proj = _project(a)
    tl = read_json(proj / "timeline.json")
    _apply_assets(tl, a)
    out = Path(a.output or proj / "output" / ("draft.mp4" if a.draft else "final.mp4"))
    rep = render(tl, cfg, out, proj / "render", draft=a.draft)
    write_json(proj / "timeline.json", tl)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def cmd_review(a):
    from . import review
    cfg = _load_cfg(a)
    proj = _project(a)
    tl = read_json(proj / "timeline.json")
    out = Path(a.video or proj / "output" / "final.mp4")
    res = review.review(tl, cfg, out, proj / "render", asr=not a.no_asr, model=a.model, analysis_dir=proj / "analysis", draft=getattr(a, "draft", False))
    write_json(proj / "review.json", res)
    print(json.dumps({"verdict": res["verdict"], "issues": [{k: i[k] for k in ("id", "severity", "kind", "t", "message") if k in i} for i in res["issues"]]}, indent=2, ensure_ascii=False))
    sys.exit(0 if res["verdict"] != "fail" else 2)


def cmd_auto(a):
    from . import review
    from .render import render
    cfg = _load_cfg(a)
    proj = _project(a)
    cmd_analyze(argparse.Namespace(**{**vars(a), "input": a.input}))
    cmd_plan(a)
    tl = read_json(proj / "timeline.json")
    _apply_assets(tl, a)
    out = Path(a.output or proj / "output" / "final.mp4")
    result = review.fix_loop(tl, cfg, out, proj / "render", max_attempts=cfg["review"]["max_attempts"], model=a.model,
                             asr=not a.no_asr, analysis_dir=proj / "analysis", draft=a.draft)
    write_json(proj / "timeline.json", result["timeline"])
    write_json(proj / "review.json", result["final_review"])
    write_json(proj / "attempts.json", result["attempts"])
    print(json.dumps({"output": str(out), "verdict": result["final_review"]["verdict"], "attempts": len(result["attempts"]),
                      "remaining": [i["kind"] for i in result["final_review"]["issues"]]}, indent=2))


def cmd_reference(a):
    from . import reference
    prof = reference.analyze_reference(a.video, a.name, model=a.model, language=a.language)
    dest = Path(a.out or Path(__file__).resolve().parent.parent / "profiles" / "learned" / f"{a.name}.json")
    write_json(dest, prof)
    print(json.dumps({"profile": str(dest), "measured": prof["measured"], "notes": prof["notes"]}, indent=2, ensure_ascii=False))


def cmd_edl(a):
    from .edl import write_edl
    tl = read_json(Path(a.project) / "timeline.json")
    p = write_edl(tl, a.output or Path(a.project) / "timeline.edl")
    print(p)


def main(argv=None):
    ap = argparse.ArgumentParser("pve", description="professional-video-editor " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, proj=True):
        if proj:
            p.add_argument("--project", required=True, help="working folder (analysis, timeline, render, output)")
        p.add_argument("--profile", default="shorts-vertical", help="profile name or JSON path")
        p.add_argument("--reference-profile", help="learned profile JSON (see `reference`)")
        p.add_argument("--config", help="extra JSON config merged last")
        p.add_argument("--model", default="small")
        p.add_argument("--language", default=None)
        p.add_argument("--device", default="auto")
        p.add_argument("--face-backend", default="auto")
        p.add_argument("--align", default="auto", choices=["auto", "whisperx", "none"], help="word-time refinement (auto = when whisperx is installed)")
        p.add_argument("--no-asr", action="store_true", help="skip the ASR pass of the reviewer")

    p = sub.add_parser("doctor"); p.set_defaults(f=cmd_doctor)
    p = sub.add_parser("analyze"); common(p); p.add_argument("input"); p.set_defaults(f=cmd_analyze)
    p = sub.add_parser("plan"); common(p); p.add_argument("--overrides"); p.set_defaults(f=cmd_plan)
    p = sub.add_parser("render"); common(p); p.add_argument("--output"); p.add_argument("--draft", action="store_true")
    p.add_argument("--music"); p.add_argument("--sfx", action="append", help="T=FILE assigns a sound file to the request near T seconds")
    p.set_defaults(f=cmd_render)
    p = sub.add_parser("review"); common(p); p.add_argument("--video"); p.add_argument("--draft", action="store_true"); p.set_defaults(f=cmd_review)
    p = sub.add_parser("auto"); common(p); p.add_argument("input"); p.add_argument("--draft", action="store_true"); p.add_argument("--overrides"); p.add_argument("--output")
    p.add_argument("--music"); p.add_argument("--sfx", action="append"); p.set_defaults(f=cmd_auto)
    p = sub.add_parser("reference"); p.add_argument("video"); p.add_argument("--name", required=True); p.add_argument("--out")
    p.add_argument("--model", default="small"); p.add_argument("--language"); p.set_defaults(f=cmd_reference)
    p = sub.add_parser("edl"); p.add_argument("--project", required=True); p.add_argument("--output"); p.set_defaults(f=cmd_edl)
    a = ap.parse_args(argv)
    try:
        a.f(a)
    except PveError as e:
        log(f"error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
