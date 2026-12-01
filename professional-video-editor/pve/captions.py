"""Word-synchronised captions (ASS + SRT).

Grouping is linguistic first (sentence/clause ends, pauses) and metric second
(characters per line, reading speed), so cues read like a human subtitler's.
The active word is highlighted by colour only: scaling a word reflows the line
and makes neighbours jump, which is the tell-tale of generic caption bots."""
from __future__ import annotations

import re
from typing import Any

from .timeline import clip_offsets


def mapped_words(tl: dict) -> list[dict]:
    """Kept words with output-time stamps (words cut away are dropped)."""
    offs = clip_offsets(tl)
    out = []
    for w in tl.get("words", []):
        for c, o in zip(tl["clips"], offs):
            if c["src_in"] - 1e-3 <= w["start"] and w["end"] <= c["src_out"] + 1e-3:
                out.append({**w, "o_start": o + (w["start"] - c["src_in"]), "o_end": o + (w["end"] - c["src_in"])})
                break
            if w["start"] < c["src_out"] and w["end"] > c["src_in"]:       # straddles a cut edge: clamp
                s, e = max(w["start"], c["src_in"]), min(w["end"], c["src_out"])
                if e - s > 0.5 * (w["end"] - w["start"]):
                    out.append({**w, "o_start": o + (s - c["src_in"]), "o_end": o + (e - c["src_in"])})
                    break
    return out


def apply_vocabulary(words: list[dict], vocab: dict[str, str]) -> list[dict]:
    if not vocab:
        return words
    low = {k.lower(): v for k, v in vocab.items()}
    for w in words:
        core = re.sub(r"^\W+|\W+$", "", w["w"])
        rep = low.get(core.lower())
        if rep:
            w["w"] = w["w"].replace(core, rep)
    return words


def group_cues(words: list[dict], cc: dict) -> list[dict]:
    """Split into cues. A cue never crosses a sentence end when it already has >=2 words."""
    cues, cur = [], []

    def length(ws):
        return len(" ".join(x["w"] for x in ws))

    def flush():
        nonlocal cur
        if cur:
            cues.append({"words": cur, "start": cur[0]["o_start"], "end": cur[-1]["o_end"]})
        cur = []

    cap = cc["max_chars_line"] * cc["max_lines"]
    for i, w in enumerate(words):
        if cur:
            gap = w["o_start"] - cur[-1]["o_end"]
            dur = w["o_end"] - cur[0]["o_start"]
            prev = cur[-1]["w"]
            if gap >= cc["break_gap_s"] or dur > cc["max_cue_s"] or length(cur + [w]) > cap or \
                    (re.search(r"[.!?…]$", prev) and len(cur) >= 2):
                flush()
            elif re.search(r"[,;:]$", prev) and len(cur) >= 3 and length(cur) > cap * 0.55:
                flush()
        cur.append(w)
    flush()
    # avoid single-word orphans: merge into the previous cue when it fits and there is no pause
    out: list[dict] = []
    for c in cues:
        if out and len(c["words"]) == 1 and c["start"] - out[-1]["end"] < cc["break_gap_s"] and \
                len(" ".join(x["w"] for x in out[-1]["words"] + c["words"])) <= cap and \
                not re.search(r"[.!?…]$", out[-1]["words"][-1]["w"]) and c["end"] - out[-1]["start"] <= cc["max_cue_s"] * 1.2:
            out[-1]["words"] += c["words"]
            out[-1]["end"] = c["end"]
        else:
            out.append(c)
    return out


def split_lines(ws: list[dict], max_chars: int, max_lines: int) -> list[list[dict]]:
    """Balanced line breaking (minimise raggedness), preferring breaks after punctuation."""
    n = len(ws)
    if len(" ".join(w["w"] for w in ws)) <= max_chars or max_lines == 1:
        return [ws]
    best, best_cost = None, 1e9
    for k in range(1, n):
        a, b = ws[:k], ws[k:]
        la, lb = len(" ".join(w["w"] for w in a)), len(" ".join(w["w"] for w in b))
        if la > max_chars or lb > max_chars:
            continue
        cost = abs(la - lb) + (0 if re.search(r"[,;:.!?]$", a[-1]["w"]) else 2)
        if cost < best_cost:
            best, best_cost = [a, b], cost
    return best or [ws[:n // 2], ws[n // 2:]]


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def _bgr(hexrgb: str) -> str:
    return f"&H00{hexrgb[4:6]}{hexrgb[2:4]}{hexrgb[0:2]}&"


def _esc(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def build(tl: dict, cfg: dict, vocab: dict[str, str] | None = None) -> dict[str, Any]:
    """Return {ass, srt, cues, review}. Pure function of the timeline."""
    from .util import deep_merge
    cc = deep_merge(cfg["captions"], tl["captions"].get("style", {}))
    W, H = tl["output"]["width"], tl["output"]["height"]
    words = apply_vocabulary(mapped_words(tl), vocab or tl["captions"].get("vocabulary") or {})
    if cc.get("uppercase"):
        for w in words:
            w["w"] = w["w"].upper()
    off = float(tl["captions"].get("offset_s", 0.0))
    for w in words:
        w["o_start"] += off
        w["o_end"] += off
    # a sentence that now opens after a removed stumble must still start with a capital letter
    prev_end = True
    for w in words:
        if prev_end:
            for i, ch in enumerate(w["w"]):
                if ch.isalpha():
                    w["w"] = w["w"][:i] + ch.upper() + w["w"][i + 1:]
                    break
        prev_end = bool(re.search(r"[.!?…][\"')\]]*$", w["w"]))
    cues = group_cues(words, cc)
    # enforce minimum duration without overlapping the next cue
    for i, c in enumerate(cues):
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + 1.0
        c["end"] = min(max(c["end"] + 0.12, c["start"] + cc["min_cue_s"]), nxt - 0.02)
    size = int(round(H * cc["size_frac"]))
    outline = max(1, int(round(H * cc["outline_frac"])))
    shadow = max(0, int(round(H * cc["shadow_frac"])))
    s = cc["safe"]
    ml, mr, mv = int(W * s["left"]), int(W * s["right"]), int(H * s["bottom"])
    align = 2                        # bottom-centre; MarginV lifts it out of the platform UI
    if cc["position"] == "middle":
        align, mv = 5, 0
    hdr = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
           f"[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
           f"Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
           f"Style: Main,{cc['font']},{size},{_bgr(cc['primary'])},{_bgr(cc['active'])},{_bgr(cc['outline'])},&H64000000&,"
           f"{-1 if cc['bold'] else 0},0,0,0,100,100,0,0,1,{outline},{shadow},{align},{ml},{mr},{mv},1\n\n"
           f"[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    ev, srt, review = [], [], []
    for n, c in enumerate(cues, 1):
        lines = split_lines(c["words"], cc["max_chars_line"], cc["max_lines"])
        flat = [w for ln in lines for w in ln]
        for k, w in enumerate(flat):
            st = w["o_start"] if k else c["start"]
            en = flat[k + 1]["o_start"] if k + 1 < len(flat) else c["end"]
            en = max(en, st + 0.04)
            txt_lines = []
            for ln in lines:
                toks = []
                for x in ln:
                    t = _esc(x["w"])
                    toks.append("{\\c" + _bgr(cc["active"]) + "}" + t + "{\\c" + _bgr(cc["primary"]) + "}" if x is w else t)
                txt_lines.append(" ".join(toks))
            ev.append(f"Dialogue: 0,{_ass_time(st)},{_ass_time(en)},Main,,0,0,0,,{{\\fad(0,0)}}" + "\\N".join(txt_lines))
        text = "\n".join(" ".join(x["w"] for x in ln) for ln in lines)
        srt.append(f"{n}\n{_ass_time(c['start']).replace('.', ',')[:-1]}0 --> {_ass_time(c['end']).replace('.', ',')[:-1]}0\n{text}\n")
        cps = len(text.replace("\n", " ")) / max(0.1, c["end"] - c["start"])
        low = [x["w"] for x in flat if x.get("p", 1) < cc["low_conf_prob"]]
        if cps > cc.get("max_cps", 21) or low:
            review.append({"cue": n, "start": round(c["start"], 2), "cps": round(cps, 1), "low_confidence_words": low,
                           "text": text.replace("\n", " ")})
        c["text"] = text
    return {"ass": hdr + "\n".join(ev) + "\n", "srt": "\n".join(srt),
            "cues": [{"start": round(c["start"], 3), "end": round(c["end"], 3), "text": c["text"],
                      "words": [{"w": w["w"], "start": round(w["o_start"], 3), "end": round(w["o_end"], 3)} for w in c["words"]]}
                     for c in cues],
            "review": review, "style": {"font_px": size, "margin_v": mv, "margin_l": ml, "margin_r": mr}}
