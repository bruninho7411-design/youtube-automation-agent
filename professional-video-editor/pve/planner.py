"""Editorial planner: turns transcript + audio + faces into timeline decisions.

Design rules (why this is not "cut the silence"):
  * a cut is placed in a *measured* silent stretch, never inside a voiced run, and
    it never trusts transcript timestamps alone (Whisper pads/clips word edges);
  * pauses are shaped by what they are (sentence end, clause, mid-phrase, dramatic)
    instead of one global threshold;
  * disfluencies are removed by kind: lexical fillers, acoustic hesitations that
    the ASR did not transcribe, stutters/false starts, and repeated takes;
  * every decision carries a reason and a confidence, ambiguous ones are flagged
    ``needs_review`` for the agent's semantic pass instead of being guessed;
  * zooms follow emphasis, not a metronome, and are budgeted.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any

import numpy as np

from . import analyze as A
from .timeline import add_decision, new_timeline, src_to_out
from .util import deep_merge

_PUNCT = re.compile(r"[^\w'’-]+", re.UNICODE)


def norm(w: str) -> str:
    w = unicodedata.normalize("NFC", w.lower())
    return _PUNCT.sub("", w)


def _sentence_end(raw: str) -> bool:
    return bool(re.search(r"[.!?…]+[\"')\]]*$", raw))


def _clause_end(raw: str) -> bool:
    return bool(re.search(r"[,;:–—]+[\"')\]]*$", raw))


FUNCTION_WORDS = frozenset(
    "a an as at be by do he i if in is it me my no of on or so to up us we the and but for not you "
    "o e é os as um de do da em no na ao se te eu ou já lá aí ele ela nós que com por pra mas".split())


# ----------------------------------------------------------- voiced mask ----
class Voicing:
    """Voiced/unvoiced classification of the 10 ms envelope with closure bridging."""

    def __init__(self, env: np.ndarray, cfg: dict):
        c = cfg["planner"]["cut"]
        self.env = env
        self.floor = A.noise_floor_db(env)
        self.level = A.speech_level_db(env)
        thr = self.floor + max(c["voiced_margin_db"], c["voiced_frac"] * (self.level - self.floor))
        self.thr = thr
        m = env > thr
        # median(3) removes isolated clicks, then bridge short gaps (stop closures inside words)
        m = (np.convolve(m.astype(int), np.ones(3, int), "same") >= 2)
        gap = int(round(c["close_gap_s"] / A.ENV_HOP))
        i, n = 0, len(m)
        while i < n:
            if not m[i]:
                j = i
                while j < n and not m[j]:
                    j += 1
                if 0 < i and j < n and (j - i) <= gap:
                    m[i:j] = True
                i = j
            else:
                i += 1
        self.mask = m

    def idx(self, t: float) -> int:
        return min(max(int(round(t / A.ENV_HOP)), 0), len(self.mask) - 1)

    def first_voiced_after(self, t: float, limit: float) -> float | None:
        i, j = self.idx(t), self.idx(limit)
        seg = np.nonzero(self.mask[i:j + 1])[0]
        return (i + int(seg[0])) * A.ENV_HOP if len(seg) else None

    def last_voiced_before(self, t: float, limit: float) -> float | None:
        j, i = self.idx(t), self.idx(limit)
        seg = np.nonzero(self.mask[i:j + 1])[0]
        return (i + int(seg[-1]) + 1) * A.ENV_HOP if len(seg) else None

    def runs_in(self, a: float, b: float) -> list[tuple[float, float]]:
        i, j = self.idx(a), self.idx(b)
        out, k = [], i
        seg = self.mask[i:j + 1]
        start = None
        for off, v in enumerate(seg):
            if v and start is None:
                start = off
            elif not v and start is not None:
                out.append(((i + start) * A.ENV_HOP, (i + off) * A.ENV_HOP))
                start = None
        if start is not None:
            out.append(((i + start) * A.ENV_HOP, (i + len(seg)) * A.ENV_HOP))
        return out

    def quietest(self, a: float, b: float) -> float:
        """Time of minimum energy in [a, b] (centre of the quietest 30 ms)."""
        i, j = self.idx(a), self.idx(b)
        if j <= i:
            return a
        seg = self.env[i:j + 1]
        k = np.convolve(seg, np.ones(3) / 3, "same") if len(seg) >= 3 else seg
        return (i + int(np.argmin(k))) * A.ENV_HOP


# ------------------------------------------------------------ tokenising ----
def tokens_from(words: list[dict]) -> list[dict]:
    toks = []
    for k, w in enumerate(words):
        n = norm(w["w"])
        if not n:
            continue
        toks.append({"i": len(toks), "raw": w["w"], "n": n, "start": w["start"], "end": w["end"],
                     "p": w.get("p", 1.0), "sent_end": _sentence_end(w["w"]), "clause_end": _clause_end(w["w"]),
                     "remove": None})
    return toks


# --------------------------------------------------------- disfluencies ----
def _mark(tok: dict, kind: str, reason: str, conf: float, review: bool = False) -> None:
    if tok["remove"] is None or conf > tok["remove"]["conf"]:
        tok["remove"] = {"kind": kind, "reason": reason, "conf": conf, "review": review}


def find_lexical_fillers(toks: list[dict], lang: str, cfg: dict) -> None:
    pc = cfg["planner"]
    fill = set(pc["fillers"].get(lang, pc["fillers"]["en"]))
    amb = set(pc["ambiguous_fillers"].get(lang, []))
    # words that are also real words: removed only when clearly set apart (isolated by pauses or drawn out)
    homographs = {"é", "né", "so", "ah", "eh", "este", "pues"}
    for k, t in enumerate(toks):
        dur = t["end"] - t["start"]
        prev_gap = t["start"] - toks[k - 1]["end"] if k else 1.0
        next_gap = toks[k + 1]["start"] - t["end"] if k + 1 < len(toks) else 1.0
        if t["n"] in fill and len(t["n"]) <= 6:
            if t["n"] in homographs:
                isolated = prev_gap >= 0.15 and next_gap >= 0.15
                if not (isolated or dur >= 0.45):
                    continue
                _mark(t, "filler", f"possible filler '{t['n']}' (also a real word)", 0.5, review=True)
            else:
                _mark(t, "filler", f"lexical filler '{t['n']}'", 0.9)
        elif t["n"] in amb:
            if prev_gap >= 0.2 and next_gap >= 0.2 and dur < 0.55:
                _mark(t, "filler", f"isolated discourse marker '{t['n']}'", 0.5, review=True)


def find_repetitions(toks: list[dict], cfg: dict) -> None:
    n_t = len(toks)
    # immediate n-gram repeats (n=3..1): "o primeiro o primeiro passo"
    for n in (4, 3, 2, 1):
        i = 0
        while i + 2 * n <= n_t:
            a = [t["n"] for t in toks[i:i + n]]
            b = [t["n"] for t in toks[i + n:i + 2 * n]]
            gap = toks[i + n]["start"] - toks[i + n - 1]["end"]
            if a == b and gap < 1.0 and not any(t["remove"] for t in toks[i:i + n]):
                first = toks[i:i + n]
                if n == 1:
                    t = first[0]
                    dur = t["end"] - t["start"]
                    stutter = dur < 0.2 or t["p"] < 0.6 or len(t["n"]) <= 1
                    if stutter and len(t["n"]) >= 1 and gap < 0.45:
                        _mark(t, "repeat", f"stutter '{t['n']}'", 0.8)
                    else:
                        t["flag"] = "possible intentional repetition (kept)"
                else:
                    for t in first:
                        _mark(t, "repeat", f"repeated phrase '{' '.join(a)}'", 0.85)
                i += n
            else:
                i += 1
    # false starts: token that is a strict prefix of the next one ("pri primeiro").
    # A real short word that happens to prefix the next one ("on one", "a and", "de dentro") is NOT a fragment.
    for k in range(n_t - 1):
        a, b = toks[k], toks[k + 1]
        if a["n"] in FUNCTION_WORDS and a["p"] >= 0.5:
            continue
        if len(a["n"]) >= 1 and len(b["n"]) > len(a["n"]) and b["n"].startswith(a["n"]) and \
                (a["end"] - a["start"]) < 0.4 and b["start"] - a["end"] < 0.5 and not a["remove"] and len(a["n"]) <= 4:
            _mark(a, "false_start", f"fragment '{a['n']}' restarted as '{b['n']}'", 0.7, review=True)


def split_phrases(toks: list[dict], gap_s: float) -> list[list[dict]]:
    ph, cur = [], []
    for k, t in enumerate(toks):
        if cur and (toks[k - 1]["sent_end"] or t["start"] - toks[k - 1]["end"] >= gap_s):
            ph.append(cur)
            cur = []
        cur.append(t)
    if cur:
        ph.append(cur)
    return ph


def find_retakes(toks: list[dict], cfg: dict) -> list[dict]:
    """Phrase said twice: keep the later, better take, remove the earlier one."""
    rc = cfg["planner"]["repeat"]
    phrases = split_phrases(toks, rc["max_phrase_gap_s"] / 6)
    found = []
    for a in range(len(phrases)):
        pa = [t for t in phrases[a] if not t["remove"]]
        if len(pa) < rc["min_words"]:
            continue
        for b in range(a + 1, min(a + 4, len(phrases))):
            pb = [t for t in phrases[b] if not t["remove"]]
            if len(pb) < rc["min_words"] or pb[0]["start"] - pa[-1]["end"] > rc["window_s"]:
                continue
            sa, sb = [t["n"] for t in pa], [t["n"] for t in pb]
            ratio = difflib.SequenceMatcher(None, sa, sb).ratio()
            # restart: the earlier phrase is the opening of the later one
            head = difflib.SequenceMatcher(None, sa, sb[:len(sa)]).ratio()
            lead = 0
            while lead < min(len(sa), len(sb)) and sa[lead] == sb[lead]:
                lead += 1
            # truncated restart: the earlier phrase is the opening of the later one, its last word cut short
            # ("a segunda dica é usar legem" -> "a segunda dica é usar legendas claras ...")
            cut_tail = lead >= len(sa) - 1 and lead >= 3 and len(sb) > len(sa) and \
                (lead == len(sa) or difflib.SequenceMatcher(None, sa[-1], sb[lead]).ratio() >= 0.6)
            if cut_tail:
                head = max(head, 0.95)
            if ratio >= rc["similarity"] or (head >= 0.85 and len(sb) > len(sa)):
                pa_p = np.mean([t["p"] for t in pa])
                pb_p = np.mean([t["p"] for t in pb])
                keep_earlier = (pb_p + 0.15 < pa_p) and len(sb) < 0.6 * len(sa)
                loser, winner = (pb, pa) if keep_earlier else (pa, pb)
                for t in loser:
                    _mark(t, "retake", f"repeated take (similarity {max(ratio, head):.2f}); kept the "
                                       f"{'earlier' if keep_earlier else 'later'} one", 0.85 if ratio >= 0.9 else 0.7,
                          review=ratio < 0.9)
                found.append({"loser": (loser[0]["start"], loser[-1]["end"]), "ratio": round(max(ratio, head), 2)})
                break
    return found


def find_acoustic_vocalizations(toks: list[dict], vo: Voicing, dur: float, cfg: dict) -> list[dict]:
    """Voiced runs between words that the ASR did not transcribe (hum, uh, breath-with-voice)."""
    ac = cfg["planner"]["acoustic_filler"]
    if not ac["enabled"]:
        return []
    out = []
    bounds = [(0.0, toks[0]["start"])] + [(toks[k]["end"], toks[k + 1]["start"]) for k in range(len(toks) - 1)] \
        + [(toks[-1]["end"], dur)]
    for a, b in bounds:
        a2, b2 = a + 0.04, b - 0.04          # ignore tails of the neighbouring words
        if b2 - a2 < ac["min_s"]:
            continue
        for ra, rb in vo.runs_in(a2, b2):
            seg = vo.env[vo.idx(ra):vo.idx(rb) + 1]
            if rb - ra >= ac["min_s"] and rb - ra <= ac["max_s"] and \
                    float(np.mean(seg)) > vo.floor + ac["min_above_floor_db"]:
                out.append({"start": ra, "end": rb, "conf": 0.6})
    return out


# -------------------------------------------------------------- emphasis ----
def emphasis_scores(toks: list[dict], vo: Voicing, lang: str, expression: dict | None = None) -> None:
    kept = [t for t in toks if not t["remove"]]
    if not kept:
        return
    en = np.array([float(np.mean(vo.env[vo.idx(t["start"]):vo.idx(t["end"]) + 1])) for t in kept])
    du = np.array([(t["end"] - t["start"]) / max(1, len(t["n"])) for t in kept])
    zE = (en - en.mean()) / (en.std() + 1e-6)
    zD = (du - du.mean()) / (du.std() + 1e-6)
    prev_end = 0.0
    for k, t in enumerate(kept):
        pause_before = t["start"] - prev_end if k else 0.0
        bonus = 0.5 if pause_before >= 0.4 else 0.0
        if re.search(r"\d", t["n"]):
            bonus += 0.6
        if len(t["n"]) < 4:
            bonus -= 0.8           # short function words are not emphasis targets
        face = 0.0
        if expression and expression.get("samples"):
            ts = np.array([r["t"] for r in expression["samples"]])
            es = np.array([r.get("energy_z", 0.0) for r in expression["samples"]])
            m = (ts >= t["start"] - 0.15) & (ts <= t["end"] + 0.25)
            face = float(np.clip(es[m].max(), -1, 3)) * 0.35 if m.any() else 0.0
        t["emph"] = round(float(0.6 * zE[k] + 0.4 * zD[k] + bonus + face), 2)
        t["face_energy"] = round(face, 2)
        prev_end = t["end"]


# ------------------------------------------------------------- the plan ----
def plan(src: str, transcript: dict, env: np.ndarray, cfg: dict, *, faces: dict | None = None,
         scenes: list[dict] | None = None, overrides: dict | None = None, expression: dict | None = None,
         out_size: tuple[int, int] | None = None) -> dict[str, Any]:
    pcfg = cfg["planner"]
    ov = overrides or {}
    dur = len(env) * A.ENV_HOP
    lang = transcript.get("language", "en")
    toks = tokens_from(transcript["words"])
    if not toks:
        raise ValueError("empty transcript: nothing to plan from")
    vo = Voicing(env, cfg)

    find_lexical_fillers(toks, lang, cfg)
    find_repetitions(toks, cfg)
    retakes = find_retakes(toks, cfg)
    emphasis_scores(toks, vo, lang, expression)

    # agent overrides ------------------------------------------------------
    for a, b in ov.get("keep_spans", []):
        for t in toks:
            if t["start"] < b and t["end"] > a:
                t["remove"] = None
                t["protected"] = True
    for a, b in ov.get("remove_spans", []):
        for t in toks:
            if t["start"] >= a - 0.02 and t["end"] <= b + 0.02:
                _mark(t, "agent", "removed by editorial override", 1.0)

    vocal = find_acoustic_vocalizations(toks, vo, dur, cfg)

    tl_w, tl_h = out_size or (cfg["output"]["width"], cfg["output"]["height"])
    tl = new_timeline(src, tl_w, tl_h, cfg["output"].get("fps", 30), cfg.get("name", "custom"))

    cc = pcfg["cut"]
    pz = pcfg["pause"]
    kept = [t for t in toks if not t["remove"] or t["remove"]["conf"] < 0.6]
    # removals under 0.6 confidence are NOT applied: they are reported for the semantic review pass.
    for t in toks:
        if t["remove"] and t not in kept:
            add_decision(tl, t["remove"]["kind"], "remove", t["remove"]["reason"], t_src=(t["start"], t["end"]),
                         conf=t["remove"]["conf"], review=t["remove"]["review"], text=t["raw"])
    for t in toks:
        if t in kept and t["remove"]:
            add_decision(tl, t["remove"]["kind"], "kept_flagged", t["remove"]["reason"] + " - not applied (low confidence)",
                         t_src=(t["start"], t["end"]), conf=t["remove"]["conf"], review=True, text=t["raw"])
        elif t.get("flag"):
            add_decision(tl, "repeat", "kept_flagged", t["flag"], t_src=(t["start"], t["end"]), conf=0.5, review=True,
                         text=t["raw"])
    if not kept:
        raise ValueError("every word was marked for removal; refusing to produce an empty cut")

    # voice edges (refine ASR timestamps with the audio itself) ---------------
    def voice_start(t, prev_end):
        """Start of the voiced run that begins this word (ignores voiced tails of removed neighbours)."""
        runs = vo.runs_in(max(0.0, t["start"] - 0.25), t["start"] + 0.2)
        for ra, rb in runs:
            if rb >= t["start"] - 0.03:
                return min(ra, t["start"]) if ra > prev_end - 0.001 else t["start"]
        return t["start"]

    def voice_end(t, next_start):
        runs = [r for r in vo.runs_in(max(0.0, t["end"] - 0.25), t["end"] + 0.25) if r[0] <= t["end"] + 0.03]
        return runs[-1][1] if runs and runs[-1][1] > t["start"] else t["end"]

    # segments: sequence of (src_in, src_out)
    segs: list[list[float]] = []
    first, last = kept[0], kept[-1]
    prev_end = 0.0
    start_v = voice_start(first, 0.0)
    cur_in = max(0.0, start_v - cc["head_pad"])
    junction_kinds: list[str] = []
    n_kept = len(kept)
    for k in range(n_kept - 1):
        a, b = kept[k], kept[k + 1]
        a_end = voice_end(a, b["start"])
        b_start = voice_start(b, a["end"])
        G = b_start - a_end
        removed_between = [t for t in toks if t["remove"] and t not in kept and a["end"] - 1e-3 <= t["start"] and t["end"] <= b["start"] + 1e-3]
        vocs = [v for v in vocal if v["start"] >= a_end - 0.02 and v["end"] <= b_start + 0.02]
        has_removal = bool(removed_between or vocs)
        kind = "sentence" if a["sent_end"] else "clause" if a["clause_end"] else "mid"
        dramatic = (b.get("emph", 0) >= pz["dramatic_emphasis_z"] and kind != "mid") or \
                   (a["raw"].rstrip().endswith("?") and kind == "sentence")
        if not has_removal:
            if G <= pz["natural_max"]:
                continue                                    # a natural pause: untouched
            if G > pz["dead_air_over"]:
                keep, why = pz["dead_air_keep"], "dead air"
            elif dramatic and G <= 1.6:
                keep, why = min(G, pz["dramatic_keep"]), "dramatic pause preserved"
            else:
                keep = {"sentence": pz["sentence_keep"], "clause": pz["clause_keep"], "mid": pz["mid_keep"]}[kind]
                why = f"{kind} pause shaped"
            if G <= keep + 0.05:
                continue
            tail = keep / 2
            out_at = vo.quietest(a_end + max(0.0, tail - 0.03), a_end + tail + 0.03)
            in_at = vo.quietest(b_start - tail - 0.03, b_start - max(0.0, tail - 0.03))
            if in_at - out_at < 0.12:
                continue
            segs.append([cur_in, out_at])
            cur_in = in_at
            add_decision(tl, "pause", "shorten", f"{why}: {G:.2f}s -> {keep:.2f}s", t_src=(out_at, in_at), conf=0.9,
                         removed=round(in_at - out_at, 3), pause_kind=kind)
            junction_kinds.append("pause")
        else:
            keep = pz["join_keep_sentence"] if a["sent_end"] else pz["join_keep_other"]
            # silence available right after a / right before b, around the removed material
            # silent stretches are taken from the MEASURED voicing mask, never from ASR token times
            fv = vo.first_voiced_after(a_end + 0.005, b_start - 0.005)
            lv = vo.last_voiced_before(b_start - 0.005, a_end + 0.005)
            first_voiced = fv if fv is not None else b_start
            last_voiced = lv if lv is not None else a_end
            L = max(0.0, first_voiced - a_end)
            R = max(0.0, b_start - last_voiced)
            ka, kb = min(L - 0.02, keep / 2) if L > 0.06 else 0.0, min(R - 0.02, keep / 2) if R > 0.06 else 0.0
            ka, kb = max(0.0, ka), max(0.0, kb)
            out_at = vo.quietest(a_end + max(0.0, ka - 0.03), min(first_voiced, a_end + ka + 0.03)) if ka else a_end + 0.015
            in_at = vo.quietest(max(last_voiced, b_start - kb - 0.03), b_start - max(0.0, kb - 0.03)) if kb else b_start - 0.015
            if in_at - out_at <= 0.05:
                add_decision(tl, "join", "kept_unsafe", "no silent point around the removable material: left in place rather than cutting through a voiced run",
                             t_src=(min(a_end, b_start), max(a_end, b_start)), conf=0.9, review=True)
                continue
            risky = bool(vo.env[vo.idx(out_at)] > vo.floor + 14 or vo.env[vo.idx(in_at)] > vo.floor + 14)
            segs.append([cur_in, out_at])
            cur_in = in_at
            junction_kinds.append("jump")
            add_decision(tl, "join", "cut", "removed " + ", ".join(sorted({(t["remove"]["kind"]) for t in removed_between}
                         | ({"hesitation"} if vocs else set()))) + f" ({in_at - out_at:.2f}s)", t_src=(out_at, in_at),
                         conf=0.85, review=risky, risky_cut=risky, removed=round(in_at - out_at, 3))
    end_v = voice_end(last, dur)
    segs.append([cur_in, min(dur, end_v + cc["tail_pad"])])

    # drop tiny clips by merging them into the following one (avoid flicker cuts)
    merged: list[list[float]] = []
    for s in segs:
        if s[1] - s[0] < cc["min_clip_s"] and merged:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(s)
    for i, (a, b) in enumerate(merged):
        tl["clips"].append({"id": i, "src_in": round(a, 3), "src_out": round(b, 3),
                            "reason": "kept speech" if i == 0 else junction_kinds[min(i - 1, len(junction_kinds) - 1)]})

    # words that survive, in source time, with output mapping ------------------
    tl["words"] = [{"w": t["raw"], "n": t["n"], "start": t["start"], "end": t["end"], "p": t["p"],
                    "emph": t.get("emph", 0.0)} for t in kept]

    # reframe, zoom, sfx ---------------------------------------------------------
    from . import visual
    visual.plan_reframe(tl, faces, cfg)
    plan_zooms(tl, kept, cfg, scenes or [], faces, ov)
    plan_sfx(tl, kept, cfg, scenes or [], ov)
    from .planner_audio import plan_audio
    plan_audio(tl, cfg)
    tl["captions"]["vocabulary"] = dict(ov.get("vocabulary", {}))
    tl["stats"] = summarize(tl, toks, dur)
    tl["editorial_brief"] = editorial_brief(toks, kept, tl)
    return tl


def summarize(tl: dict, toks: list[dict], src_dur: float) -> dict:
    from .timeline import total_duration
    by_kind: dict[str, float] = {}
    for d in tl["decisions"]:
        if d["action"] in ("remove", "cut", "shorten") and "src" in d:
            by_kind[d["kind"]] = by_kind.get(d["kind"], 0.0) + (d.get("removed") or (d["src"][1] - d["src"][0]))
    out = total_duration(tl)
    return {"source_duration": round(src_dur, 2), "output_duration": round(out, 2),
            "removed_seconds_by_kind": {k: round(v, 2) for k, v in by_kind.items()},
            "clips": len(tl["clips"]), "words_total": len(toks),
            "words_removed": sum(1 for t in toks if t["remove"] and t["remove"]["conf"] >= 0.6),
            "needs_review": sum(1 for d in tl["decisions"] if d.get("needs_review"))}


def editorial_brief(toks: list[dict], kept: list[dict], tl: dict) -> dict:
    """Compact, LLM-readable view for the semantic pass (hook, key sentences, doubts)."""
    sents, cur = [], []
    for t in kept:
        cur.append(t)
        if t["sent_end"]:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    stop = set("a o os as de do da dos das e que um uma para por com em no na the and of to in is it that this".split())
    out = []
    for i, s in enumerate(sents):
        text = " ".join(t["raw"] for t in s)
        content = [t["n"] for t in s if t["n"] not in stop and len(t["n"]) > 3]
        score = len(set(content)) * 0.3 + (1.5 if "?" in text else 0) + (1.0 if re.search(r"\d", text) else 0) \
            + max(t.get("emph", 0) for t in s) * 0.4 + (2.0 if i == 0 else 0)
        out.append({"id": i, "start": round(s[0]["start"], 2), "end": round(s[-1]["end"], 2), "text": text,
                    "importance": round(score, 2), "emphasis_words": [t["raw"] for t in s if t.get("emph", 0) >= 1.25]})
    return {"sentences": out,
            "hook_candidate": max(out, key=lambda s: s["importance"])["id"] if out else None,
            "review_items": [d for d in tl["decisions"] if d.get("needs_review")]}


# ------------------------------------------------------------ zoom / sfx ----
def _ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def plan_zooms(tl: dict, kept: list[dict], cfg: dict, scenes: list[dict], faces: dict | None, ov: dict) -> None:
    zc = cfg["planner"]["zoom"]
    if not zc["enabled"]:
        return
    from .timeline import clip_offsets, total_duration
    offs = clip_offsets(tl)
    clips = tl["clips"]
    total = total_duration(tl)
    last_end_out = -1e9
    events = []
    # emphasis targets are content words: short function words ("a", "de", "the") never anchor a zoom
    cand = sorted([t for t in kept if t.get("emph", 0) >= zc["emphasis_z"] and len(t["n"]) >= 4], key=lambda t: t["start"])
    nz = 0
    budget = max(1, int(zc["per_min_max"] * total / 60.0 + 0.5))
    for t in cand:
        o = src_to_out(tl, t["start"])
        if o is None:
            continue
        ci = next(i for i, c in enumerate(clips) if c["src_in"] - 1e-6 <= t["start"] <= c["src_out"] + 1e-6)
        clip_len = clips[ci]["src_out"] - clips[ci]["src_in"]
        local = t["start"] - clips[ci]["src_in"]
        if clip_len < zc["min_clip_for_zoom_s"] or o - last_end_out < zc["min_spacing_s"] or nz >= budget:
            continue
        if any(a <= o <= b for a, b in ov.get("no_zoom", [])):
            continue
        t0 = max(0.0, local - 0.25)
        t1 = min(clip_len, t0 + zc["ease_in_s"] + zc["hold_max_s"] + zc["ease_out_s"])
        if t1 - t0 < zc["ease_in_s"] + 0.5:
            continue
        amt = zc["min"] + (zc["max"] - zc["min"]) * min(1.0, (t["emph"] - zc["emphasis_z"]) / 1.5)
        events.append({"clip": ci, "t0": round(t0, 3), "t1": round(t1, 3), "from": 1.0, "to": round(amt, 3),
                       "ease_in": zc["ease_in_s"], "ease_out": zc["ease_out_s"], "kind": "emphasis",
                       "reason": f"emphasis on '{t['raw']}' (z={t['emph']})"})
        last_end_out = offs[ci] + t1
        nz += 1
    for f in ov.get("force_zoom", []):
        oi = None
        for i, c in enumerate(clips):
            if offs[i] <= f["t_out"] <= offs[i] + (c["src_out"] - c["src_in"]):
                oi = i
        if oi is None:
            continue
        loc = f["t_out"] - offs[oi]
        events.append({"clip": oi, "t0": round(loc, 3), "t1": round(min(loc + 3.0, clips[oi]["src_out"] - clips[oi]["src_in"]), 3),
                       "from": 1.0, "to": f.get("to", 1.08), "ease_in": 0.4, "ease_out": 0.5, "kind": "agent",
                       "reason": f.get("reason", "agent override")})
    # jump-cut masking: every second clip of a continuous take gets a constant small punch-in
    if zc["jumpcut_punch_enabled"] and len(clips) > 1:
        has = {e["clip"] for e in events}
        jumps = [i for i in range(1, len(clips)) if clips[i]["reason"] == "jump"]
        allowed = int(len(jumps) * zc["jumpcut_punch_max_ratio"] + 0.5)
        toggle = False
        used = 0
        for i in range(1, len(clips)):
            if clips[i]["reason"] != "jump":
                toggle = False
                continue
            toggle = not toggle
            if toggle and i not in has and used < allowed and \
                    clips[i]["src_out"] - clips[i]["src_in"] >= 1.0:
                events.append({"clip": i, "t0": 0.0, "t1": round(clips[i]["src_out"] - clips[i]["src_in"], 3),
                               "from": zc["jumpcut_punch"], "to": zc["jumpcut_punch"], "ease_in": 0.0, "ease_out": 0.0,
                               "kind": "jumpcut_punch", "reason": "alternate framing hides a jump cut"})
                used += 1
    events.sort(key=lambda e: (e["clip"], e["t0"]))
    tl["video"]["zoom"] = events


def plan_sfx(tl: dict, kept: list[dict], cfg: dict, scenes: list[dict], ov: dict) -> None:
    """Propose sparse sound effects (requests, not files). The agent / user library fills ``file``."""
    sc = cfg["planner"]["sfx"]
    tl["audio"]["sfx"] = []
    if not sc["enabled"]:
        return
    from .timeline import total_duration
    total = total_duration(tl)
    budget = max(0, int(sc["per_min_max"] * total / 60.0 + 0.5))
    last = -1e9
    for z in tl["video"]["zoom"]:
        if len(tl["audio"]["sfx"]) >= budget:
            break
        if z["kind"] != "emphasis":
            continue
        from .timeline import clip_offsets
        t_out = clip_offsets(tl)[z["clip"]] + z["t0"] + 0.2
        if t_out - last < sc["min_gap_s"]:
            continue
        tl["audio"]["sfx"].append({"t_out": round(t_out, 3), "category": "soft_hit", "file": None,
                                   "query": "soft impact, low, subtle", "gain_db": sc["gain_db"],
                                   "reason": z["reason"], "priority": 2})
        last = t_out
    for s in ov.get("sfx", []):
        tl["audio"]["sfx"].append({"file": s.get("file"), "t_out": s["t_out"], "category": s.get("category", "agent"),
                                   "gain_db": s.get("gain_db", sc["gain_db"]), "reason": s.get("reason", "agent"),
                                   "priority": 1, "query": s.get("query")})
