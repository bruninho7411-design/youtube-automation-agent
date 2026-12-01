"""Picture layer: face-follow reframing, eased zooms, conservative colour.

Everything is expressed as ffmpeg *expressions of time* inside one filtergraph,
so a clip is resampled once. Pan/zoom are evaluated on a supersampled working
frame (``supersample``) so integer crop offsets move by <1 output pixel: this is
what removes the shimmer that plain ``zoompan`` shows on slow moves."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .timeline import clip_offsets


# ------------------------------------------------------------- geometry ----
def window_norm(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[float, float]:
    """Normalised (w, h) of the source window that has the output aspect and is as large as possible."""
    ao, a_s = out_w / out_h, src_w / src_h
    if abs(ao - a_s) / a_s < 0.01:
        return 1.0, 1.0
    if ao < a_s:
        return (src_h * ao) / src_w, 1.0
    return 1.0, (src_w / ao) / src_h


def _face_track(faces: dict | None, dur: float, hz: float = 10.0) -> np.ndarray | None:
    """Return array [t, cx, cy, size] resampled at ``hz`` with gaps filled; None if no usable face."""
    if not faces:
        return None
    pts = [(s["t"], s["box"][0] + s["box"][2] / 2, s["box"][1] + s["box"][3] / 2, s["box"][3])
           for s in faces["samples"] if s["box"]]
    if len(pts) < 2 or faces.get("detection_rate", 0) < 0.3:
        return None
    a = np.array(pts)
    k = 5
    for c in (1, 2, 3):                                  # median filter removes single-frame outliers
        pad = np.pad(a[:, c], (k // 2, k // 2), mode="edge")
        a[:, c] = np.median(np.stack([pad[i:i + len(a)] for i in range(k)]), axis=0)
    t = np.arange(0, dur + 1e-6, 1.0 / hz)
    return np.stack([t] + [np.interp(t, a[:, 0], a[:, c]) for c in (1, 2, 3)], axis=1)


def _smooth_camera(target: np.ndarray, hz: float, smooth_s: float, deadzone: float, vmax: float) -> np.ndarray:
    """Critically damped follower with a dead zone and a speed cap (units: frame fractions)."""
    tau = max(1e-3, smooth_s / 3.0)
    alpha = 1 - math.exp(-1.0 / (hz * tau))
    p = float(target[0])
    out = np.empty_like(target)
    for i, tg in enumerate(target):
        d = tg - p
        if abs(d) > deadzone:
            step = alpha * (d - math.copysign(deadzone * 0.5, d))
            step = max(-vmax / hz, min(vmax / hz, step))
            p += step
        out[i] = p
    return out


def plan_reframe(tl: dict, faces: dict | None, cfg: dict) -> None:
    src, out = tl["source"], tl["output"]
    wn, hn = window_norm(src["width"], src["height"], out["width"], out["height"])
    rc = cfg["visual"]["reframe"]
    tr = _face_track(faces, src["duration"])
    rf: dict[str, Any] = {"window": {"w": round(wn, 5), "h": round(hn, 5)}, "keys": [], "anchor": []}
    if tr is not None:
        hz = 10.0
        cx = _smooth_camera(tr[:, 1], hz, rc["smooth_s"], rc["deadzone"] * wn, rc["max_speed_per_s"] * wn)
        cy = _smooth_camera(tr[:, 2], hz, rc["smooth_s"], rc["deadzone"] * hn, rc["max_speed_per_s"] * hn)
        # anchor for zooms follows the *raw* (lightly smoothed) face so the face stays put on zoom
        rf["anchor"] = [[round(float(t), 2), round(float(x), 4), round(float(y), 4)]
                        for t, x, y in zip(tr[::5, 0], tr[::5, 1], tr[::5, 2])]
        keys = []
        for t, x, y in zip(tr[::2, 0], cx[::2], cy[::2]):
            x0 = float(np.clip(x - wn / 2, 0, 1 - wn)) if wn < 1 else 0.0
            y0 = float(np.clip(y - hn * rc["headroom"], 0, 1 - hn)) if hn < 1 else 0.0
            keys.append([round(float(t), 2), round(x0, 5), round(y0, 5)])
        rf["keys"] = keys
        rf["mode"] = "face_follow" if (wn < 1 or hn < 1) else "none"
        rf["face_detection_rate"] = faces["detection_rate"]
        rf["backend"] = faces.get("backend")
    else:
        rf["mode"] = "center" if (wn < 1 or hn < 1) else "none"
        rf["keys"] = [[0.0, round((1 - wn) / 2, 5), round((1 - hn) / 2, 5)]]
        rf["anchor"] = [[0.0, 0.5, 0.5]]
    tl["video"]["reframe"] = rf


def _simplify(keys: list[list[float]], tol: float, max_keys: int = 10) -> list[list[float]]:
    """Ramer-Douglas-Peucker on (t, v) for each value column jointly; keeps endpoints."""
    if len(keys) <= 2:
        return keys

    def rdp(lo: int, hi: int, keep: set[int]) -> None:
        t0, t1 = keys[lo][0], keys[hi][0]
        worst, wi = 0.0, -1
        for i in range(lo + 1, hi):
            f = (keys[i][0] - t0) / (t1 - t0 + 1e-9)
            err = max(abs(keys[i][c] - (keys[lo][c] + f * (keys[hi][c] - keys[lo][c]))) for c in range(1, len(keys[0])))
            if err > worst:
                worst, wi = err, i
        if worst > tol and wi >= 0:
            keep.add(wi)
            rdp(lo, wi, keep)
            rdp(wi, hi, keep)
    keep = {0, len(keys) - 1}
    rdp(0, len(keys) - 1, keep)
    out = [keys[i] for i in sorted(keep)]
    while len(out) > max_keys:        # relax until it fits
        tol *= 1.6
        keep = {0, len(keys) - 1}
        rdp(0, len(keys) - 1, keep)
        out = [keys[i] for i in sorted(keep)]
        if tol > 1:
            break
    return out


# ---------------------------------------------------------- expressions ----
def pw_linear(keys: list[tuple[float, float]], var: str = "t") -> str:
    """Piecewise-linear ffmpeg expression through (t, value) keys (clamped outside)."""
    if len(keys) == 1:
        return f"{keys[0][1]:.5f}"
    expr = f"{keys[-1][1]:.5f}"
    for (t0, v0), (t1, v1) in reversed(list(zip(keys, keys[1:]))):
        seg = f"({v0:.5f}+({v1 - v0:.5f})*({var}-{t0:.3f})/{max(t1 - t0, 1e-3):.3f})"
        expr = f"if(lt({var},{t1:.3f}),{seg},{expr})"
    return f"if(lt({var},{keys[0][0]:.3f}),{keys[0][1]:.5f},{expr})"


def _smooth(x: str) -> str:
    return f"(({x})*({x})*(3-2*({x})))"


def zoom_expr(events: list[dict], var: str = "t") -> str | None:
    if not events:
        return None
    terms = []
    for e in events:
        amp = e["to"] - 1.0
        if amp <= 0:
            continue
        if e["ease_in"] <= 0 and e["ease_out"] <= 0:
            terms.append(f"{amp:.4f}*gte({var},{e['t0']:.3f})*lt({var},{e['t1']:.3f})")
            continue
        up = _smooth(f"clip(({var}-{e['t0']:.3f})/{max(e['ease_in'], 1e-3):.3f},0,1)")
        dn = _smooth(f"clip(({var}-{e['t1'] - e['ease_out']:.3f})/{max(e['ease_out'], 1e-3):.3f},0,1)")
        terms.append(f"{amp:.4f}*({up}-{dn})")
    return "(1+" + "+".join(terms) + ")" if terms else None


def peak_zoom(events: list[dict]) -> float:
    return max([e["to"] for e in events] + [1.0])


# ------------------------------------------------------------ the graph ----
def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def build_video_graph(tl: dict, cfg: dict, *, scale: float = 1.0, in_label: str = "0:v",
                      ass_path: str | None = None, fonts_dir: str | None = None,
                      color_filter: str | None = None) -> tuple[str, str]:
    """Return (filtergraph, output label). ``scale`` shrinks the output for drafts."""
    from .util import ff_path
    src, out = tl["source"], tl["output"]
    ow, oh = _even(out["width"] * scale), _even(out["height"] * scale)
    fps = out["fps"]
    ss = float(cfg["visual"]["supersample"])
    rf = tl["video"]["reframe"]
    wn, hn = rf["window"]["w"], rf["window"]["h"]
    offs = clip_offsets(tl)
    n = len(tl["clips"])
    parts: list[str] = []
    # source scaled so that the crop window has exactly the supersampled output size
    SW = _even(ow * ss / wn)
    SH = _even(oh * ss / hn)
    cw, ch = _even(ow * ss), _even(oh * ss)
    pre = f"[{in_label}]fps={fps:g}"
    if color_filter:
        pre += f",{color_filter}"
    pre += f",split={n}" + "".join(f"[v{i}]" for i in range(n))
    parts.append(pre)
    anchor = rf.get("anchor") or [[0.0, 0.5, 0.5]]
    for i, c in enumerate(tl["clips"]):
        a, b = c["src_in"], c["src_out"]
        evs = [z for z in tl["video"]["zoom"] if z["clip"] == i]
        # exact integer frame selection (clips are frame-quantised): no float timestamp can add or drop a frame
        chain = [f"[v{i}]trim=start_frame={int(round(a * fps))}:end_frame={int(round(b * fps))},setpts=PTS-STARTPTS"]
        chain.append(f"scale={SW}:{SH}:flags=lanczos")
        if wn < 1 or hn < 1:
            ks = [(k[0] - a, k[1], k[2]) for k in rf["keys"] if a - 1.0 <= k[0] <= b + 1.0] or \
                 [(0.0, rf["keys"][-1][1], rf["keys"][-1][2])]
            ks = [[t, x, y] for t, x, y in ks]
            ks = _simplify(ks, 0.004)
            xs = pw_linear([(t, x * SW) for t, x, _ in ks])
            ys = pw_linear([(t, y * SH) for t, _, y in ks])
            chain.append(f"crop={cw}:{ch}:x='{xs}':y='{ys}'")
        z = zoom_expr(evs)
        if z:
            # anchor in window coordinates (0..1): face centre inside the window
            ak = [(k[0] - a, k[1], k[2]) for k in anchor if a - 1.0 <= k[0] <= b + 1.0] or [(0.0, 0.5, 0.5)]
            ak = [[t, x, y] for t, x, y in ak]
            ak = _simplify(ak, 0.01, 6)
            if wn < 1 or hn < 1:
                wk = [(k[0] - a, k[1], k[2]) for k in rf["keys"] if a - 1.0 <= k[0] <= b + 1.0] or [(0.0, 0.0, 0.0)]
            ax_pts = [(t, float(np.clip((x - (np.interp(t, [q[0] for q in wk], [q[1] for q in wk]) if wn < 1 else 0.0)) / wn, 0.05, 0.95)))
                      for t, x, _ in ak] if (wn < 1 or hn < 1) else [(t, x) for t, x, _ in ak]
            ay_pts = [(t, float(np.clip((y - (np.interp(t, [q[0] for q in wk], [q[2] for q in wk]) if hn < 1 else 0.0)) / hn, 0.05, 0.95)))
                      for t, _, y in ak] if (wn < 1 or hn < 1) else [(t, y) for t, _, y in ak]
            axe, aye = pw_linear(ax_pts), pw_linear(ay_pts)
            chain.append(f"scale=w='trunc({cw}*{z}/2)*2':h='trunc({ch}*{z}/2)*2':eval=frame:flags=bicubic")
            chain.append(f"crop={cw}:{ch}:x='({axe})*({cw}*{z}-{cw})':y='({aye})*({ch}*{z}-{ch})'")
        chain.append(f"scale={ow}:{oh}:flags=lanczos,setsar=1,format=yuv420p")
        parts.append(",".join(chain) + f"[c{i}]")
    parts.append("".join(f"[c{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vcat]")
    last = "vcat"
    if ass_path:
        fd = f":fontsdir='{ff_path(fonts_dir)}'" if fonts_dir else ""
        parts.append(f"[{last}]ass=filename='{ff_path(ass_path)}'{fd}[vout]")
        last = "vout"
    return ";\n".join(parts), last


# --------------------------------------------------------------- colour ----
def plan_color(exposure: dict, cfg: dict) -> dict:
    """Conservative auto-correction with hard caps: it only corrects what is clearly off."""
    cc = cfg["visual"]["color"]
    if not cc["auto"] or not exposure.get("frames"):
        return {"mode": "off"}
    luma = exposure["luma"]
    # "luma" is the scene mean; dark-room talking heads are legitimately low-key, so the target
    # is a floor, not a mid-grey: correct only below 0.30 or above 0.66.
    gamma = 0.0
    if luma < 0.30:
        gamma = min(cc["max_gamma"], (0.30 - luma) * 0.8)
    elif luma > 0.66:
        gamma = -min(cc["max_gamma"], (luma - 0.66) * 0.8)
    spread = exposure["p98"] - exposure["p2"]
    contrast = min(cc["max_contrast"], max(0.0, (0.82 - spread) * 0.25)) if spread < 0.82 else 0.0
    rb = (exposure["gw_r"] - 1.0, exposure["gw_b"] - 1.0)
    # gray-world is unreliable in coloured rooms: apply at most a quarter of the cast
    wr = float(np.clip(-rb[0] * 0.25, -cc["max_wb"], cc["max_wb"]))
    wb = float(np.clip(-rb[1] * 0.25, -cc["max_wb"], cc["max_wb"]))
    return {"mode": "auto", "gamma": round(1.0 + gamma, 3), "contrast": round(1.0 + contrast, 3),
            "red_shift": round(wr, 3), "blue_shift": round(wb, 3), "measured": {k: round(v, 3) for k, v in exposure.items() if isinstance(v, float)}}


def color_filter(color: dict | None) -> str | None:
    if not color or color.get("mode") != "auto":
        return None
    parts = []
    if abs(color["gamma"] - 1) > 0.01 or abs(color["contrast"] - 1) > 0.01:
        parts.append(f"eq=gamma={color['gamma']}:contrast={color['contrast']}")
    if abs(color["red_shift"]) > 0.004 or abs(color["blue_shift"]) > 0.004:
        parts.append(f"colorbalance=rm={color['red_shift']}:bm={color['blue_shift']}:rs={color['red_shift'] / 2}:bs={color['blue_shift'] / 2}")
    return ",".join(parts) or None
