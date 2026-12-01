"""CMX3600 EDL export so the cut can be opened in Premiere / DaVinci Resolve for hand finishing."""
from __future__ import annotations

from pathlib import Path

from .timeline import clip_offsets


def _tc(t: float, fps: float) -> str:
    f = int(round(t * fps))
    fi = int(round(fps))
    return f"{f // (fi * 3600):02d}:{(f // (fi * 60)) % 60:02d}:{(f // fi) % 60:02d}:{f % fi:02d}"


def write_edl(tl: dict, path: str | Path) -> str:
    fps = float(tl["output"]["fps"])
    name = Path(tl["source"]["path"]).stem[:8].upper() or "SOURCE"
    lines = [f"TITLE: {Path(tl['source']['path']).stem} (pve)", "FCM: NON-DROP FRAME", ""]
    for i, (c, o) in enumerate(zip(tl["clips"], clip_offsets(tl)), 1):
        d = c["src_out"] - c["src_in"]
        lines.append(f"{i:03d}  {name:<8} AA/V  C        {_tc(c['src_in'], fps)} {_tc(c['src_out'], fps)} {_tc(o, fps)} {_tc(o + d, fps)}")
        lines.append(f"* FROM CLIP NAME: {Path(tl['source']['path']).name}")
        if c.get("reason"):
            lines.append(f"* COMMENT: {c['reason']}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)
