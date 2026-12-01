"""Configuration: default < profile < learned reference profile < user file < CLI."""
from __future__ import annotations

from pathlib import Path

from .util import PveError, deep_merge, read_json

ROOT = Path(__file__).resolve().parent.parent


def load(profile: str | Path = "shorts-vertical", extra: list[str | Path] | None = None) -> dict:
    cfg = read_json(ROOT / "config" / "default.json")
    p = Path(profile)
    if not p.suffix:
        p = ROOT / "profiles" / f"{profile}.json"
    if not p.exists():
        raise PveError(f"profile not found: {profile}")
    cfg = deep_merge(cfg, read_json(p))
    for e in extra or []:
        cfg = deep_merge(cfg, read_json(e))
    cfg.setdefault("name", p.stem)
    return cfg
