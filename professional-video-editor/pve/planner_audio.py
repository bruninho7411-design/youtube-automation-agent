"""Audio section of the plan (kept apart so ``planner`` stays about picture/cuts)."""
from __future__ import annotations


def plan_audio(tl: dict, cfg: dict) -> None:
    a = cfg["audio"]
    tl["audio"]["voice"] = {"denoise": a["denoise"], "highpass_hz": a["highpass_hz"], "presence_db": a["presence_db"],
                            "deess": a["deess"], "comp": a["comp"], "xfade_s": cfg["planner"]["cut"]["audio_xfade_s"]}
    tl["audio"]["target_lufs"] = a["target_lufs"]
    tl["audio"]["true_peak"] = a["true_peak_db"]
    tl["audio"]["music_cfg"] = a["music"]
    tl["audio"].setdefault("music", None)
