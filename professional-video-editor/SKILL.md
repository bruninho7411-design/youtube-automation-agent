---
name: professional-video-editor
description: 'Turn raw talking-head or narrated footage into a professionally edited video: semantic cuts (fillers, repeats, retakes, shaped pauses), word-synced captions, face-follow reframing, subtle zooms, conservative colour, voice clean-up and mastering, ducked music and sparse SFX, then an objective post-render review with a bounded fix loop. Use for "edit this video like a human editor", shorts/reels/YouTube edits, learning an editing style from a reference video, or QA of a rendered edit. Orchestrates local tools only (FFmpeg, faster-whisper, PySceneDetect, OpenCV/YuNet, optional DeepFilterNet); never modifies the source file.'
---

# professional-video-editor

A central coordinator. **The timeline JSON is the source of truth**: every decision (cut, pause, zoom, caption
style, sound) lives in `<project>/timeline.json` with a reason and a confidence. Render, captions and review
only read it, so you can open it, change one number, and render again. Sources are read-only.

Run from this folder: `python -m pve <command>` (Windows: `py -m pve ...`). Module map: `docs/ARCHITECTURE.md`.
Why each external tool was chosen or rejected, with measurements: `docs/AUDIT.md`, `docs/BENCHMARKS.md`.

## Workflow (follow in order; do not skip the judgement steps)

1. **Environment, once per machine:** `python -m pve doctor`. It reports GPU/NVENC/CUDA facts. Never assume a GPU;
   transcription and encoding fall back to CPU and `libx264` by themselves.
2. **Analyse:** `python -m pve analyze --project P --profile shorts-vertical --language pt INPUT`
   (transcript with word times, voice envelope, scenes, face track, exposure; cached by source hash).
3. **Plan:** `python -m pve plan --project P` → `P/timeline.json` and `stats`.
4. **Editorial pass (YOU, not a script).** Open `timeline.json`: `editorial_brief` (sentences ranked by importance,
   hook candidate, emphasis words) and every `decisions[]` entry with `needs_review: true`. Read the *meaning*:
   * Is a removed repeat actually an intentional emphasis ("muito, muito bom")? Add its span to `keep_spans`.
   * Did the ASR turn a hesitation into a word ("hum" → "Bom,")? Add it to `remove_spans`.
   * Is the hook the best sentence? Is any pause dramatic and worth keeping? Is a zoom on the wrong word?
   * Fix names/jargon: put `{"heard": "Correct"}` in `timeline.captions.vocabulary`.
   Write overrides to `P/overrides.json` (`keep_spans`, `remove_spans`, `no_zoom`, `force_zoom`, `sfx`) and re-run `plan`.
   Never change a number you cannot justify from the transcript or the picture; say what you changed and why.
5. **Sound.** Bed music and effects come from the user's existing tools (their sound/SFX MCPs or local
   library). `timeline.audio.sfx[]` holds *requests* (category, query, time, reason): fetch files with those tools
   and pass them as `--music FILE` / `--sfx T=FILE`. Do not invent a second sound system; do not add effects that have
   no request. Defaults are deliberately sparse (≤3 SFX/min, music ≥14 dB under speech).
6. **Draft, then final:** `render --draft` (half size, fast) to check structure; `auto` or `render` for the final.
7. **Review + fix loop:** `python -m pve auto ... ` renders, reviews and repairs objective defects (max 3 attempts).
   Report `attempts.json` and what remains. **Look at frames yourself** (`ffmpeg -i out.mp4 -vf "select=..." tile`)
   before declaring success; the reviewer measures, it does not see taste.
8. **Hand-finish option:** `python -m pve edl --project P` writes a CMX3600 EDL for Premiere/Resolve.

## Client profiles (persistent preferences)

Client-specific rules live in `profiles/clients/<name>.json` and are loaded with `--profile clients/<name>`. They are read
*in addition to* `config/default.json` and never change other profiles. **Before editing for a known client, read the
profile's `rules` list aloud in your plan and follow it over any default in this file.**

* `clients/dra-vanessa-natural` — naturalidade acima de retenção; nenhum filtro/grading/suavização/zoom; HDR do iPhone
  convertido com branco de referência 203 nits (hable), uma única compressão com perda; falas completas; nas sequências de
  organização, colocações em TEMPO REAL com câmera fixa e corte só na espera (como no reel de referência da Duda), sem
  stop-motion e sem efeitos sonoros; título serifado creme-manteiga no estilo da referência. History: a first edit (52 s of a 5:22 take, mobius tone-map, colour balance, slow push) was rejected as
  "cortado demais" and "rosto com filtro"; measured skin texture was 0.6× of a faithful conversion. Re-read
  `docs/CLIENT_NOTES_dra-vanessa.md` before her next video.

## Reference style

`python -m pve reference REF.mp4 --name creator-x` measures cut rhythm, pauses, zoom activity, caption look,
loudness, bed music/SFX density, colour and writes `profiles/learned/creator-x.json`. Use it with
`--reference-profile`. It never copies footage; weak measurements are reported in `notes` and not applied.

## Rules that keep the edit human

* **Ask what the reference actually does before inventing a technique.** "Objects appearing in place" in a client's words meant
  real-time placements cut at the waits (the reference), not a stop-motion montage. Measure the reference (shots, median shot length,
  added SFX, title) with `reference` and the contact sheets before cutting.

* The basics first: clean cuts in silence, natural pauses kept (sentence ≈0.34-0.5 s), audible voice, readable captions.
* One idea per effect. Zoom only on emphasis (≤5-7/min, ≤1.12×, eased); SFX only where a request exists; no transition
  stacking. If a defect list is empty but the cut feels mechanical, loosen `pause.*_keep`, do not add effects.
* Cut points must sit in measured silence. If the planner reports `kept_unsafe`, leave the material or ask the user;
  never force a cut through a voiced run.
* Uncertain ≠ wrong: removals below 0.6 confidence are reported, not applied.
* Originals are never overwritten; `render` refuses `--output` equal to the source.
* B-roll: not generated here. When the brief shows a long static visual with an abstract claim, list a B-roll
  request in your summary and let the user's generation/stock tools supply it, then place it via a timeline edit.

## Config knobs (all in `config/default.json`, profiles in `profiles/`)

`planner.pause.*` (pause shaping), `planner.zoom.*`, `planner.sfx.*`, `captions.*` (size, safe area, accent colour),
`visual.supersample` (1.5 default; 1.0 is 2-3× faster), `audio.*` (denoise engine, chain, loudness),
`render.*` (encoder auto: NVENC when a test encode works), `review.*` (thresholds, attempts).
