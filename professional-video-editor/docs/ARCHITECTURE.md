# Architecture

```
 source (read-only)
   │
   ├─ analyze.py   transcript (faster-whisper) · envelope · scenes (PySceneDetect) · faces (YuNet) · exposure
   │                  └─ cached as JSON/NPY under <project>/analysis/
   ▼
 planner.py        disfluencies → pause shaping → cut points in measured silence → zoom/SFX budget
   │                  (+ overrides.json from the agent's semantic pass)
   ▼
 timeline.json  ◄── single editable source of truth (schema pve.timeline/1, validated, EDL-exportable)
   │
   ├─ captions.py  words → cues → ASS/SRT (colour-only active word, safe-area margins)
   ├─ visual.py    face-follow window · eased zoom expressions · conservative colour · supersampled graph
   ├─ audio.py     denoise engine · voice chain · cross-faded concat · ducked music · SFX · loudness
   ▼
 render.py         one video filtergraph + one audio mix → mux; stems kept for QA
   ▼
 review.py         ~25 measured checks → issues with fixes → apply_fixes → re-render (≤ N attempts)
 reference.py      reference video → config fragment (learned profile)
```

Module contract: a module reads the timeline (and its own analysis files) and returns data; only `render` writes media,
only `cli` writes the project folder. Modules never import each other except downward (`planner → visual`, `render → all`).

## Why not "silence removal"
`planner.py` measures a voiced mask from the audio envelope and places every cut inside a quiet stretch inside the *gap*
between voiced runs; ASR timestamps are only used to know *which* material is removable. A cut that has no safe point is
left in place and logged (`kept_unsafe`). Pauses are shaped by type (sentence / clause / mid-phrase / dramatic / dead air).

## Frame accuracy
Clips are snapped to the output frame grid, video uses `trim=start_frame:end_frame` (integer frames), audio is cross-faded
with overlapped halves so total length is exact. Verified: video and audio durations are identical in the review.

## Zoom/reframe quality
Pan and zoom are ffmpeg expressions of time on a supersampled working frame (default 1.5×), so integer crop offsets move
by <1 output pixel (no `zoompan` shimmer). Reframe follows the face with a dead zone, speed cap and critically damped easing.
