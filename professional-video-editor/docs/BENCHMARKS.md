# Benchmarks and evidence

Everything below was produced by scripts in `benchmarks/` and the raw JSON is in `docs/evidence/`. Environment: Linux
container, 4 CPU cores, **no GPU**, FFmpeg 6.1.1, Python 3.13, OpenCV 5.1, faster-whisper 1.2.1 (`small`, int8), whisperX 3.8.6,
DeepFilterNet 0.5.6 binary, PySceneDetect 0.7.3, MediaPipe 0.10.x. Nothing here measures the RTX 4090 or Windows.

**Test material.** (a) *Synthetic ground truth*: 30 s of Brazilian-Portuguese TTS (Piper) with planted flaws — a filler ("hum"), a
stumbled take followed by the clean take, a repeated phrase, 3 s of dead air — over low room noise + 50 Hz hum
(`make_fixtures.py`, truth in `raw_pt.truth.json`); the picture is a real webcam clip with a face. (b) *Real speech and faces*:
the four 1080p webcam clips shipped in Remotion's `template-recorder` (used locally only, not redistributed). TTS is not
natural speech: treat ASR numbers on it as upper bounds for ease, not as field accuracy.

## 1. Editorial cuts vs. silence cutters (ground truth, `bench_cuts.py`)

| Engine | Output s | Wanted speech kept | Filler removed | Retake removed | Repeat removed | Cut edges inside speech | Dead air left | Natural pause kept (median) |
|---|---|---|---|---|---|---|---|---|
| **pve (semantic)** | 22.1 | 100 % | 91 % | 100 % | 100 % | 1 of 12 (a −50 dB decay tail, 5 dB over the noise floor) | 0.44 s | 0.32 s |
| auto-editor, threshold 4 %, margin 0.2 s | 25.4 | 100 % | 0 % | 0 % | 0 % | 0 of 10 | 0.30 s | 0.30 s |
| auto-editor, threshold 1 % | 26.2 | 100 % | 0 % | 0 % | 0 % | 0 of 4 | 0.40 s | 0.50 s |
| ffmpeg `silencedetect` −35 dB / 0.3 s | 22.5 | 98.9 % | 1 % | 3 % | 0 % | **4 of 14** | 0.00 s | **0.00 s** |
| ffmpeg `silencedetect` −40 dB / 0.5 s | 22.6 | 99.2 % | 1 % | 2 % | 0 % | **2 of 14** | 0.00 s | **0.00 s** |

Reading: silence-only cutters either leave every disfluency in (auto-editor — it is safe but not editorial) or clip words and
delete every pause (raw `silencedetect` — the "mechanical" edit). The semantic planner removes the disfluencies and still keeps
a breath at each sentence boundary. **Honest caveats:** the first fixture (v1) transcribed "hum" as "Bom," and the planner
refused to delete a real word (0 % filler removal there; reported as `kept_flagged` for the agent's semantic pass); with v2 the
ASR wrote "Hum…" and it was removed. The planner does not hallucinate removals of words that exist in the transcript.

## 2. Word timing: faster-whisper native vs whisperX forced alignment (`bench_align_*`)
51 words synthesised one by one (exact start/end), `small` model, CPU:

| Engine | matched words | start error median / p90 | end error median / p90 | start within 100 ms | time |
|---|---|---|---|---|---|
| faster-whisper word timestamps | 46 | 304 / 398 ms | 138 / 223 ms | 2 % | 12 s |
| **whisperX (wav2vec2 pt alignment)** | 47 | **42 / 116 ms** | **53 / 88 ms** | **87 %** | 41 s |

Decision: whisperX is used **only for its alignment stage** (optional, auto-detected), because word-by-word captions are only as
good as the word clock. Isolated-word audio is a hard case for attention-based timestamps, so the absolute 304 ms is pessimistic;
the 7× relative gap is the point. Reviewer sync check also uses the aligned clock (otherwise it would only measure the ASR's own bias).
On the real English clip the caption-vs-ASR offset on the render was +6 ms median / 21 ms p90.

## 3. Denoising (`bench_denoise*.py`; SI-SDR vs the clean reference, residual noise in pauses)

| Scenario | none | afftdn (FFmpeg) | anlmdn (FFmpeg) | DeepFilterNet3 |
|---|---|---|---|---|
| synthetic noise, input SI-SDR 32.5 dB (SNR≈38) | 32.5 dB / −54 dBFS | 33.0 / −58 | 33.2 / −57 | 19.5 / **−78** |
| synthetic noise, input SI-SDR 12 dB | 12.0 / −34 | 12.4 / −34 | 12.0 / −34 | **16.8 / −65** |
| real studio webcam audio (SNR 46 dB) | floor −65 dB | −66 | −72 | −75 (more speech-band change) |

Reading: at low SNR DeepFilterNet is the only engine that really helps (+4.8 dB SI-SDR, −31 dB residual noise; FFT/NLM filters do ≈0).
On already clean audio every engine changes little and DeepFilterNet changes the speech most, so **`auto` skips denoising when the
measured SNR ≥ 38 dB** and uses DeepFilterNet (if present) below that. SI-SDR is a poor judge of high-pass filtering (a 80 Hz HPF
scored 3 dB because it removes reference content), so filters are judged by residual noise, and *listening is still required*.

## 4. Face tracking (`bench_faces_*`): YuNet (OpenCV) vs MediaPipe BlazeFace
| Clip | YuNet | BlazeFace |
|---|---|---|
| webcam A, real face | 100 %, 1.7 s | 100 %, 1.2 s (mean IoU between the two 0.60) |
| webcam B, real face | 100 %, 1.7 s | 100 %, 1.5 s |
| green-screen **silhouette, no face** (negative control) | **0 %** | **70 % false detections** |

Decision: YuNet is the tracker (230 KB ONNX, no extra dependency, 0 false positives). MediaPipe stays optional for FaceLandmarker
blendshapes (smile 0 → 0.81, brow, jaw varied over one 8 s clip) used as an extra emphasis vote. Haar cascades no longer exist in OpenCV 5.1
(`CascadeClassifier` missing), which broke the common tutorial approach — found by running it.

## 5. Shot detection (`bench_scenes.py`): 2 jump cuts (1.07× punch-in) + 2 hard cuts
PySceneDetect ContentDetector 27 and 15: **4/4, 0 false**. 10: 4/4 but 2 false (speech motion). ffmpeg `select='gt(scene,0.3)'`: **1/4**; 0.1 and 0.05: 4/4.
PySceneDetect works out of the box; the usual FFmpeg default misses three of four edits. Reference analysis uses 15 for cuts incl. jump cuts.

## 6. Reviewer: injected defects, bounded fix loop (`defect_injection.py`, max 3 attempts, draft renders)
| Injected into a good timeline | Detected as | Fix applied | Final |
|---|---|---|---|
| clip in-point moved into the word "segunda" | `cut_in_speech`, `cut_inside_word` | moved to nearest silence (8.90 / 11.34 s) | warn (low items only), 1 repair |
| captions delayed 350 ms | `caption_desync` (ASR-measured) | shifted −323 ms (27 ms residual) | warn, 1 repair |
| music 3 LU under voice, ducking off | `music_masks_voice` | music −11.5 dB | warn, 1 repair |
| master +5 dB over target | `loudness_off` | trims −2.61 dB, −1.62 dB | warn, 2 repairs |
| captions 9.5 % of height | `caption_outside_safe_area` (libass geometry) | font ×0.75, ×0.78 | warn, 2 repairs |
| 7 SFX in 22 s | `sfx_excess` | dropped 6 | warn, 1 repair |

The first run of this test found three defects **in my own reviewer**, all fixed before the numbers above: the caption-sync fix had the wrong
sign (it doubled the error: +323, +646, +1292 ms), the safe-area fix did not converge (fixed percentage replaced by a computed one), and
"music too loud" never triggered because the ducker already put music 15 dB under the voice (the test now disables ducking). Evidence of the
earlier failures is kept in `docs/evidence/defect_injection_run1.json`.

## 7. End to end on real footage
| Run | Source → output | Removed | Review |
|---|---|---|---|
| PT vertical 1080×1920 (TTS + real face, music bed, whisperX alignment) | 30.2 → 21.7 s | retake 1.1 s, repeat 0.6, filler 0.5, pauses 2.8 (the "join" total in the timeline, 4.4 s, includes that removed material plus the silence around it) | 1 render, no repair needed; −14.49 LUFS, TP −5.3 dBTP, caption sync −44 ms median, voice 23 dB over music, A/V durations identical, ffmpeg-skill `check.py --platform shorts` run on it |
| EN landscape 1920×1080 (real speech) | 33.6 → 30.5 s | 3.1 s of pauses, one cut refused as unsafe | −14.52 LUFS, caption offset +6 ms median / 21 ms p90, 99.4 % ASR/caption match, face in frame 100 % |

Contact sheets with the ffmpeg-skill safe-zone overlay: `docs/evidence/final_pt_vertical_contact_sheet.jpg`,
`final_en_landscape_contact_sheet.jpg`; timelines: `final_*_timeline.json` (open one, change a number, `render` again).
Render cost on this CPU: ≈ 97 s for 21.7 s of 1080×1920 (supersample 1.5, libx264 crf 17, slow). Expect NVENC + a modern CPU to be
several times faster; not measured here.

## 8. Defects found in third-party stacks by running them
faster-whisper 1.2.1 + PyAV 19 cannot open files (worked around by decoding with FFmpeg); OpenCV 5 removed Haar cascades; MediaPipe needs `libEGL`
on headless Linux and prints a `__del__` TypeError at shutdown; nltk refuses proxied downloads of its tokenizer data (whisperX needs `punkt_tab`; I set
`NLTK_ALLOW_PROXIED_URLOPEN=1` **only** in the throw-away benchmark venv); whisperX `pip` resolution backtracked for >30 min when a newer torch
was already present (installing `--no-deps` then its dependencies worked, with torch 2.15 rather than its `~=2.8` pin: it ran, but is outside upstream's tested range).

## 9. Not verified (be skeptical here)
RTX 4090 speed, NVENC output quality, CUDA/cuDNN setup, Windows font rendering and paths in real use, DeepFilterNet's Windows binary, subjective audio quality
(no listening possible), caption *wording* quality beyond ASR confidence, B-roll (not implemented: only reported as a request), FCPXML export (EDL only),
long videos (> 5 min) and multi-speaker content (the planner assumes one main speaker; diarisation is not wired in).
