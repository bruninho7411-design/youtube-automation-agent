# professional-video-editor (`pve`)

Local, auditable, editorial-quality video editing for talking-head / narrated footage. It is an *editor*, not a command
wrapper: it decides where to cut from the audio itself, reads the transcript for disfluencies and retakes, shapes pauses
by kind, follows the face, zooms only on emphasis, masters the voice, and then **reviews its own render with
measurements and repairs what is objectively wrong** (bounded attempts). The source file is never modified.

```
python -m pve doctor                                           # GPU / NVENC / CUDA / ffmpeg facts
python -m pve auto --project work/clip1 --profile shorts-vertical --language pt raw.mp4
python -m pve edl  --project work/clip1                        # CMX3600 EDL for Premiere / Resolve
python -m pve reference REF.mp4 --name creator-x               # learn a style, reuse with --reference-profile
```

Read `SKILL.md` (agent workflow), `docs/ARCHITECTURE.md`, `docs/AUDIT.md` (12 repositories audited) and
`docs/BENCHMARKS.md` (every adopt/reject decision with numbers).

## Install

Required: Python ≥ 3.10, FFmpeg ≥ 6 with libass (`ass`), `loudnorm`, `sidechaincompress`.
```
pip install numpy opencv-python-headless scenedetect faster-whisper
```
Optional, each independently useful (the tool detects what is present):

| Extra | Gives | Install |
|---|---|---|
| word alignment | caption timing error 304 ms → 42 ms | `pip install whisperx` (needs torch; one-time `nltk` punkt data) |
| DeepFilterNet | −30 dB residual noise on noisy audio | download the `deep-filter` binary of release 0.5.6 for your OS, put it on PATH or set `PVE_DEEPFILTER` |
| expression energy | smile/brow/jaw votes for emphasis | `pip install mediapipe` (Linux: `apt install libegl1`) |
| your ffmpeg-skill | platform compliance + contact sheet with safe zones | set `PVE_FFMPEG_SKILL=<path to ffmpeg-skill>` (sibling folder auto-detected) |

Models downloaded by `pve` (YuNet, FaceLandmarker) are pinned by SHA-256 (`pve/models.py`); a mismatch is refused.

### Windows + RTX 4090
* `py -m pve …`. All ffmpeg calls use argument arrays and filtergraph *script files*: no `cmd.exe` quoting problems, spaces and
  accents in paths are fine (unit-tested escaping of `C:\Users\Ana B\…`).
* GPU: install cuBLAS + cuDNN 9 for CUDA 12 so ctranslate2 sees the card (`pve doctor` prints `cuda_devices`); then
  transcription runs `float16` automatically; use `--model large-v3` (≈5 GB VRAM). NVENC (`hevc_nvenc`/`h264_nvenc`, `p7`, `-tune hq`,
  spatial/temporal AQ) is chosen only if a real 3-frame test encode succeeds, otherwise it falls back to `libx264 -crf 17`.
* **Not verified on your machine** (the build environment had no GPU, no Windows): NVENC settings, CUDA ASR speed and
  DirectWrite font lookup. Run `python -m pve doctor` first and `python -m unittest discover -s tests`.

## Layout
`pve/` modules · `config/default.json` + `profiles/*.json` · `tests/` (27 deterministic tests, no media/models needed) ·
`benchmarks/` (scripts that produced `docs/BENCHMARKS.md`) · `docs/`.


### Register as a skill
`python install_skill.py` (user) or `python install_skill.py --project` (this repo). On Windows run it with `py`.
