# Repository audit (security, licence, dependencies, Windows + RTX 4090)

Method: every repository was cloned **read-only, shallow** into an isolated scratch directory (nothing installed from it,
no script executed). I read manifests/licences, grepped the source for shell/network/pickle/exec/telemetry patterns,
and — for the pieces that were then adopted — ran them in separate virtualenvs and measured them (`BENCHMARKS.md`).
Git history was shallow, so *maintenance* below is "date of the newest commit seen" (all checked 2026-12-01), not a
contributor analysis. **Limits of this audit:** this cloud container has no GPU and no Windows; the RTX 4090 and
Windows-specific statements come from manifests/docs and from `pve doctor` logic (which probes NVENC with a real test
encode), not from running on your machine. No computer was attached to this session, so I could not inspect which tools
you already have installed locally; "existing tools" below are the ones visible in this session (your ffmpeg-skill
checkout and the connected Epidemic Sound / Higgsfield MCP servers).

## Verdicts

| # | Repository | Licence | Newest commit | Verdict | Used as |
|---|---|---|---|---|---|
| 1 | heygen-com/hyperframes | Apache-2.0 | 2026-12-01 | **Reference only** | ideas (frame-exact `measure cuts`, style sampling); not installed |
| 2 | kajisho5/ffmpeg-skill (your fork) | MIT | in your tree, v4.39.0 | **Kept, reused** | `check.py` / `look.py` called by the reviewer; tool contract untouched |
| 3 | rockwithsystems/AIvideokit | MIT | 2026-09-16 | **Ideas only** | retention-gap check, beat grid; RVM matte **rejected** (unpinned remote code) |
| 4 | OpenOrbitLabs/Vedit | MIT | 2026-11-13 | **Ideas only** | EDL-as-JSON, word-accurate cuts, brand kit; code not imported |
| 5 | MakeMyClip/editor | MIT | 2026-11-30 | **Ideas only** | retake removal, cut check, NLE export (we ship EDL; FCPXML is a follow-up) |
| 6 | m-bain/whisperX | BSD-2-Clause | 2026-11-21 | **Optional, not default** | forced alignment; see benchmark verdict |
| 7 | SYSTRAN/faster-whisper | MIT | 2026-11-12 | **Adopted** | ASR + word timestamps (CTranslate2, CUDA 12 / CPU int8) |
| 8 | Rikorose/DeepFilterNet | MIT **or** Apache-2.0 (code and weights) | 2026-11-06 | **Adopted, conditional** | denoise engine, chosen automatically only when the measured SNR is low |
| 9 | google-ai-edge/mediapipe | Apache-2.0 | 2026-12-01 | **Optional extra** | facial expression energy (FaceLandmarker blendshapes); *not* the face tracker |
| 10 | Breakthrough/PySceneDetect | BSD-3-Clause | 2026-11-29 | **Adopted** | shot boundaries (reference analysis, scene list) |
| 11 | remotion-dev/remotion | **Custom licence** (free ≤3 employees / non-profit; company licence otherwise) | 2026-12-01 | **Not integrated** | licence risk + redundant with ASS captions/ffmpeg compositing |
| 12 | WyattBlue/auto-editor | Unlicense (public domain) | 2026-11-30 | **Benchmark baseline only** | silence/motion baseline in `BENCHMARKS.md`; not needed at run time |

## Findings per repository

**1 hyperframes** – HTML→video with headless Chrome + FFmpeg, Bun workspace (`engines.bun = 1.4.4`, Node ≥ 22.19 for the CLI),
16 packages, large (≈416 MB checkout). Its `reverse-any-video` skill is a **paid "HyperFrames Pro" feature** and its skills
instruct the agent to send a *usage beacon* (`npx hyperframes events …`, "linked to your account if signed in"); that is
incompatible with a local-only, private pipeline, so nothing from it is executed. Useful idea kept: measure cuts at frame
precision (we use integer-frame `trim`).

**2 ffmpeg-skill** – 42-tool contract, `--json`, dry-run, verify, strict tests (it ships its own defect-ledger process).
It is your foundation, so I did **not** modify it; `pve` calls `check.py --platform … --json-brief` and
`look.py --safe …` as black boxes (`pve/adapters.py`). Verified: both ran on a real render (see `BENCHMARKS.md` §Evidence).

**3 AIvideokit** – readable Python scripts. **Security:** `02_matte_rvm.py:21` runs
`torch.hub.load("PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True)` — downloads and *executes* unpinned code
from a GitHub repository at run time. Rejected. It also requires a source checkout of hyperframes + Bun and optional
Gemini/ElevenLabs keys (paid). The retention rule ("no stretch longer than N s without a visual change") is a sound editorial
idea and is covered by the planner's zoom/punch budget and the reviewer.

**4 Vedit** – clean Python; pins `opencv-python<5` (conflicts with the OpenCV 5.1 we run: installing it would downgrade the
shared stack), uses `edge-tts` (Microsoft's online TTS: text leaves the machine) and optional OpenAI/ElevenLabs TTS
(`scripts/tts.py:134` urllib calls). Windows `.bat` installer runs `winget install` for Python/FFmpeg (reviewed: benign).
Ideas reused: edit list as plain JSON, word-accurate cuts, platform presets.

**5 MakeMyClip/editor** – TypeScript (Node ≥ 24, pnpm), local whisper.cpp, 1000+ tests, no telemetry strings found in `src/`.
Strongest *editorial* prior art in the list (retake removal, cut check, FCPXML/xmeml export). Not installed because it would
add a second Node toolchain and a second timeline model; its behaviours are re-implemented against our timeline and
validated on ground truth. FCPXML export is the one feature worth adding later (we export CMX3600 EDL).

**6 whisperX** – `torch ~= 2.8.0`, `torchvision ~= 0.23`, `pyannote-audio >= 4` (diarisation models are **gated on Hugging Face and
need a token**), `ctranslate2`, `triton`(Linux). Ships `whisperx/assets/pytorch_model.bin` (17 MB pickle-style checkpoint
loaded by `vads/pyannote.py:29`): fine from a pinned release, but a pickle is code. Heavy (this container spent >30 min and
>4 GB resolving it). Benchmarked against faster-whisper's own word timestamps (see `BENCHMARKS.md`).

**7 faster-whisper** – MIT, `ctranslate2>=4,<5`, `onnxruntime`, `av>=11`. CUDA path needs **cuBLAS + cuDNN 9 for CUDA 12**
(RTX 4090: `float16`; `int8_float16` for less VRAM). **Compatibility bug found by testing:** 1.2.1 fails to open files with
PyAV 19 (`open() got an unexpected keyword argument 'metadata_errors'`). `pve` bypasses PyAV completely by decoding with ffmpeg
and passing a float32 array, so it works with any `av` version.

**8 DeepFilterNet** – dual MIT/Apache, weights included. Python package pins `torch==2.1`, which collides with whisperX
(`~=2.8`) and with CPU-only setups; the **prebuilt Rust `deep-filter` binary has no Python dependency** and is what `pve`
uses (`PVE_DEEPFILTER` or PATH). The binary used here (`v0.5.6`, linux-musl) has SHA-256
`70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da`; on Windows download the matching `.exe` from the same
release page and verify it yourself (I could not test Windows). The latest *release* is old while the repo is at `0.5.7-pre`:
pin the release, not `main`.

**9 mediapipe** – Apache-2.0. Tasks API works (tested). On headless Linux `import mediapipe` needs `libEGL.so.1`
(missing here until `apt install libegl1`); the Python `FaceDetector.__del__` prints a harmless shutdown `TypeError`.
**Measured:** BlazeFace gave 70 % false detections on a face-less silhouette clip where YuNet gave 0 %, so it is *not* the
tracker. Its unique value is FaceLandmarker blendshapes (smile, brow raise, jaw open) → optional expression energy.
Windows Python wheels run on CPU (MediaPipe's GPU delegate is not exposed there), which is fine at 5 fps sampling.

**10 PySceneDetect** – BSD-3, `opencv-python`, `numpy`. The repo contains Windows installer binaries
(`packaging/windows/thirdparty.7z`, `VC_redist.x64.exe`) that belong to the packaging flow only: install from PyPI, not the repo.
Literature (CineTrans, arXiv 2508.11484) reports PySceneDetect behind TransNetV2 on gradual transitions (65.5 % vs 87 %);
for talking-head edits (hard cuts / jump cuts) it is sufficient; TransNetV2 (MIT port on PyPI) is the upgrade path.

**11 Remotion** – the licence is **not OSI-open**: free for individuals, ≤3-employee for-profits and non-profits, otherwise a paid
company licence. I cannot know your legal entity; to stay safe it is not a dependency. Everything we need (animated word
captions, lower-thirds) is rendered by libass/ffmpeg without a browser.

**12 auto-editor** – Unlicense, single Nim binary (`pip install auto-editor` ships it), exports `v1` JSON cut lists;
`--export` to Premiere/Resolve/FCP exists. Audio-loudness/motion based only — it has no notion of words or repeats (shown
with numbers in `BENCHMARKS.md`). Used only as an honest baseline.

## Other candidates researched (web, 2026-12)
* **OpenTimelineIO** (Academy Software Foundation; Apache-2.0 per third-party listings, adapters for EDL/FCPXML/AAF): the right
  interchange layer if you later want Resolve/Premiere round-trips; `timeline.json` was kept simple and one-way exportable
  (EDL today) to avoid a heavy dependency now. Adapter packaging is in flux, so check current docs before adopting.
* **TransNetV2** (MIT): better shot-boundary model than PySceneDetect for dissolves; GPU-friendly; adopt only when a project has
  gradual transitions.
* **stable-ts** (MIT): good for aligning *known* text; one study found whisperX more accurate on transcription-style alignment.
* Not adopted without testing: Silero VAD, Demucs/ClearerVoice, ctc-forced-aligner (MMS weights are non-commercial).

## Redundancy map (what was *not* installed, and why)
| Capability | Chosen | Dropped as redundant / risky |
|---|---|---|
| ASR + words | faster-whisper (already a dependency of Vedit/AIvideokit) | whisper.cpp (editor), whisperX (torch stack), auto-editor `whisper` |
| Cut engine | `pve.planner` | auto-editor, Vedit `autocut`, editor `timeline silence` |
| Captions | `pve.captions` (ASS) | hyperframes captions (Chrome), Remotion, Vedit `captions.py` |
| Face tracking | YuNet (inside OpenCV) | MediaPipe BlazeFace, Haar (removed from OpenCV 5) |
| Denoise | DeepFilterNet binary (adaptive) | Python `deepfilternet` package (torch 2.1 pin), RNNoise model needs a file |
| Platform check / look | **your** ffmpeg-skill | re-implementations |
| Music / SFX | **your** existing sound tools (Epidemic Sound / Higgsfield MCP etc.) | ElevenLabs/Gemini paths in AIvideokit |
