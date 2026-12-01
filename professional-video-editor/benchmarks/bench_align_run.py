"""Run one ASR engine on align.wav and dump word timings. usage: bench_align_run.py ENGINE WAV OUT.json [model]
ENGINE: fw (faster-whisper word timestamps) | wx (whisperX forced alignment)"""
import json, sys, time
eng, wav, outp = sys.argv[1:4]
model = sys.argv[4] if len(sys.argv) > 4 else "small"
t0 = time.time()
words = []
if eng == "fw":
    from faster_whisper import WhisperModel
    import numpy as np, wave
    with wave.open(wav, "rb") as f:
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = m.transcribe(x, language="pt", word_timestamps=True, condition_on_previous_text=False, vad_filter=False)
    for s in segs:
        for w in s.words:
            words.append({"w": w.word.strip(), "start": w.start, "end": w.end})
elif eng == "wx":
    import whisperx
    m = whisperx.load_model(model, "cpu", compute_type="int8", language="pt")
    audio = whisperx.load_audio(wav)
    r = m.transcribe(audio, batch_size=4, language="pt")
    am, meta = whisperx.load_align_model(language_code="pt", device="cpu")
    r = whisperx.align(r["segments"], am, meta, audio, "cpu", return_char_alignments=False)
    for s in r["segments"]:
        for w in s["words"]:
            if "start" in w:
                words.append({"w": w["word"], "start": w["start"], "end": w["end"]})
json.dump({"engine": eng, "model": model, "seconds": round(time.time() - t0, 1), "words": words}, open(outp, "w"), ensure_ascii=False)
print(eng, len(words), "words", round(time.time() - t0, 1), "s")
