# -*- coding: utf-8 -*-
"""在 GitHub CI（ubuntu-latest, 7GB RAM）上用 faster-whisper 转写翻唱音轨。
音频已由 ffmpeg 转为 16k 单声道 wav；结果直接打印到 Actions 日志。"""
import soundfile as sf
from faster_whisper import WhisperModel

AUDIO = "audio.wav"

audio, _sr = sf.read(AUDIO, dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)

model = WhisperModel("large-v3", device="cpu", compute_type="int8")
segments, info = model.transcribe(
    audio, language="zh", vad_filter=False, beam_size=5, condition_on_previous_text=False
)
print(f"[debug] detected_language={info.language} prob={info.language_probability:.2f}")

lines, n = [], 0
for seg in segments:
    n += 1
    lines.append(f"[{seg.start:7.2f} -> {seg.end:7.2f}] {seg.text.strip()}")
print(f"[debug] segments={n}")
print("\n".join(lines))
