# -*- coding: utf-8 -*-
"""CI 上对隔离人声 stem 做 Whisper 转写，结果打到日志。
环境变量：AUDIO=wav 路径，LANG=zh/en（可空自动检测）。"""
import os
import soundfile as sf
from faster_whisper import WhisperModel

AUDIO = os.environ["AUDIO"]
LANG = os.environ.get("LANG") or None

audio, _sr = sf.read(AUDIO, dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)

model = WhisperModel("large-v3", device="cpu", compute_type="int8")
segments, info = model.transcribe(
    audio, language=LANG, vad_filter=False, beam_size=5, condition_on_previous_text=False
)
print(f"[debug] detected_language={info.language} prob={info.language_probability:.2f}")
n = 0
for seg in segments:
    n += 1
    print(f"[{seg.start:7.2f} -> {seg.end:7.2f}] {seg.text.strip()}")
print(f"[debug] segments={n}")
