# -*- coding: utf-8 -*-
"""在 GitHub CI（ubuntu-latest, 7GB RAM）上用 faster-whisper 转写翻唱音轨。
结果直接打印到 Actions 日志（artifact 存储配额受限，不上传产物）。"""
import av
import numpy as np
from faster_whisper import WhisperModel

AUDIO = "audio/p2_cover.mp3"

# 显式解码为 16k 单声道 numpy，避免 PyAV 解码 mp3 异常
def load_audio(path, sr=16000):
    container = av.open(path)
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    for frame in container.decode(audio=0):
        frame = resampler.resample(frame)[0]
        arr = frame.to_ndarray().astype(np.float32) / 32768.0
        chunks.append(arr.reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

audio = load_audio(AUDIO)
print(f"[debug] samples={len(audio)} duration={len(audio)/16000:.2f}s rms={np.sqrt((audio**2).mean()):.4f}")

model = WhisperModel("medium", device="cpu", compute_type="int8")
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
