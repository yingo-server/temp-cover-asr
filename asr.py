# -*- coding: utf-8 -*-
"""在 GitHub CI（ubuntu-latest, 7GB RAM）上用 faster-whisper 转写翻唱音轨，
输出逐句时间轴 transcript.txt 与 transcript.srt，作为构建产物上传。
本地 3.9GB 内存跑 medium/large 会 OOM；CI 内存更充裕。"""
import os, sys
from faster_whisper import WhisperModel

AUDIO = "audio/p2_cover.mp3"
OUT_TXT = "transcript.txt"
OUT_SRT = "transcript.srt"

model = WhisperModel("medium", device="cpu", compute_type="int8")
segments, info = model.transcribe(AUDIO, language="zh", vad_filter=True, beam_size=5)

lines, srt = [], []
for i, seg in enumerate(segments, start=1):
    lines.append(f"[{seg.start:7.2f} -> {seg.end:7.2f}] {seg.text.strip()}")
    def ts(t):
        h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")
    srt.append(f"{i}\n{ts(seg.start)} --> {ts(seg.end)}\n{seg.text.strip()}\n")

open(OUT_TXT, "w", encoding="utf-8").write("\n".join(lines))
open(OUT_SRT, "w", encoding="utf-8").write("\n".join(srt))
print("\n".join(lines))
