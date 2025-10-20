import json
import requests
from pathlib import Path
from faster_whisper import WhisperModel

# === ① 音声 → テキスト変換 ===
AUDIO_FILE = "meeting.wav"  # 録音した会議音声
model = WhisperModel("base", device="cpu")  # CPUでも動作可（GPUがあれば"cuda"）

segments, info = model.transcribe(AUDIO_FILE, beam_size=5)
transcript = "\n".join([seg.text for seg in segments])
print("✅ 音声の文字起こしが完了しました")

# === ② テキスト → 議事録生成（LM Studio API） ===
url = "http://localhost:1234/v1/chat/completions"
headers = {"Content-Type": "application/json"}
payload = {
    "model": "gemma-3n-e4b",
    "messages": [
        {"role": "system", "content": "You are an assistant that writes professional meeting minutes."},
        {"role": "user", "content": f"次の会議内容を要点を整理して日本語の議事録にしてください:\n\n{transcript}"}
    ]
}

res = requests.post(url, headers=headers, data=json.dumps(payload))
minutes = res.json()["choices"][0]["message"]["content"]

# === ③ 出力を保存 ===
Path("meeting_minutes.txt").write_text(minutes, encoding="utf-8")
print("✅ 議事録を meeting_minutes.txt に出力しました！")
