"""Thin wrapper around faster-whisper (open-source Whisper, runs locally)."""
import os
import threading

import numpy as np

MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

# mode -> (forced language or None for auto-detect, prompt that biases the output style)
MODES = {
    # Whisper has no true code-switching mode. Forcing "hi" plus a romanised Hinglish
    # prompt makes it keep English words as English and write Hindi in Latin script.
    "hinglish": ("hi", "Haan, main office ja raha hoon, but meeting thodi late start hogi. Let's discuss the project kal."),
    "hinglish_devanagari": ("hi", "हाँ, मैं office जा रहा हूँ, but meeting थोड़ी late start होगी।"),
    "auto": (None, None),
    "en": ("en", None),
    "hi": ("hi", None),
}


class Transcriber:
    def __init__(self):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE)
        self._lock = threading.Lock()  # one inference at a time

    def transcribe(self, pcm16: bytes, mode: str = "hinglish") -> tuple[str, str | None]:
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size < 1600:  # < 0.1s
            return "", None
        language, prompt = MODES.get(mode, MODES["hinglish"])
        with self._lock:
            segments, info = self.model.transcribe(
                audio,
                language=language,
                task="transcribe",
                beam_size=1,
                vad_filter=True,
                initial_prompt=prompt,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        return text, (language or info.language)
