"""Hebrew command recognition from a stream of 16 kHz, mono, signed PCM16 blocks."""

import os
import time
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sparx_agency.core.audio.hebrew_translation import Translation, translate_timed

MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
REVISION = "72ad623a37947395efcc3933132353790e5a12f5"
RATE, FRAME = 16_000, 512  # Silero consumes 32 ms of audio per decision.


def load_recognizer(device="auto"):
    """Open a local Whisper snapshot and bundled Silero VAD; never resolve a remote ID."""
    from faster_whisper import WhisperModel
    from huggingface_hub import try_to_load_from_cache
    from pysilero_vad import SileroVoiceActivityDetector

    override = os.environ.get("HEBREW_ASR_MODEL_DIR")
    if override:
        directory = Path(override).expanduser().resolve()
    else:
        cached = try_to_load_from_cache(MODEL, "model.bin", revision=REVISION)
        if not isinstance(cached, str):
            raise FileNotFoundError(f"Whisper is offline. Copy {MODEL}@{REVISION} locally and set HEBREW_ASR_MODEL_DIR.")
        directory = Path(cached).parent
    # faster-whisper can fetch a tokenizer even in local_files_only mode if this file is absent.
    for name in ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Incomplete offline Whisper snapshot: missing {directory / name}")
    return WhisperModel(str(directory), device=device, local_files_only=True), SileroVoiceActivityDetector()


def wav_blocks(path, started):
    """Replay PCM on the capture clock without reading the whole file into memory."""
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("expected a mono 16 kHz, 16-bit PCM WAV")
        deadline = started
        while block := wav.readframes(FRAME):
            deadline += len(block) / (2 * RATE)
            time.sleep(max(0, deadline - time.monotonic()))
            yield block


class CommandSegmenter:
    """One stream's Silero state, current PCM, and pause/window endpoints."""

    def __init__(self, vad):
        self.vad = vad
        self.pcm = bytearray()
        self.speaking = False
        self._lead = deque(maxlen=6)  # 192 ms of pre-roll preserves initial consonants.
        self._quiet = 0

    def feed(self, block):
        """Consume one PCM16 block and return a final command only at an endpoint."""
        self.speaking = self.vad(block.ljust(2 * FRAME, b"\0")) >= (0.35 if self.pcm else 0.5)
        if not self.pcm:
            self._lead.append(block)
            if not self.speaking:
                return None
            self.pcm.extend(b"".join(self._lead))
            self._lead.clear()
        else:
            self.pcm.extend(block)
        self._quiet = 0 if self.speaking else self._quiet + 1
        if self._quiet >= 12 or len(self.pcm) >= 28 * RATE * 2:
            return self.finish()
        return None

    def finish(self):
        """Flush remaining speech once, including on an explicit stop."""
        result = bytes(self.pcm) if self.pcm else None
        self.pcm.clear()
        self._quiet = 0
        return result


def utterances(blocks, vad):
    """Yield complete commands on a pause, at the window limit, or at EOF."""
    segment = CommandSegmenter(vad)
    for block in blocks:
        if pcm := segment.feed(block):
            yield pcm
    if pcm := segment.finish():
        yield pcm


def transcribe(model, pcm, *, beam_size=5):
    """Decode one independent command, forcing Hebrew rather than autodetection."""
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    segments, _ = model.transcribe(
        audio, language="he", task="transcribe", beam_size=beam_size,
        temperature=0.0, condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()


@dataclass(frozen=True)
class Transcript:
    text: str
    decode_ms: float
    translation: Translation


def transcribe_command(model, pcm, *, draft=False) -> Transcript:
    """Finish Hebrew decoding before timing translation of that exact text."""
    start = time.perf_counter_ns()
    text = transcribe(model, pcm, beam_size=1 if draft else 5)
    decode_ms = (time.perf_counter_ns() - start) / 1e6
    return Transcript(text, decode_ms, translate_timed(text, draft=draft))
