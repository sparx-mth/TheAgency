"""Hebrew command recognition from a stream of 16 kHz, mono, signed PCM16 blocks."""

import time
import wave
from collections import deque

import numpy as np

MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
REVISION = "72ad623a37947395efcc3933132353790e5a12f5"
RATE, FRAME = 16_000, 512  # Silero consumes 32 ms of audio per decision.


def load_recognizer(device="auto"):
    """Load the pinned Whisper checkpoint and a fresh, stateful Silero detector."""
    from faster_whisper import WhisperModel
    from pysilero_vad import SileroVoiceActivityDetector

    return WhisperModel(MODEL, revision=REVISION, device=device), SileroVoiceActivityDetector()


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


def utterances(blocks, vad):
    """Yield complete commands on a pause, at the window limit, or at EOF."""
    lead = deque(maxlen=6)  # 192 ms of pre-roll preserves initial consonants.
    audio = bytearray()
    quiet = 0
    for block in blocks:
        speech = vad(block.ljust(2 * FRAME, b"\0")) >= (0.35 if audio else 0.5)
        if not audio:
            lead.append(block)
            if not speech:
                continue
            audio.extend(b"".join(lead))
            lead.clear()
        else:
            audio.extend(block)
        quiet = 0 if speech else quiet + 1
        if quiet >= 12 or len(audio) >= 28 * RATE * 2:  # 384 ms pause or Whisper window limit
            yield bytes(audio)
            audio.clear()
    if audio:
        yield bytes(audio)


def transcribe(model, pcm):
    """Decode one independent command, forcing Hebrew rather than autodetection."""
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    segments, _ = model.transcribe(
        audio, language="he", task="transcribe", beam_size=5,
        temperature=0.0, condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()
