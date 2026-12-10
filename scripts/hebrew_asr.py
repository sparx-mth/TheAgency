"""Print one final Hebrew command and its timing as JSON per line."""

import argparse
import json
import os
import select
import subprocess
import time
from contextlib import closing
from threading import Event

from sparx_agency.core.audio.hebrew_asr import FRAME, RATE, load_recognizer, transcribe, utterances, wav_blocks


def microphone_blocks(stop=None):
    """Stream ALSA PCM; poll for cancellation even when the device produces no samples."""
    stop = stop if stop is not None else Event()
    if stop.is_set():
        return
    cmd = ["arecord", "-q", "--fatal-errors", "-t", "raw", "-f", "S16_LE", "-r", str(RATE), "-c", "1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, pipesize=131072) as recorder:  # ~4 s backlog
        try:
            fd = recorder.stdout.fileno()
            buffer = bytearray()
            while not stop.is_set():
                if not select.select([fd], [], [], 0.05)[0]:
                    continue
                data = os.read(fd, 2 * FRAME - len(buffer))
                if not data:
                    if recorder.wait():
                        raise RuntimeError("arecord failed; check the default ALSA input")
                    break
                buffer.extend(data)
                if len(buffer) == 2 * FRAME:
                    yield bytes(buffer)
                    buffer.clear()
            if len(buffer) >= 2:
                yield bytes(buffer[:len(buffer) // 2 * 2])
        finally:
            recorder.terminate()
            try:
                recorder.wait(timeout=1)
            except subprocess.TimeoutExpired:
                recorder.kill()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", metavar="PATH", help="replay a mono 16 kHz PCM16 WAV at 1x instead of the mic")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args(argv)
    model, vad = load_recognizer(args.device)
    started = time.monotonic()  # Capture clock excludes model loading.
    with closing(wav_blocks(args.wav, started) if args.wav else microphone_blocks()) as source:
        for pcm in utterances(source, vad):
            tic = time.monotonic()
            text = transcribe(model, pcm)
            now = time.monotonic()
            if text:
                result = {"text": text, "emitted_s": round(now - started, 3), "decode_ms": round(1000 * (now - tic))}
                print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
