"""Print one offline Hebrew / English command and its timings as JSON per line."""

import argparse
import json
import os
import re
import select
import subprocess
import sys
import time
import wave
from contextlib import closing
from pathlib import Path
from threading import Event

from sparx_agency.core.audio.hebrew_asr import FRAME, RATE, load_recognizer, transcribe, transcribe_command, utterances, wav_blocks
from sparx_agency.core.audio.hebrew_translation import translate_timed


def microphone_blocks(stop=None):
    """Stream ALSA PCM; poll for cancellation even when the device produces no samples."""
    stop = stop if stop is not None else Event()
    if stop.is_set():
        return
    cmd = ["arecord", "-q", "--fatal-errors", "-t", "raw", "-f", "S16_LE", "-r", str(RATE), "-c", "1"]
    pipe = {"pipesize": 131072} if sys.version_info >= (3, 10) else {}  # Python 3.8 uses the OS default.
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, **pipe) as recorder:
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
    parser.add_argument("--one-instruction", action="store_true",
                        help="print only the first final English instruction and exit; fail if unavailable")
    parser.add_argument("--caption-file", type=Path, help="write the two final texts as UTF-8 JSON (one-shot mode)")
    parser.add_argument("--command-audio", type=Path, help="save the accepted command as WAV with caption timings")
    args = parser.parse_args(argv)
    if args.command_audio and not args.caption_file:
        parser.error("--command-audio needs --caption-file")
    if args.caption_file and not args.one_instruction:
        parser.error("--caption-file needs --one-instruction")
    model, vad = load_recognizer(args.device)
    if args.one_instruction:
        print("[voice] Replaying one command." if args.wav else "[voice] Speak one Hebrew command now, then pause.",
              file=sys.stderr, flush=True)
    started = time.monotonic()  # Capture clock excludes model loading.
    with closing(wav_blocks(args.wav, started) if args.wav else microphone_blocks()) as source:
        for pcm in utterances(source, vad):
            if args.one_instruction:
                before = time.monotonic()
                hebrew = transcribe(model, pcm)
                decode_ms = (time.monotonic() - before) * 1000
                if not hebrew.strip():
                    parser.exit(1, "[voice] No instruction: empty final.\n")
                print(f"[HEBREW ASR]: {hebrew}", file=sys.stderr, flush=True)
                mt = translate_timed(hebrew)
                english = (mt.english or "").strip()
                if mt.error or not english:
                    parser.exit(1, f"[voice] No instruction: {mt.error or 'empty final'}.\n")
                if re.search(r"[\u0590-\u05ff]", english) or not re.search(r"[A-Za-z]", english):
                    parser.exit(1, "[voice] No instruction: translation contains Hebrew or no English words.\n")
                print(f"[ENGLISH TRANSLATION]: {english}", file=sys.stderr, flush=True)
                if args.caption_file:
                    captions = {"hebrew": hebrew, "english": english}
                    if args.command_audio:
                        with wave.open(str(args.command_audio), 'wb') as audio:
                            audio.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                            audio.writeframes(pcm)
                        captions.update(decode_ms=decode_ms, translation_ms=mt.translation_ms)
                        if getattr(mt, 'model', None):
                            captions['translation_model'] = mt.model
                    args.caption_file.write_text(json.dumps(captions, ensure_ascii=False), encoding="utf-8")
                print(english, flush=True)
                return
            transcript = transcribe_command(model, pcm)
            if transcript.text:
                mt = transcript.translation
                result = {"text": transcript.text, "english": mt.english,
                          "emitted_s": round(time.monotonic() - started, 3),
                          "decode_ms": round(transcript.decode_ms, 3), "translation_ms": mt.translation_ms}
                if mt.error:
                    result["translation_error"] = mt.error
                print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.one_instruction:
        parser.exit(1, "[voice] No speech in input; no instruction.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
