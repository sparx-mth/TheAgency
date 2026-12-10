# Hebrew command recognition

## Live desktop window

From the repository root, launch **`.venv/bin/python -m scripts.hebrew_asr_ui`**.
The window uses CUDA by default and opens idle. Click **Start listening** to load
the recognizer and capture the Linux default microphone (`arecord` from `alsa-utils`).
The input meter shows the audio level; the VAD indicator distinguishes speech
from quiet. The **Live draft** is right-to-left and revises as you speak: greedy
Whisper previews use the growing command roughly every half-second, not individual
streaming tokens. A pause or **Stop** triggers a full decode. Only finals enter
the transcript, which stays visible across Start/Stop until you clear it.

No browser, server, audio recording file or cloud transcription is involved.
For a new Poetry environment, install with `poetry install --with hebrew-asr,hebrew-asr-ui --no-root`.
The desktop toolkit is optional for the CLI. Use `--device cpu` if CUDA is unavailable
or busy (drafts may lag); GPU failures are not silently retried on CPU. To try it
without a microphone, pass `--wav commands.wav` and click **Start replay**.

## Final-only CLI

Run from the repository root with the optional `hebrew-asr` group installed
(`poetry install --with hebrew-asr --no-root` in a Poetry environment).

- Microphone: `python -m scripts.hebrew_asr` (Linux default ALSA input; requires `arecord`).
- Real-time replay: `python -m scripts.hebrew_asr --wav commands.wav --device cpu`.

Both inputs stream mono 16 kHz signed PCM16 in 32 ms blocks. Silero detects
the end of a command; the [Hebrew Whisper Turbo checkpoint](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2)
then returns final text, not partial words. Each JSON line contains `text`, wall-clock
`emitted_s` since capture started (excludes model load), and `decode_ms`.

The first run downloads pinned weights to the Hugging Face user cache **outside the checkout**.
For a repo-local cache, set `HF_HOME="$PWD/.cache/huggingface"` (already ignored).
After download, use `HF_HUB_OFFLINE=1` to replay without network access.

Run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_hebrew_asr.py tests/test_live_hebrew_asr.py`.
Unit tests need neither models nor a microphone. For the real-model smoke test,
also set `HEBREW_ASR_FIXTURE` to the external command-fixture directory containing
`commands.wav` and `reference.json` (a list of `{ "reference": "...", "start_s": 0.1, "end_s": 1.23 }`
entries measured from the start of the WAV). It checks endpoint count, transcription
against the references, and emission timing. This test defaults to CPU; override
`HEBREW_ASR_DEVICE` only when the chosen device is available. Setting it to `cuda`
with that fixture also runs the desktop replay test offscreen and checks that a
draft is on screen **during speech**, before the final command.
