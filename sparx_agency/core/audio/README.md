# Offline Hebrew speech → English text

## Live desktop window

From the repository root: **`.venv/bin/python -m scripts.hebrew_asr_ui --device cuda`**.
The window uses CUDA by default and opens idle. Click **Start listening** to load
the recognizer and capture the Linux default microphone (`arecord` from `alsa-utils`).
The input meter shows the audio level; the VAD indicator distinguishes speech
from quiet. The **Live draft** shows Hebrew (RTL), English (LTR), and two stage timings. Greedy
Whisper previews use the growing command roughly every half-second, not individual
streaming tokens. Drafts that the command/conversation fast path cannot yet match wait for the final
instead of running a neural model on every revision. A pause or **Stop** triggers a
full decode. Only finals enter the bilingual history, which survives Start/Stop until cleared.

No browser, server, audio recording file, API, or first-run download is involved.
For a new offline environment, provision the `hebrew-asr` and `hebrew-asr-ui` groups
from local wheels or a prebuilt environment. The command grammar has no dependencies.
The desktop toolkit is optional for the CLI. Use `--device cpu` if CUDA is unavailable
or busy (drafts may lag); GPU failures are not silently retried on CPU. To try it
without a microphone, pass `--wav commands.wav` and click **Start replay**.

## Final-only CLI

Run from the repository root with the `hebrew-asr` group installed; Qt is not needed.

- Microphone: `.venv/bin/python -m scripts.hebrew_asr` (Linux default ALSA input).
- Real-time replay: `.venv/bin/python -m scripts.hebrew_asr --wav commands.wav --device cpu`.

Both inputs stream mono 16 kHz signed PCM16 in 32 ms blocks. Silero detects
the end of a command. Whisper transcribes in Hebrew; only that text is translated.
Each JSON line contains `text` (unchanged Hebrew), `english`, `decode_ms` (ASR only),
`translation_ms` (text translation only), and `emitted_s` (capture start to bilingual
emission, including endpointing/queueing, excluding ASR model load). A miss retains
the Hebrew, emits `english: null` and `translation_error`, and does not stop capture.

For a one-shot consumer, add `--one-instruction --device cpu`. Stdout is **only
the first final English text**. Stderr prints `[HEBREW ASR]:` immediately after
decoding and `[ENGLISH TRANSLATION]:` after translation. Optional `--caption-file
PATH` writes both successful finals as UTF-8 JSON for a recording, not the audio.
Silence at EOF, an empty final or unavailable translation exits nonzero, not with
a fallback command. Mic and `--wav` use the same path. The
[Gazebo Hospital launcher](../../tasks/planning/sjtu_internvla_n1/README.md#hebrew-voice-hospital-workstation-smoke)
uses this mode in a short-lived process; only the task layer knows about ROS.

## Text API and model staging

- `sparx_agency.core.audio.translate_he_to_en(text: str) -> str` translates a complete
  command or conversational utterance. Blank input returns `""`; missing or unusable
  local resources raise `TranslationUnavailable`, not a partial phrasebook match.
- `sparx_agency.core.audio.translate_timed(text)` returns `english`, `translation_ms`
  (fractional milliseconds from a monotonic clock), and `error`. Both APIs work
  without importing ASR, ROS, or Qt.
- **Fast path:** whole-command verb/object/place grammar, including common inflections,
  Hebrew vowel marks, politeness, negation, and sequenced commands, plus common short
  questions, greetings, introductions and counting. It uses no weights,
  model server or VRAM. Prefer this on Xavier NX: no second decoder competes with Whisper.
  This is not a general Hebrew dictionary and does not try to repair misheard words.
- **ASR:** the existing complete cached snapshot of `ivrit-ai/whisper-large-v3-turbo-ct2`
  at revision `72ad623a37947395efcc3933132353790e5a12f5` is used directly. Alternatively,
  copy that snapshot from offline media and set `HEBREW_ASR_MODEL_DIR=/path/to/snapshot`.
  Include `model.bin`, `config.json`, `vocabulary.json`, `preprocessor_config.json`, and
  `tokenizer.json` (copy actual files, not dangling cache symlinks). A missing or incomplete
  snapshot fails locally even when `HF_HUB_OFFLINE` is unset. Silero uses its packaged VAD.
- **Free-form speech:** the UI, CLI and Python API automatically look in
  `${XDG_CACHE_HOME:-$HOME/.cache}/theagency/hebrew-mt/model`. Set `HEBREW_MT_MODEL_DIR`
  to override it with a different **local directory**. A bad override is reported, not
  ignored. Models load only on a final fast-path miss and are reused. The first
  `translation_ms` includes loading. No server, Docker, HTTP (even localhost), or
  Hugging Face model lookup is involved at runtime.
- The development machine has a **Qwen2.5-3B-Instruct** CTranslate2 INT8 bundle there,
  staged from its existing quantized weights. It runs in process on CPU with the same
  `ctranslate2` and `tokenizers` libraries used by ASR; it does not need SentencePiece.
  The bundle is about **2.89 GiB on disk** and not in Git. Review its included Qwen
  Research License before deploying. English generated by a small model can contain
  mistakes, especially names; the original Hebrew is always shown.
- On another host, copy the **whole** bundle to the same cache location (or override).
  For Qwen include `model.bin`, `config.json`, `vocabulary.json`, `tokenizer.json` and
  its license. For a smaller Xavier NX deployment, the existing **bilingual Marian**
  backend is also supported: copy the CT2 model, vocabularies, `source.spm` and
  `target.spm`, and provision SentencePiece from local wheels. Only one backend loads.

For example, **if** a complete `Helsinki-NLP/opus-mt-tc-big-he-en` Transformers snapshot
and the converter dependencies are already available on a staging machine, convert
from the local path (not a Hub ID), then copy the entire output directory to the device:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ct2-transformers-converter \
  --model /path/to/local/opus-mt-tc-big-he-en --output_dir /path/to/he-en-ct2-int8 \
  --quantization int8 --copy_files source.spm target.spm
export HEBREW_MT_MODEL_DIR=/path/to/he-en-ct2-int8
```

For a local, original **Qwen2.5-Instruct** Transformers snapshot instead, use the
same converter with `--copy_files tokenizer.json` instead of the two `.spm` files.
Use the tokenizer matching the weights. Keep the model's original license with it.
No MT weights are needed for supported fast-path utterances. Neither NLLB nor a
second Whisper pass runs in the background. The grammar is Python-only; the optional
native inference packages still need device-compatible builds on a Jetson.

## Validation

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q -s \
  tests/test_hebrew_translation.py tests/test_hebrew_asr.py tests/test_live_hebrew_asr.py
```

Unit tests cover commands, conversation, negation, missing models, and warm p50/p95
latency without requiring weights, a microphone, or a GPU. A staged default model
(or `HEBREW_MT_MODEL_DIR`) enables real out-of-vocabulary translation checks.
To run real Whisper CLI and offscreen desktop replays, set
`HEBREW_ASR_FIXTURE` to a directory with a `commands.wav` and `reference.json` list
of `{ "reference": "...", "english": "...", "start_s": 0.1, "end_s": 1.23 }`.
English is optional for existing ASR-only fixtures; when supplied it is checked
against the actual end-to-end output. Replays use CPU unless `HEBREW_ASR_DEVICE=cuda`;
the CUDA test also requires a draft **during speech**. Report text accuracy separately
from speech-to-English accuracy: a correct text translator cannot recover an ASR substitution.

**Conversational check (i9-14900HX CPU, 2026-12-10):** All four reported Hebrew
transcripts translate on the weight-free path. Across 11,200 warm fast-path calls,
p95 was 0.0055 ms. On a separate eight-sentence text probe the first Qwen translation
took 2.82 s including load; the remaining seven took 0.37–0.86 s each. This is not a
Jetson benchmark or a guarantee of general accuracy: the model mistranslated a weekday.
In a five-utterance synthetic audio replay (the four reports plus an unseen sentence),
all five finals emitted English; three matched the reference. Whisper misheard the
other two. The runtime network trace contained no IPv4 or IPv6 calls.

**Initial command-only baseline (before staging free-form MT; i9-14900HX CPU, 2026-12-10):**

| Check | Result |
| --- | --- |
| Reference command texts (including all three requested examples) | 18/18 exact English; 7,200 warm calls, p50 0.0036 ms, p95 0.0086 ms |
| Synthetic connected speech → Silero → cached Whisper → English | 2/3 exact in each of two Piper replays; Whisper misheard the sofa destination in both |
| Stress replay with separately synthesized phrase groups | 0/3 exact; ASR substitutions were reported as untranslated, not guessed |
| Nine audio finals across these trials | Median ASR 5,320 ms on CPU; median translation attempt 0.030 ms (includes misses) |

An OS network-syscall trace of the first real replay found no IPv4/IPv6 calls with
`HF_HUB_OFFLINE` unset. No Marian weights were staged; these are grammar results,
not estimates of general-purpose MT quality. The real CLI and offscreen desktop
regression replays also ran against the pre-existing command fixture.
