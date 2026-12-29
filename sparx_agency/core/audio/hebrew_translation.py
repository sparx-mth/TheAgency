"""Offline Hebrew → English text translation. No capture, ROS, Qt, or model hub."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import Optional

from sparx_agency.core.audio._hebrew_commands import command_english

_LOAD_LOCK = Lock()
_END = "<|im_end|>"
_SYSTEM = ("<|im_start|>system\nYou translate spoken Hebrew into English subtitles. "
           "Return only the English translation of the entire input, not a reply. "
           "Keep the meaning, names and numbers. Write names in Latin letters. "
           "Never explain or answer a question.<|im_end|>\n"
           "<|im_start|>user\nמתי החנות נפתחת?<|im_end|>\n"
           "<|im_start|>assistant\nWhen does the store open?<|im_end|>\n"
           "<|im_start|>user\nבשבוע הבא נלך לבקר את סבתא.<|im_end|>\n"
           "<|im_start|>assistant\nNext week we will visit Grandma.<|im_end|>\n<|im_start|>user\n")


class TranslationUnavailable(RuntimeError):
    """The whole utterance could not be translated with the local resources."""


@dataclass(frozen=True)
class Translation:
    english: Optional[str]
    translation_ms: float
    error: Optional[str] = None
    model: Optional[str] = None


def _require(directory, *names):
    for name in names:
        if not (directory / name).is_file():
            raise TranslationUnavailable(f"Missing local translation file: {directory / name}")


def _load_marian(directory, config):
    _require(directory, "source.spm", "target.spm")
    ct2 = import_module("ctranslate2")
    spm = import_module("sentencepiece")
    src = spm.SentencePieceProcessor(model_file=str(directory / "source.spm"))
    tgt = spm.SentencePieceProcessor(model_file=str(directory / "target.spm"))
    model = ct2.Translator(str(directory), device="cpu", compute_type="int8",
                           inter_threads=1, intra_threads=2)
    # The HF Marian converter expects an explicit source EOS; some CT2 packages add it.
    eos = None if config.get("add_source_eos") else config.get("eos_token", "</s>")

    def translate(text):
        tokens = src.encode(text, out_type=str)
        if eos:
            tokens.append(eos)
        if len(tokens) > 512:  # Never silently truncate a qualifier or negation.
            raise TranslationUnavailable("Text exceeds the local MT model's input limit.")
        hypothesis = model.translate_batch([tokens], beam_size=1, max_input_length=512)[0].hypotheses[0]
        return tgt.decode(hypothesis)

    return translate


def _load_qwen(directory):
    _require(directory, "vocabulary.json", "tokenizer.json")
    ct2 = import_module("ctranslate2")
    tokenizer = import_module("tokenizers").Tokenizer.from_file(str(directory / "tokenizer.json"))
    if any(tokenizer.token_to_id(t) is None for t in ("<|im_start|>", _END, "<|endoftext|>")):
        raise TranslationUnavailable("Expected a Qwen2.5-Instruct tokenizer with ChatML tokens.")
    model = ct2.Generator(str(directory), device="cpu", compute_type="int8", inter_threads=1, intra_threads=5)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).tokens

    prefix, suffix = encode(_SYSTEM), encode("<|im_end|>\n<|im_start|>assistant\n")
    stops = [_END, "<|endoftext|>"]

    def translate(text):
        tokens = encode(text)
        if len(tokens) > 512 or any(token.startswith("<|") and token.endswith("|>") for token in tokens):
            raise TranslationUnavailable("Text exceeds the input limit or contains a reserved model token.")
        result = model.generate_batch([tokens + suffix], static_prompt=prefix, end_token=stops,
                                      return_end_token=True, include_prompt_in_result=False,
                                      beam_size=1, max_length=min(512, max(32, 2 * len(tokens) + 16)))[0]
        if not result.sequences[0] or result.sequences[0][-1] not in stops:
            raise TranslationUnavailable("Local MT did not finish the translation within its output limit.")
        return tokenizer.decode(result.sequences_ids[0][:-1])

    return translate


def _load_gemma(directory):
    model = import_module('llama_cpp').Llama(model_path=str(directory / 'model.gguf'),
                                            n_ctx=1024, n_threads=6, n_gpu_layers=0, verbose=False)
    if model.metadata.get('general.architecture') != 'gemma3' or model.metadata.get('gemma3.embedding_length') != '1152':
        raise TranslationUnavailable('Expected a Gemma 3 1B IT GGUF.')
    lock = Lock()

    def translate(text):
        prompt = ('Translate this Hebrew navigation command into English. Preserve all spatial directions. '
                  'Return only the English imperative sentence.\n' + text)
        with lock:
            if '<' in text or len(model.tokenize(prompt.encode('utf-8'))) > 512:
                raise TranslationUnavailable('Invalid or oversized Gemma input.')
            choice = model.create_chat_completion(messages=[dict(role='user', content=prompt)],
                                                  temperature=0, max_tokens=128)['choices'][0]
        if choice['finish_reason'] != 'stop':
            raise TranslationUnavailable('Gemma translation did not finish.')
        return choice['message']['content']

    return translate


def _model_directory():
    override = os.environ.get("HEBREW_MT_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    gemma = cache / 'theagency' / 'gemma'
    if (gemma / 'model.gguf').is_file():
        return gemma
    return cache / "theagency" / "hebrew-mt" / "model"


@lru_cache(maxsize=1)
def _load_model(directory: Path):
    if not directory.is_dir():
        raise TranslationUnavailable(f"There is no local MT model at {directory}. Set HEBREW_MT_MODEL_DIR "
                                     "to a staged model directory.")
    if (directory / 'model.gguf').is_file():
        return _load_gemma(directory)
    _require(directory, "model.bin", "config.json")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TranslationUnavailable("Invalid local MT config.json: expected a JSON object.")
    return _load_qwen(directory) if config.get("eos_token") == _END else _load_marian(directory, config)


def _translate(text: str, *, draft: bool) -> str:
    english = command_english(text)
    if english is not None:
        return english
    if draft:
        raise TranslationUnavailable("Waiting for the final transcript.")
    try:
        with _LOAD_LOCK:  # Two first-time callers must not load two multi-GB decoders.
            translate = _load_model(_model_directory())
        english = translate(text.strip()).strip()
    except TranslationUnavailable:
        raise
    except Exception as exc:  # Native tokenizers also raise plain Exception for corrupt local files.
        raise TranslationUnavailable(f"Local MT unavailable: {exc}") from exc
    if not english:
        raise TranslationUnavailable("Local MT returned no translation.")
    return english


def translate_he_to_en(text: str) -> str:
    """Translate a Hebrew utterance, or raise TranslationUnavailable if no local path succeeds."""
    return _translate(text, draft=False)


def translate_timed(text: str, *, draft: bool = False) -> Translation:
    """Time only text translation (including cold model load); drafts never load a model."""
    start = perf_counter_ns()
    try:
        english = _translate(text, draft=True) if draft else translate_he_to_en(text)
        error = None
    except TranslationUnavailable as exc:
        english, error = None, str(exc)
    elapsed = (perf_counter_ns() - start) / 1e6
    source = None
    if english and not draft:
        if command_english(text) is not None:
            source = 'Command rules'
        elif (_model_directory() / 'model.gguf').is_file():
            source = 'Gemma 3 1B IT'
    return Translation(english, elapsed, error, source)
