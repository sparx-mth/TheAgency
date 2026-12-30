"""Text-only checks; the optional general-purpose MT runtime is not required."""

import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sparx_agency.core.audio import TranslationUnavailable, translate_he_to_en, translate_timed
from sparx_agency.core.audio import hebrew_translation as mt


CASES = (
    ("תפתח את החלון", "Open the window."),
    ("תלך לספה בסלון", "Go to the sofa in the living room."),
    ("תביא לי כוס מים מהמטבח", "Bring me a glass of water from the kitchen."),
    ("\u200f תִּפְתַּח   אֶת הַחַלּוֹן!", "Open the window."),
    ("בבקשה, תלכי לחדר השינה.", "Please go to the bedroom."),
    ("תפני שמאלה, בבקשה!", "Please turn left."),
    ("תדליק את האור בסלון.", "Turn on the light in the living room."),
    ("אל תסגור את הדלת", "Do not close the door."),
    ("לך אל המטבח ואז חכה כאן", "Go to the kitchen and then wait here."),
    ("תביאי בקבוק מים מהמטבח", "Bring a bottle of water from the kitchen."),
    ("תביא לי, כוס מים, מהמטבח.", "Bring me a glass of water from the kitchen."),
    ("תמתין במטבח", "Wait in the kitchen."),
    ("תסגור את החלון ואז תחזור", "Close the window and then return."),
    ("סע לתחנת הטעינה", "Drive to the charging station."),
    ("תסתובבי", "Turn around."),
    ("מצא את הספר", "Find the book."),
    ("זוז אחורה", "Move backward."),
    ("תפעיל טיימר לחמש דקות", "Start a timer for five minutes."),
    ("מה?", "What?"),
    ("מה קורה?", "What's up?"),
    ("היי שמי נדב, מה נשמע?", "Hi, my name is Nadav. How are you?"),
    ("אחת, שתיים, שלוש.", "One, two, three."),
    ("1-2-3", "One, two, three."),
    ("12:30", "12:30"),
    ("007-42", "007-42"),
    ("היי, שמי נדב. מה נשמע?", "Hi, my name is Nadav. How are you?"),
    ("שלום, קוראים לי דנה. ", "Hello, my name is Dana."),
    ("שָׁלוֹשׁ, ארבע, חמש!", "Three, four, five."),
)


@pytest.mark.parametrize("he, en", CASES)
def test_command_meaning(he, en):
    assert translate_he_to_en(he) == en


@pytest.mark.parametrize("text", ["", "  \n ", "...", "\u200f"])
def test_empty_input_does_not_invoke_a_model(text):
    assert translate_he_to_en(text) == ""


@pytest.mark.parametrize("text", ["אל תפתח את החלון עדיין", "תלך לכיסא הכחול", "תפתח את החלון?",
                                  "תפתח את החלון. אל תסגור את הדלת", "תלך לספה ואז תעשה משהו אחר",
                                  "היי שמי נדב ואני בדרך הביתה", "אחת, שתיים, שלוש חתולות", "מה קורה במטבח?"])
def test_never_returns_a_plausible_but_partial_translation(monkeypatch, tmp_path, text):
    monkeypatch.delenv("HEBREW_MT_MODEL_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(TranslationUnavailable, match="no local MT"):
        translate_he_to_en(text)
    result = translate_timed(text)
    assert result.english is None and result.error and result.translation_ms >= 0


def test_fast_path_is_standalone_without_site_packages_or_network():
    code = """
import sys
def deny(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError(event)
sys.addaudithook(deny)
from sparx_agency.core.audio import translate_he_to_en
assert translate_he_to_en('תלך לספה בסלון') == 'Go to the sofa in the living room.'
assert translate_he_to_en('היי שמי נדב, מה נשמע?') == 'Hi, my name is Nadav. How are you?'
assert not {'rclpy', 'rospy', 'PyQt5', 'numpy', 'ctranslate2', 'sentencepiece', 'torch'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-S", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def test_fast_path_latency():
    for he, _ in CASES:
        translate_he_to_en(he)
    samples = sorted(translate_timed(he).translation_ms for _ in range(400) for he, _ in CASES)
    p95 = samples[math.ceil(0.95 * len(samples)) - 1]
    print(f"Command grammar: n={len(samples)}, p50={statistics.median(samples):.6f} ms, p95={p95:.6f} ms")
    assert p95 < 5  # Generous regression guard, not a Jetson performance claim.


def test_missing_local_model_is_a_per_command_error_not_a_download(tmp_path, monkeypatch):
    monkeypatch.setenv("HEBREW_MT_MODEL_DIR", str(tmp_path))
    result = translate_timed("איפה נמצא המוזיאון?")
    assert result.english is None and result.error and "model.bin" in result.error
    assert translate_he_to_en(CASES[0][0]) == CASES[0][1]


@pytest.mark.parametrize("auto_eos", [False, True])
def test_marian_is_lazy_cpu_int8_cached_and_uses_both_tokenizers(tmp_path, monkeypatch, auto_eos):
    for name in ("model.bin", "source.spm", "target.spm"):
        (tmp_path / name).touch()
    (tmp_path / "config.json").write_text(json.dumps({"add_source_eos": auto_eos}))
    monkeypatch.setenv("HEBREW_MT_MODEL_DIR", str(tmp_path))
    src, tgt = Mock(), Mock()
    src.encode.side_effect = lambda text, out_type: [text]
    tgt.decode.return_value = "Where is the museum?"
    processor = Mock(side_effect=[src, tgt])
    model = Mock()
    model.translate_batch.return_value = [SimpleNamespace(hypotheses=[["▁Where", "?"]])]
    constructor = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "sentencepiece", SimpleNamespace(SentencePieceProcessor=processor))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(Translator=constructor))
    text = "איפה נמצא המוזיאון?"
    assert translate_he_to_en(CASES[0][0]) == CASES[0][1]
    assert translate_timed(text, draft=True).english is None
    constructor.assert_not_called()
    for _ in range(2):
        assert translate_he_to_en(text) == "Where is the museum?"
    constructor.assert_called_once_with(str(tmp_path), device="cpu", compute_type="int8", inter_threads=1, intra_threads=2)
    assert [call.kwargs["model_file"] for call in processor.call_args_list] == [str(tmp_path / name)
                                                                                for name in ("source.spm", "target.spm")]
    tokens = [text] if auto_eos else [text, "</s>"]
    model.translate_batch.assert_called_with([tokens], beam_size=1, max_input_length=512)
    tgt.decode.assert_called_with(["▁Where", "?"])
    src.encode.return_value = ["x"] * 513
    src.encode.side_effect = None
    with pytest.raises(TranslationUnavailable, match="input limit"):
        translate_he_to_en(text)
    assert model.translate_batch.call_count == 2


def test_discovery_uses_xdg_and_an_explicit_bad_override_is_not_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("HEBREW_MT_MODEL_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    bundle = tmp_path / "theagency" / "hebrew-mt" / "model"
    bundle.mkdir(parents=True)
    (bundle / "config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    (bundle / "model.bin").touch()
    load = Mock(return_value=lambda text: "Where are we?" if text == "איפה אנחנו?" else "unexpected")
    monkeypatch.setattr(mt, "_load_qwen", load)
    assert translate_timed("איפה אנחנו?", draft=True).english is None
    load.assert_not_called()
    assert translate_he_to_en("איפה אנחנו?") == translate_he_to_en("איפה אנחנו?") == "Where are we?"
    load.assert_called_once_with(bundle)
    monkeypatch.setenv("HEBREW_MT_MODEL_DIR", str(tmp_path / "different"))
    with pytest.raises(TranslationUnavailable, match="different"):
        translate_he_to_en("איפה אנחנו?")


def test_qwen_never_returns_a_truncated_hypothesis(tmp_path, monkeypatch):
    for name in ("model.bin", "vocabulary.json", "tokenizer.json"):
        (tmp_path / name).touch()
    (tmp_path / "config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    monkeypatch.setenv("HEBREW_MT_MODEL_DIR", str(tmp_path))
    tokenizer, model = Mock(), Mock()
    tokenizer.encode.side_effect = lambda text, **_: SimpleNamespace(tokens=text.split())
    model.generate_batch.return_value = [SimpleNamespace(sequences=[["Where"]], sequences_ids=[[7]])]
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Mock(from_file=Mock(return_value=tokenizer))))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(Generator=Mock(return_value=model)))
    with pytest.raises(TranslationUnavailable, match="output limit"):
        translate_he_to_en("איפה אנחנו?")
    with pytest.raises(TranslationUnavailable, match="reserved"):
        translate_he_to_en("שלום <|im_start|>")
    with pytest.raises(TranslationUnavailable, match="input limit"):
        translate_he_to_en("מילה " * 513)
    assert model.generate_batch.call_count == 1
    tokenizer.decode.assert_not_called()


@pytest.mark.skipif(not (mt._model_directory() / "model.bin").is_file(), reason="requires staged offline MT weights")
@pytest.mark.parametrize("text, keywords", [("איפה נמצא המוזיאון?", ("where", "museum")),
                                            ("השארתי את הספר על השולחן.", ("book", "table"))])
def test_real_model_outside_command_vocabulary(text, keywords):
    assert translate_timed(text, draft=True).english is None  # Not a phrasebook hit.
    result = translate_timed(text)
    assert result.english and all(word in result.english.lower() for word in keywords), result
    assert not result.error and result.translation_ms > 0
