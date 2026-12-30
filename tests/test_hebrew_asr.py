"""ASR unit tests run without weights; set HEBREW_ASR_FIXTURE for the offline replay test."""

import json
import os
import sys
import unicodedata
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from sparx_agency.core.audio import hebrew_asr as asr, hebrew_translation as mt

SILENCE = bytes(2 * asr.FRAME)
VOICE = b"\x01\x00" * asr.FRAME


def vad(block):
    assert len(block) == 2 * asr.FRAME
    return float(any(block))


def test_silence_does_not_trigger_asr():
    assert not list(asr.utterances([SILENCE] * 100, vad))


def test_pause_and_eof_emit_distinct_commands():
    partial = VOICE[:78]
    blocks = [SILENCE] * 20 + [VOICE] + [SILENCE] * 15 + [VOICE, partial]
    assert list(asr.utterances(blocks, vad)) == [
        SILENCE * 5 + VOICE + SILENCE * 12, SILENCE * 3 + VOICE + partial,
    ]


def test_long_speech_is_split_without_loss():
    commands = list(asr.utterances([VOICE] * 1000, vad))
    assert len(commands) == 2
    assert max(map(len, commands)) < 30 * asr.RATE * 2
    assert b"".join(commands) == VOICE * 1000


@pytest.mark.parametrize("params", [(1, 2, asr.RATE), (2, 2, asr.RATE), (1, 2, 8000), (1, 1, asr.RATE)])
def test_wav_format_and_capture_clock(tmp_path, params: tuple[int, int, int]):
    path = tmp_path / "test.wav"
    with wave.open(str(path), "wb") as writer:
        channels, width, rate = params
        writer.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        writer.writeframes(VOICE + VOICE[:20])
    blocks = asr.wav_blocks(path, started=1.0)
    if params != (1, 2, asr.RATE):
        with pytest.raises(ValueError, match="PCM WAV"):
            next(blocks)
        return
    with patch.object(asr.time, "monotonic", side_effect=[1.0, 1.032]), patch.object(asr.time, "sleep") as sleep:
        assert list(blocks) == [VOICE, VOICE[:20]]
        assert [c.args[0] for c in sleep.call_args_list] == pytest.approx([0.032, 10 / asr.RATE])


def test_decode_forces_hebrew_and_scales_signed_pcm():
    model = Mock()
    model.transcribe.return_value = (iter([SimpleNamespace(text=" one"), SimpleNamespace(text=" two ")]), None)
    assert asr.transcribe(model, b"\x00\x80\x00\x00\x00\x40") == "one two"
    args, kwargs = model.transcribe.call_args
    np.testing.assert_array_equal(args[0], [-1, 0, 0.5])
    assert args[0].dtype == np.float32
    assert kwargs["language"] == "he" and kwargs["task"] == "transcribe"
    assert not kwargs["condition_on_previous_text"]


def test_command_times_decode_separately_from_translation(monkeypatch):
    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(text="תפתח את החלון.")], None)
    clock = Mock(side_effect=[0, 7_000_000, 7_100_000, 7_123_456])
    monkeypatch.setattr(asr.time, "perf_counter_ns", clock)
    monkeypatch.setattr(mt, "perf_counter_ns", clock)
    event = asr.transcribe_command(model, VOICE)
    assert (event.text, event.translation.english) == ("תפתח את החלון.", "Open the window.")
    assert (event.decode_ms, event.translation.translation_ms) == pytest.approx((7, 0.023456))


def test_loader_refuses_missing_cache_or_tokenizer_and_only_opens_a_directory(tmp_path, monkeypatch):
    whisper, cached = Mock(), Mock(return_value=None)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=whisper))
    monkeypatch.setitem(sys.modules, "pysilero_vad", SimpleNamespace(SileroVoiceActivityDetector=Mock()))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(try_to_load_from_cache=cached))
    monkeypatch.delenv("HEBREW_ASR_MODEL_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="Whisper is offline"):
        asr.load_recognizer()
    cached.assert_called_once_with(asr.MODEL, "model.bin", revision=asr.REVISION)
    monkeypatch.setenv("HEBREW_ASR_MODEL_DIR", str(tmp_path))
    for name in ("model.bin", "config.json", "preprocessor_config.json", "vocabulary.json"):
        (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        asr.load_recognizer()
    whisper.assert_not_called()
    (tmp_path / "tokenizer.json").touch()
    asr.load_recognizer("cpu")
    whisper.assert_called_once_with(str(tmp_path), device="cpu", local_files_only=True)


def test_cli_keeps_untranslated_hebrew_and_emits_the_next_command(monkeypatch, tmp_path, capsys):
    from scripts import hebrew_asr as cli

    texts = ["תביא לי כוס מים מהמטבח", "תלך לכוכב הלכת מאדים", "תלך לספה בסלון"]
    model = Mock()
    model.transcribe.side_effect = [([SimpleNamespace(text=t)], None) for t in texts]
    monkeypatch.delenv("HEBREW_MT_MODEL_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "load_recognizer", lambda _: (model, vad))
    monkeypatch.setattr(cli, "microphone_blocks", lambda: (b for b in ([VOICE] + [SILENCE] * 12) * 3))
    cli.main(["--device", "cpu"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["text"] for r in rows] == texts
    assert [r["english"] for r in rows] == ["Bring me a glass of water from the kitchen.", None,
                                           "Go to the sofa in the living room."]
    assert ["translation_error" in r for r in rows] == [False, True, False]
    assert all(r["decode_ms"] >= 0 and r["translation_ms"] >= 0 for r in rows)


def test_cli_conversation_finals(monkeypatch, tmp_path, capsys):
    from scripts import hebrew_asr as cli

    texts = ["מה?", "מה קורה?", "היי שמי נדב, מה נשמע?", "אחת, שתיים, שלוש."]
    model = Mock()
    model.transcribe.side_effect = [([SimpleNamespace(text=t)], None) for t in texts]
    monkeypatch.setenv("HEBREW_MT_MODEL_DIR", str(tmp_path / "absent"))
    monkeypatch.setattr(cli, "load_recognizer", lambda _: (model, vad))
    monkeypatch.setattr(cli, "microphone_blocks", lambda: (b for _ in texts for b in [VOICE] + [SILENCE] * 12))
    cli.main(["--device", "cpu"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["text"] for r in rows] == texts
    assert [r["english"] for r in rows] == ["What?", "What's up?", "Hi, my name is Nadav. How are you?",
                                           "One, two, three."]
    assert not any("translation_error" in r for r in rows)


def words(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c)[0] not in "PM").split()


def test_one_instruction_uses_first_final_only(monkeypatch, capsys, tmp_path):
    from scripts import hebrew_asr as cli

    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(text="final transcript")], None)
    translate = Mock(return_value="Enter the nurses' room: door two.")
    monkeypatch.setattr(mt, "translate_he_to_en", translate)
    monkeypatch.setattr(cli, "load_recognizer", lambda _: (model, vad))

    def iter_blocks():
        yield from [VOICE] + [SILENCE] * 12
        pytest.fail("capture continued after a complete instruction")

    monkeypatch.setattr(cli, "microphone_blocks", iter_blocks)
    captions = tmp_path / "voice.json"
    cli.main(["--one-instruction", "--device", "cpu", "--caption-file", str(captions)])
    captured = capsys.readouterr()
    assert captured.out == "Enter the nurses' room: door two.\n"
    assert captured.err.index("[HEBREW ASR]: final transcript") < captured.err.index("[ENGLISH TRANSLATION]: Enter")
    assert json.loads(captions.read_text()) == {"hebrew": "final transcript", "english": captured.out.strip()}
    translate.assert_called_once_with("final transcript")
    assert model.transcribe.call_args.kwargs["beam_size"] == 5


@pytest.mark.parametrize("blocks, text, translated", [
    ([SILENCE], "", None), ([VOICE], " ", None), ([VOICE], "unknown", None),
    ([VOICE], "final", "..."), ([VOICE], "final", "Go to \u05d7\u05d3\u05e8."),
])
def test_one_instruction_fails_closed(monkeypatch, capsys, tmp_path, blocks, text, translated):
    from scripts import hebrew_asr as cli

    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(text=text)], None)
    monkeypatch.setenv("HEBREW_MT_MODEL_DIR", str(tmp_path / "missing"))
    if translated is not None:
        monkeypatch.setattr(mt, "translate_he_to_en", lambda _: translated)
    monkeypatch.setattr(cli, "load_recognizer", lambda _: (model, vad))
    monkeypatch.setattr(cli, "microphone_blocks", lambda: (b for b in blocks))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--one-instruction", "--device", "cpu"])
    assert exc.value.code != 0
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not os.environ.get("HEBREW_ASR_FIXTURE"), reason="requires cached weights and a command fixture")
def test_offline_command_replay(monkeypatch, capsys):
    from scripts.hebrew_asr import main

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fixture = Path(os.environ["HEBREW_ASR_FIXTURE"])
    refs = json.loads((fixture / "reference.json").read_text(encoding="utf-8"))
    main(["--device", os.getenv("HEBREW_ASR_DEVICE", "cpu"), "--wav", str(fixture / "commands.wav")])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == len(refs) > 0
    exact = 0
    for row, ref in zip(rows, refs):
        actual, expected = words(row["text"]), words(ref["reference"])
        assert any("\u0590" <= c <= "\u05ff" for c in row["text"])
        assert len(actual) == len(expected) and sum(a != b for a, b in zip(actual, expected)) <= 1
        assert row["emitted_s"] >= ref["end_s"] and row["decode_ms"] > 0
        assert row["translation_ms"] >= 0 and (row["english"] is not None or row["translation_error"])
        if "english" in ref:
            assert row["english"] == ref["english"]
        exact += actual == expected
    assert exact >= 1
