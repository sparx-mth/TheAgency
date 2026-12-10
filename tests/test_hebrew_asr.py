"""ASR unit tests run without weights; set HEBREW_ASR_FIXTURE for the offline replay test."""

import json
import os
import unicodedata
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from sparx_agency.core.audio import hebrew_asr as asr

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


def words(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c)[0] not in "PM").split()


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
        exact += actual == expected
    assert exact >= 1
