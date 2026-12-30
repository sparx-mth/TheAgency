"""Exercise live capture and GUI behavior without a microphone, network or GPU."""

import json
import os
import sys
import time
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import hebrew_asr as cli
from sparx_agency.core.audio import hebrew_asr as asr, live_asr
from sparx_agency.core.audio.hebrew_asr import FRAME

VOICE = b"\x00\x20" * FRAME
SILENCE = bytes(FRAME * 2)


@pytest.fixture
def empty_mt_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("HEBREW_MT_MODEL_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def test_only_latest_draft_survives_and_stop_flushes_once(empty_mt_cache):
    decoder = live_asr.LiveDecoder(any)
    seen, published = [], Event()
    model = Mock()
    model.transcribe.side_effect = lambda samples, **kw: ([SimpleNamespace(text=f"{len(samples)}:{kw['beam_size']}")], None)
    for _ in range(48):
        decoder.feed(VOICE)

    def publish(final, transcript):
        seen.append((final, transcript.text))
        published.set()

    worker = Thread(target=decoder.run, args=(model, publish))
    worker.start()
    try:
        assert published.wait(2)
    finally:
        decoder.finish()
        decoder.finish()
        worker.join(timeout=2)
    size = 48 * FRAME
    assert not worker.is_alive()
    assert seen == [(False, f"{size}:1"), (True, f"{size}:5")]


def test_slow_draft_cannot_overwrite_a_final(empty_mt_cache):
    started, release = Event(), Event()
    results = []

    def decode(samples, **options):
        if options["beam_size"] == 1:
            started.set()
            assert release.wait(3)
        return [SimpleNamespace(text=str(len(samples)))], None

    model = Mock()
    model.transcribe.side_effect = decode
    decoder = live_asr.LiveDecoder(any)
    worker = Thread(target=decoder.run, args=(model, lambda *event: results.append(event)))
    worker.start()
    try:
        for _ in range(16):
            decoder.feed(VOICE)
        assert started.wait(2)
        for block in [VOICE] * 16 + [SILENCE] * 12 + [VOICE]:
            decoder.feed(block)
    finally:
        decoder.finish()
        release.set()
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert [(final, event.text) for final, event in results] == [(True, str(44 * FRAME)), (True, str(FRAME))]


def test_backlog_fails_instead_of_silently_dropping_commands():
    decoder = live_asr.LiveDecoder(any)
    with pytest.raises(RuntimeError, match="keep up"):
        for block in ([VOICE] + [SILENCE] * 12) * 5:
            decoder.feed(block)


def test_stop_interrupts_stalled_recorder(monkeypatch):
    popen = cli.subprocess.Popen
    stop, opened = Event(), Event()
    children = []

    def spawn(_, **kwargs):
        child = popen([sys.executable, "-c", "import time; time.sleep(10)"], **kwargs)
        children.append(child)
        opened.set()
        return child

    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    reader = Thread(target=lambda: list(cli.microphone_blocks(stop)))
    reader.start()
    try:
        assert opened.wait(2)
    finally:
        stop.set()
        reader.join(timeout=2)
    assert not reader.is_alive() and children[0].poll() is not None


@pytest.fixture
def qt_app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt5.QtWidgets")
    return qt.QApplication.instance() or qt.QApplication([])


@pytest.fixture
def desktop(qt_app):
    from scripts import hebrew_asr_ui as ui

    window = ui.Window("cuda")
    window.show()
    try:
        yield qt_app, window
    finally:
        window.close()
        wait_for(qt_app, lambda: window.stop is None)


def wait_for(app, condition, timeout=4):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.002)
    assert condition()


def test_click_to_listen_draft_meter_stop_and_restart(desktop, monkeypatch):
    app, window = desktop
    vad = Mock(side_effect=any)
    model = Mock()
    model.transcribe.side_effect = lambda _, **kw: ([SimpleNamespace(
        text="מה?" if kw['beam_size'] == 1 else "היי שמי נדב, מה נשמע?")], None)
    load = Mock(return_value=(model, vad))
    monkeypatch.setattr(asr, "load_recognizer", load)
    opened = []

    def source(stop):
        opened.append(True)
        while not stop.is_set():
            time.sleep(0.002)
            yield VOICE

    monkeypatch.setattr(cli, "microphone_blocks", source)
    assert not opened and not load.called
    for run in (1, 2):
        window.button.click()
        wait_for(app, lambda: window.draft.text() == "מה?" and window.level.value() > 0)
        assert window.draft_english.text() == "What?"
        assert "ASR " in window.draft_timing.text() and "Translation " in window.draft_timing.text()
        assert window.activity.text() == "VAD: speech"
        assert len(window.history.toPlainText().splitlines()) == 3 * (run - 1)
        if run == 1:
            window.button.click()  # Stop mid-speech, without waiting for silence.
        else:
            window.close()  # Closing must also release capture and resolve the worker.
        wait_for(app, lambda: window.stop is None)
        lines = window.history.toPlainText().splitlines()
        assert lines[::3] == ["היי שמי נדב, מה נשמע?"] * run
        assert lines[1::3] == ["Hi, my name is Nadav. How are you?"] * run
        assert all("ASR " in timing and "Translation " in timing for timing in lines[2::3])
        assert not window.draft.text() and window.level.value() == 0
        assert not window.draft_english.text() and not window.draft_timing.text()
    assert len(opened) == vad.reset.call_count == 2
    load.assert_called_once_with("cuda")


def test_unknown_final_keeps_hebrew_and_does_not_reuse_previous_english(desktop, empty_mt_cache):
    _, window = desktop
    for text in ("עצור", "אל תפתח את החלון עדיין"):
        model = Mock()
        model.transcribe.return_value = ([SimpleNamespace(text=text)], None)
        window._text(True, asr.transcribe_command(model, VOICE))
    lines = window.history.toPlainText().splitlines()
    assert lines[:2] == ["עצור", "Stop."]
    assert lines[3] == "אל תפתח את החלון עדיין" and "no local MT" in lines[4]
    window.clear.click()
    assert not window.history.toPlainText()


def test_cuda_error_is_visible_and_retryable(desktop, monkeypatch):
    app, window = desktop
    monkeypatch.setattr(asr, "load_recognizer", Mock(side_effect=RuntimeError("CUDA unavailable")))
    source = Mock()
    monkeypatch.setattr(cli, "microphone_blocks", source)
    window.button.click()
    wait_for(app, lambda: window.stop is None)
    source.assert_not_called()
    assert "CUDA unavailable" in window.status.text() and window.button.isEnabled()


def test_stop_during_startup_does_not_open_microphone(desktop, monkeypatch):
    app, window = desktop
    loading, ready = Event(), Event()

    def load(_):
        loading.set()
        assert ready.wait(3)
        return Mock(), Mock()

    monkeypatch.setattr(asr, "load_recognizer", load)
    source = Mock()
    monkeypatch.setattr(cli, "microphone_blocks", source)
    window.button.click()
    try:
        assert loading.wait(2)
        window.button.click()
    finally:
        ready.set()
    wait_for(app, lambda: window.stop is None)
    source.assert_not_called()


@pytest.mark.skipif(not os.getenv("HEBREW_ASR_FIXTURE"), reason="requires cached weights and a command fixture")
def test_offline_desktop_replay(qt_app, monkeypatch):
    from scripts.hebrew_asr_ui import Window

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fixture = Path(os.environ["HEBREW_ASR_FIXTURE"])
    refs = json.loads((fixture / "reference.json").read_text(encoding="utf-8"))
    replay = asr.wav_blocks
    clock, drafts = [], []

    def timed_replay(path, started):
        clock.append(started)
        yield from replay(path, started)

    monkeypatch.setattr(asr, "wav_blocks", timed_replay)
    device = os.getenv("HEBREW_ASR_DEVICE", "cpu")
    window = Window(device, fixture / "commands.wav")
    window.show()
    try:
        window.button.click()

        def finished():
            if window.draft.text() and clock:
                drafts.append(time.monotonic() - clock[0])
            return window.stop is None

        wait_for(qt_app, finished, timeout=90)
        assert not window.status.text().startswith("Error"), window.status.text()
        lines = window.history.toPlainText().splitlines()
        assert len(lines) == 3 * len(refs)
        assert all("Translation " in line for line in lines[2::3])
        for english, ref in zip(lines[1::3], refs):
            if "english" in ref:
                assert english == ref["english"]
        if device == "cuda":
            assert any(ref["start_s"] <= t < ref["end_s"] for ref in refs for t in drafts)
    finally:
        window.close()
        wait_for(qt_app, lambda: window.stop is None, timeout=30)
