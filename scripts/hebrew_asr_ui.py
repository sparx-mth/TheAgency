"""Local desktop UI for live Hebrew transcription and English translation."""

import argparse
import math
import sys
import time
from contextlib import closing
from threading import Event, Thread
from typing import Optional

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W

from scripts import hebrew_asr as cli
from sparx_agency.core.audio import hebrew_asr as asr
from sparx_agency.core.audio.live_asr import LiveDecoder


class Session(QtCore.QObject):
    listening = QtCore.pyqtSignal()
    meter = QtCore.pyqtSignal(int, bool)
    transcript = QtCore.pyqtSignal(bool, object)
    draining = QtCore.pyqtSignal()
    ended = QtCore.pyqtSignal(str)

    def __init__(self, device, wav):
        super().__init__()
        self.device, self.wav = device, wav
        self.recognizer = None

    def run(self, stop):
        """One decoder thread per session; reuse weights, never VAD history."""
        error = ""
        try:
            if self.recognizer is None:
                self.recognizer = asr.load_recognizer(self.device)
            model, vad = self.recognizer
            vad.reset()
            if not stop.is_set():
                self._stream(stop, model, LiveDecoder(vad))
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            self.ended.emit(error)

    def _stream(self, stop, model, decoder):
        errors = []

        def capture():
            try:
                source = asr.wav_blocks(self.wav, time.monotonic()) if self.wav else cli.microphone_blocks(stop)
                with closing(source):
                    for index, block in enumerate(source):
                        if stop.is_set():
                            break
                        if index == 0:
                            self.listening.emit()
                        speech = decoder.feed(block)
                        if index % 2 == 0:  # ~16 meter updates/s; independent of decode speed.
                            samples = np.frombuffer(block, "<i2").astype(np.float32) / 32768
                            rms = math.sqrt(float(np.mean(samples * samples)))
                            db = 20 * math.log10(max(rms, 1e-6))
                            self.meter.emit(max(0, min(100, round((db + 60) * 100 / 60))), speech)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()
                self.draining.emit()
                try:
                    decoder.finish()
                except Exception as exc:
                    errors.append(exc)

        reader = Thread(target=capture, name="hebrew-audio-capture")
        reader.start()
        try:
            decoder.run(model, self.transcript.emit)
        finally:
            stop.set()
            reader.join()
        if errors:
            raise errors[0]


STYLE = """
QWidget#window { background: #101923; }
QLabel { color: #dce8f1; font-size: 15px; }
QLabel#title { font-size: 28px; font-weight: bold; }
QLabel#eyebrow, QLabel#badge { color: #77dfcb; font-size: 12px; font-weight: bold; }
QLabel#badge { background: #1d383d; border-radius: 8px; padding: 6px 12px; }
QFrame#card { background: #182531; border: 1px solid #314451; border-radius: 12px; }
QLabel#draft { color: #91e4d7; font-size: 22px; }
QPlainTextEdit { background: transparent; color: #f0f5fa; border: none; font-size: 23px; }
QPushButton { background: #76dfc7; color: #10251f; border-radius: 8px; padding: 10px 20px; font-weight: bold; }
QPushButton:hover { background: #a4eedd; } QPushButton:disabled { background: #354650; color: #a4b4be; }
QPushButton#clear { background: transparent; color: #abc0ce; }
QProgressBar { background: #2b3c49; border: none; border-radius: 4px; max-height: 9px; }
QProgressBar::chunk { background: #6cd6bd; border-radius: 4px; }
"""


def label(text, name):
    widget = W.QLabel(text)
    widget.setObjectName(name)
    widget.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    return widget


def action_button(text, action):
    widget = W.QPushButton(text)
    # The system PyQt5 stubs describe clicked as a descriptor even on instances.
    clicked = widget.clicked
    assert isinstance(clicked, QtCore.pyqtBoundSignal)
    clicked.connect(action)
    return widget


class Window(W.QWidget):
    def __init__(self, device, wav=None):
        super().__init__()
        self.session = Session(device, wav)
        self.stop = None
        self.closing = False
        self.setObjectName("window")
        self.setWindowTitle("Hebrew speech · Live translation")
        self.resize(760, 620)
        self.setStyleSheet(STYLE)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 22)
        layout.setSpacing(12)
        header = W.QHBoxLayout()
        header.addWidget(label("LOCAL AUDIO   /   HEBREW → ENGLISH", "eyebrow"))
        header.addStretch()
        header.addWidget(label(f"{device.upper()}   ·   {'REPLAY' if wav else 'MIC'}", "badge"))
        layout.addLayout(header)
        layout.addWidget(label("Live transcription & translation", "title"))
        self.status = label("Ready. No input is being captured.", "status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._text_panel(layout)
        controls = W.QHBoxLayout()
        self.button = action_button("Start replay" if wav else "Start listening", self.toggle)
        controls.addWidget(self.button)
        controls.addWidget(label("Input", "meterLabel"))
        self.level = W.QProgressBar()
        self.level.setTextVisible(False)
        self.level.setValue(0)
        controls.addWidget(self.level, 1)
        self.activity = label("VAD: off", "badge")
        controls.addWidget(self.activity)
        layout.addLayout(controls)
        for signal, slot in ((self.session.listening, self._listening), (self.session.meter, self._meter),
                             (self.session.transcript, self._text), (self.session.draining, self._draining),
                             (self.session.ended, self._ended)):
            signal.connect(slot, QtCore.Qt.ConnectionType.QueuedConnection)

    def _text_panel(self, layout):
        card = W.QFrame()
        card.setObjectName("card")
        box = W.QVBoxLayout(card)
        box.setContentsMargins(18, 12, 18, 16)
        heading = W.QHBoxLayout()
        heading.addWidget(label("TRANSCRIPT", "eyebrow"))
        heading.addStretch()
        self.history = W.QPlainTextEdit()
        self.clear = action_button("Clear", self.history.clear)
        self.clear.setObjectName("clear")
        heading.addWidget(self.clear)
        box.addLayout(heading)
        self.history.setReadOnly(True)
        self.history.setPlaceholderText("Final commands appear here")
        rtl = QtCore.Qt.LayoutDirection.RightToLeft
        right = QtCore.Qt.Alignment(QtCore.Qt.AlignmentFlag.AlignRight) | QtCore.Qt.AlignmentFlag.AlignAbsolute
        # Hebrew, English and timings get separate paragraphs with natural bidi direction.
        option = self.history.document().defaultTextOption()
        option.setTextDirection(QtCore.Qt.LayoutDirection.LayoutDirectionAuto)
        self.history.document().setDefaultTextOption(option)
        box.addWidget(self.history, 1)
        box.addWidget(label("LIVE DRAFT   /   MAY CHANGE", "eyebrow"))
        self.draft = label("", "draft")
        self.draft.setMinimumHeight(36)
        self.draft.setWordWrap(True)
        self.draft.setLayoutDirection(rtl)
        self.draft.setAlignment(QtCore.Qt.Alignment(right | QtCore.Qt.AlignmentFlag.AlignVCenter))
        box.addWidget(self.draft)
        self.draft_english = label("", "english")
        self.draft_english.setLayoutDirection(QtCore.Qt.LayoutDirection.LeftToRight)
        self.draft_english.setWordWrap(True)
        box.addWidget(self.draft_english)
        self.draft_timing = label("", "eyebrow")
        box.addWidget(self.draft_timing)
        layout.addWidget(card, 1)

    def toggle(self):
        if self.stop is not None:
            self.stop.set()
            self._draining()
            return
        self.stop = Event()
        self.status.setText(f"Preparing {self.session.device.upper()} recognizer…")
        self.button.setText("Stop")
        self.clear.setEnabled(False)
        Thread(target=self.session.run, args=(self.stop,), name="hebrew-asr-decode").start()

    def _listening(self):
        if self.stop is not None and not self.stop.is_set():
            self.status.setText("Replaying at microphone speed…" if self.session.wav else "Listening to the microphone…")

    def _meter(self, level, speaking):
        if self.stop is not None and not self.stop.is_set():
            self.level.setValue(level)
            self.activity.setText("VAD: speech" if speaking else "VAD: quiet")

    def _text(self, final, transcript: asr.Transcript):
        mt = transcript.translation
        english = mt.english if mt.english is not None else f"EN: {mt.error}"
        timing = f"ASR {transcript.decode_ms:.1f} ms   ·   Translation {mt.translation_ms:.3f} ms"
        if final or not transcript.text:
            self._clear_draft()
            if final and transcript.text:
                self.history.appendPlainText("\n".join((transcript.text, english, timing)))
        else:
            self.draft.setText(transcript.text)
            self.draft_english.setText(english)
            self.draft_timing.setText(timing)

    def _clear_draft(self):
        self.draft.clear()
        self.draft_english.clear()
        self.draft_timing.clear()

    def _draining(self):
        self.button.setEnabled(False)
        self.status.setText("Finishing transcription…")
        self.activity.setText("VAD: off")
        self.level.setValue(0)

    def _ended(self, error):
        self.stop = None
        self._clear_draft()
        self.level.setValue(0)
        self.activity.setText("VAD: off")
        self.status.setText(f"Error: {error}" if error else "Stopped. Ready for another session.")
        self.button.setText("Start replay" if self.session.wav else "Start listening")
        self.button.setEnabled(True)
        self.clear.setEnabled(True)
        if self.closing:
            self.close()

    def closeEvent(self, a0: Optional[QtGui.QCloseEvent]) -> None:
        if self.stop is None or a0 is None:
            super().closeEvent(a0)
        else:
            a0.ignore()
            self.closing = True
            self.stop.set()
            self._draining()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--wav", help="replay a mono 16 kHz PCM16 WAV instead of using the microphone")
    args = parser.parse_args()
    app = W.QApplication([sys.argv[0]])
    window = Window(args.device, args.wav)
    window.show()
    app.exec_()


if __name__ == "__main__":
    main()
