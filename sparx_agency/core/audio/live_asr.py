"""Live Hebrew command drafts and finals; no device capture or UI dependencies."""

from collections import deque
from threading import Condition

from sparx_agency.core.audio.hebrew_asr import RATE, CommandSegmenter, transcribe_command


class LiveDecoder:
    """One capture producer (feed/finish) and one inference consumer (run) per session."""

    _PREVIEW_BYTES = int(0.512 * RATE) * 2
    _MAX_FINALS = 4

    def __init__(self, vad):
        self._segment = CommandSegmenter(vad)
        self._ready = Condition()
        self._finals = deque()
        self._draft = None
        self._command = 0
        self._preview_at = self._PREVIEW_BYTES
        self._closed = False

    def feed(self, block):
        """Accept a block without waiting for Whisper; return current VAD activity."""
        with self._ready:
            if self._closed:
                return False
            final = self._segment.feed(block)
            if final is not None:
                self._enqueue_final(final)
            elif self._segment.speaking and len(self._segment.pcm) >= self._preview_at:
                self._draft = (self._command, bytes(self._segment.pcm))
                self._preview_at = len(self._segment.pcm) + self._PREVIEW_BYTES
                self._ready.notify()
            return self._segment.speaking

    def _enqueue_final(self, pcm):
        if len(self._finals) >= self._MAX_FINALS:
            raise RuntimeError("Decoder cannot keep up with capture; stop and restart listening.")
        self._finals.append((self._command, pcm))
        self._draft = None
        self._command += 1
        self._preview_at = self._PREVIEW_BYTES
        self._ready.notify()

    def finish(self):
        """On Stop or EOF, discard obsolete drafts and drain all finals, including the tail."""
        with self._ready:
            if self._closed:
                return
            try:
                if pcm := self._segment.finish():
                    self._enqueue_final(pcm)
            finally:
                self._closed = True
                self._ready.notify()

    def run(self, model, publish):
        """Publish (is_final, Transcript) in order, never running ASR/MT on capture."""
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._finals or self._draft or self._closed)
                final = bool(self._finals)
                if final:
                    command, pcm = self._finals.popleft()
                elif self._draft:
                    (command, pcm), self._draft = self._draft, None
                else:
                    return
            transcript = transcribe_command(model, pcm, draft=not final)
            with self._ready:
                obsolete = not final and command != self._command
            if not obsolete:
                publish(final, transcript)
