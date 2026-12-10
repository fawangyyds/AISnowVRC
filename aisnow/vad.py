"""Voice activity segmentation (energy based, numpy only).

VRChat's render stream carries every player's voice mixed with game audio, so
the speech threshold tracks the noise floor: a frame counts as speech when its
RMS is above both an absolute floor and a multiple of the slow-moving average
of quiet frames. An utterance is emitted after ``silence_ms`` without speech.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable

import numpy as np

RATE = 16000


class Utterance:
    def __init__(self, pcm: np.ndarray, gap: float, started: float):
        self.pcm = pcm            # int16 mono, 16 kHz
        self.gap = gap            # seconds of silence before this utterance
        self.started = started    # time.monotonic() of the first sample


class VadSegmenter:
    """Feed 16 kHz int16 chunks in, get whole utterances out via ``on_utterance``."""

    FRAME = 480  # 30 ms

    def __init__(self, on_utterance: Callable[[Utterance], None], threshold: float = 0.012,
                 silence_ms: int = 500, min_speech_ms: int = 300, max_utterance_ms: int = 25000,
                 preroll_ms: int = 300):
        self._on_utterance = on_utterance
        self._threshold = float(threshold)
        self._silence_frames = max(1, int(int(silence_ms) / 30))
        self._min_speech_frames = max(1, int(int(min_speech_ms) / 30))
        self._max_frames = max(1, int(int(max_utterance_ms) / 30))
        preroll_frames = max(1, int(int(preroll_ms) / 30))
        self._preroll = deque(maxlen=preroll_frames)
        self._carry = np.zeros(0, dtype=np.int16)
        self._reset()
        self._floor = 0.0
        self._last_end = time.monotonic()

    def _reset(self) -> None:
        self._buffer: list = []
        self._speech_frames = 0
        self._quiet_frames = 0
        self._frames = 0
        self._in_speech = False
        self._started = 0.0

    def _is_speech(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))) / 32768.0
        # Noise floor follows quiet frames quickly and loud ones very slowly.
        self._floor = rms if rms < self._floor else self._floor + 0.01 * (rms - self._floor)
        return rms > max(self._threshold, self._floor * 2.5)

    def feed(self, pcm: np.ndarray) -> None:
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if self._carry.size:
            pcm = np.concatenate([self._carry, pcm])
        usable = len(pcm) - len(pcm) % self.FRAME
        self._carry = pcm[usable:]
        for offset in range(0, usable, self.FRAME):
            self._push_frame(pcm[offset:offset + self.FRAME])

    def _push_frame(self, frame: np.ndarray) -> None:
        speech = self._is_speech(frame)
        if not self._in_speech:
            self._preroll.append(frame)
            self._buffer.append(frame)
            self._speech_frames = self._speech_frames + 1 if speech else 0
            if self._speech_frames >= self._min_speech_frames:
                now = time.monotonic()
                self._in_speech = True
                self._started = now - self._speech_frames * 0.03
                self._buffer = list(self._preroll) + self._buffer
                self._frames = len(self._buffer)
                self._quiet_frames = 0
            elif len(self._buffer) > 17:
                # 0.5 s of frames that never became speech (a click, a beat): forget them.
                self._buffer = []
            return

        self._buffer.append(frame)
        self._frames += 1
        if speech:
            self._quiet_frames = 0
        else:
            self._quiet_frames += 1
        if self._quiet_frames >= self._silence_frames or self._frames >= self._max_frames:
            pcm_out = np.concatenate(self._buffer[: len(self._buffer) - self._quiet_frames]) \
                if self._quiet_frames < len(self._buffer) else np.concatenate(self._buffer)
            now = time.monotonic()
            gap = max(0.0, self._started - self._last_end)
            self._last_end = now
            self._preroll.clear()
            self._reset()
            if pcm_out.size:
                self._on_utterance(Utterance(pcm_out, gap, self._started))

    def flush(self) -> None:
        """Emit whatever is in progress (used when capture stops)."""
        if self._in_speech and self._buffer:
            pcm_out = np.concatenate(self._buffer)
            self._reset()
            self._on_utterance(Utterance(pcm_out, 0.0, time.monotonic()))
