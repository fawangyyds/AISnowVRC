"""Client side of the ASR worker plus speaker identity across utterances.

``AsrClient`` spawns ``asr_worker.py`` with the configured interpreter, hands it
every utterance and reports ``Transcript`` objects back on the asyncio loop.

Speaker identity: the worker's diarizer labels speakers inside one utterance;
across utterances a voice print links the same voice to one ``说话人N`` label.
The print is the diarizer's own speaker vector when the worker sends one
(checked at ~0.91 cosine on synthesized voices), otherwise the long-term
spectrum shape of the dominant speaker's audio (needs ~0.935).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

RATE = 16000
#: Cosine score for the spectrum voice print above which two utterances count as one voice.
SPECTRAL_MATCH = 0.935


@dataclass
class Transcript:
    text: str
    speaker: str
    speaker_id: int
    started: float
    multi_speaker: bool = False
    raw_speakers: List[list] = field(default_factory=list)
    #: Wall clock of the end of speech (speech end = recognition start).
    ended: float = 0.0
    #: Seconds the worker needed for this utterance (recognition + speakers).
    asr_seconds: float = 0.0


def voice_print(pcm: np.ndarray) -> np.ndarray:
    """Spectral-shape vector of one utterance (mean and spread over time)."""
    mono = np.asarray(pcm, dtype=np.float32).reshape(-1) / 32768.0
    frame, step = 512, 240
    if mono.size < frame:
        mono = np.pad(mono, (0, frame - mono.size))
    count = 1 + (mono.size - frame) // step
    spectrum = np.stack([np.abs(np.fft.rfft(mono[i * step:i * step + frame] * np.hanning(frame)))[:200]
                         for i in range(count)])
    spectrum = np.log1p(spectrum * 50)
    return np.concatenate([spectrum.mean(axis=0), spectrum.std(axis=0)]).astype(np.float32)


class Speakers:
    """Cluster voice prints into stable labels (``说话人1``, ``说话人2`` ...).

    One speaker may carry prints of different kinds (the diarizer's vector and a
    spectrum); only prints of the same kind are ever compared.
    """

    def __init__(self, match: float = 0.91, max_speakers: int = 0):
        self.match = float(match)
        #: Speakers ever created at most (0 = no limit); once the list is full, a line that
        #: matches nobody goes to the closest known speaker instead of a new label.
        self.max_speakers = int(max_speakers)
        self.prints: List[List[np.ndarray]] = []
        #: Cosine score of the last ``identify`` call against its chosen speaker (0 for a new one).
        self.last_score = 0.0
        #: The last ``identify`` call went to the closest speaker only because the list was full.
        self.last_was_forced = False

    def identify(self, voice: np.ndarray, match: Optional[float] = None) -> int:
        voice = voice / (np.linalg.norm(voice) or 1.0)
        limit = self.match if match is None else float(match)
        best: Optional[int] = None
        best_score = 0.0
        for index, prints in enumerate(self.prints):
            for known in prints:
                if known.shape != voice.shape:
                    continue
                score = float(np.dot(voice, known))
                # The closest speaker is found whatever its score, for a full list.
                if best is None or score > best_score:
                    best, best_score = index, score
        self.last_score, self.last_was_forced = best_score, False
        if best is not None and best_score >= limit:
            self.remember(best, voice)
            return best
        full = self.max_speakers > 0 and len(self.prints) >= self.max_speakers
        if full and best is not None:
            # Not blended into that speaker: the line may belong to a voice never seen before.
            self.last_was_forced = True
            return best
        self.prints.append([voice])
        return len(self.prints) - 1

    def remember(self, speaker_id: int, voice: np.ndarray) -> None:
        """Add or refresh one print of an already identified speaker."""
        voice = voice / (np.linalg.norm(voice) or 1.0)
        prints = self.prints[speaker_id]
        for index, known in enumerate(prints):
            if known.shape == voice.shape:
                merged = 0.8 * known + 0.2 * voice
                prints[index] = merged / (np.linalg.norm(merged) or 1.0)
                return
        prints.append(voice)

    @staticmethod
    def label(speaker_id: int) -> str:
        return f"说话人{speaker_id + 1}"


def dominant_range(speakers: List[list], duration: float) -> Tuple[int, float, float]:
    """Label and time range of the speaker who talked longest in the utterance."""
    if not speakers:
        return -1, 0.0, duration
    totals: Dict[int, float] = {}
    for label, start, end in speakers:
        totals[int(label)] = totals.get(int(label), 0.0) + max(0.0, float(end) - float(start))
    label = max(totals, key=totals.get)
    ranges = [(float(s), float(e)) for spk, s, e in speakers if int(spk) == label]
    return label, min(r[0] for r in ranges), max(r[1] for r in ranges)


class AsrClient:
    """Manage the worker process and serialize utterances through it."""

    def __init__(self, config, on_transcript: Callable[[Transcript], None], loop: asyncio.AbstractEventLoop):
        self._cfg = config
        self._on_transcript = on_transcript
        self._loop = loop
        self._queue: "queue.Queue[Tuple[int, np.ndarray, float, float]]" = queue.Queue()
        self._next_id = 0
        self.speakers = Speakers(float(config.get("asr.speaker_match") or 0.91),
                                 int(config.get("asr.max_speakers") or 0))
        self.ready = asyncio.Event()
        self.error: Optional[str] = None
        self.diarization = False
        self._process: Optional[subprocess.Popen] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._thread: Optional[threading.Thread] = None
        #: Last lines the worker wrote, kept for the error message when it stops.
        self._stderr_tail: List[str] = []

    @staticmethod
    def _is_noise(line: str) -> bool:
        """Library warnings are not logged; lines of a traceback always are."""
        return "warn" in line.lower() and "traceback" not in line.lower() and not line.lstrip().startswith("File ")

    def _failure(self, message: str) -> str:
        """``message`` plus how the worker ended and what it said last."""
        code = self._process.poll() if self._process is not None else None
        tail = " | ".join(line[:200] for line in self._stderr_tail[-4:])
        return f"{message}; worker exit code {code}" + (f"; last output: {tail}" if tail else "")

    def _python(self) -> str:
        custom = str(self._cfg.get("asr.python") or "").strip()
        return str(self._cfg.path_of("asr.python")) if custom else sys.executable

    def start(self) -> None:
        options = {
            "model_path": str(self._cfg.path_of("asr.model_path")),
            "device": self._cfg.get("asr.device"),
            "dtype": self._cfg.get("asr.dtype"),
            "language": self._cfg.get("asr.language"),
            "diarization": bool(self._cfg.get("asr.diarization")),
            "sortformer_path": str(self._cfg.path_of("asr.sortformer_path")),
        }
        # Options go over the command line as ASCII escapes: the same code-page rule as for stdout.
        options = json.loads(json.dumps(options, ensure_ascii=True))
        worker = Path(__file__).with_name("asr_worker.py")
        logger.info("asr: starting worker with %s", self._python())
        self._process = subprocess.Popen(
            [self._python(), str(worker), json.dumps(options)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._stderr_thread = threading.Thread(target=self._pump_stderr, name="asr-stderr", daemon=True)
        self._stderr_thread.start()
        self._thread = threading.Thread(target=self._run, name="asr-client", daemon=True)
        self._thread.start()

    def _pump_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for raw in iter(process.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            self._stderr_tail = (self._stderr_tail + [line])[-8:]
            if line and not self._is_noise(line):
                logger.info("asr worker: %s", line[:300])

    def submit(self, pcm: np.ndarray, gap: float, started: float) -> None:
        self._next_id += 1
        self._queue.put((self._next_id, pcm, gap, started))

    def _run(self) -> None:
        process = self._process
        if process is None or process.stdout is None or process.stdin is None:
            return
        try:
            first = self._read_json(process.stdout, expect="ready")
            if first is None or first.get("type") != "ready":
                raise RuntimeError(f"worker did not start ({first.get('error') or first.get('type') or 'no answer'})")
            self.diarization = bool(first.get("diarization"))
        except Exception as exc:
            time.sleep(0.3)  # let the stderr pump read the worker's last lines
            self.error = self._failure(str(exc))
            logger.error("asr: %s", exc)
            self._loop.call_soon_threadsafe(self.ready.set)
            return
        self._loop.call_soon_threadsafe(self.ready.set)
        logger.info("asr: ready (diarization=%s)", self.diarization)

        while True:
            try:
                request = self._queue.get(timeout=0.2)
            except queue.Empty:
                if process.poll() is not None:
                    break
                continue
            request_id, pcm, gap, started = request
            try:
                payload = {"id": request_id, "pcm": base64.b64encode(pcm.astype("<i2").tobytes()).decode("ascii"),
                           "gap": round(gap, 2)}
                process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
                process.stdin.flush()
                sent = time.monotonic()
                answer = self._read_json(process.stdout)
            except Exception as exc:
                self.error = self._failure(str(exc))
                logger.error("asr: worker failed: %s", exc)
                break
            if answer.get("error"):
                logger.warning("asr: %s", answer["error"])
                continue
            try:
                transcript = self._to_transcript(answer, pcm, gap, started)
            except Exception as exc:
                # One bad utterance must not take the whole recognition down with it.
                logger.exception("asr: could not process an utterance: %s", exc)
                continue
            if transcript:
                transcript.asr_seconds = time.monotonic() - sent
                transcript.ended = time.time() - transcript.asr_seconds
                self._loop.call_soon_threadsafe(self._on_transcript, transcript)
        logger.warning("asr: worker stopped")

    @staticmethod
    def _read_json(stream, expect: Optional[str] = None, limit: int = 200) -> dict:
        """Next JSON line, skipping library noise on stdout; bails when the worker dies.

        A ``fatal`` line is returned whatever ``expect`` says: it is the worker's own reason
        for stopping, and waiting for the expected type would only reach end of pipe.
        """
        for _ in range(limit):
            raw = stream.readline()
            if not raw:
                return {}
            try:
                value = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            if isinstance(value, dict) and (expect is None or value.get("type") in (expect, "fatal")):
                return value
        return {}

    def _to_transcript(self, answer: dict, pcm: np.ndarray, gap: float, started: float) -> Optional[Transcript]:
        text = str(answer.get("text") or "").strip()
        if not text:
            return None
        ranges = answer.get("speakers") or []
        duration = len(pcm) / RATE
        label, begin, end = dominant_range(ranges, gap + duration)
        if ranges:
            # Audio of the dominant speaker only, so the voice print is not a mixture.
            offset = max(0.0, begin - gap)
            piece = pcm[int(offset * RATE): int(end * RATE)]
            piece = piece if piece.size > RATE // 4 else pcm
        else:
            piece = pcm
        spectrum = voice_print(piece)
        embedding = answer.get("embedding") or []
        if isinstance(embedding, list) and len(embedding) >= 16:
            speaker_id = self.speakers.identify(np.asarray(embedding, dtype=np.float32))
            # The spectrum of this speaker too, so lines of his cut out of a mixed utterance
            # (identified by spectrum only) can still be linked to him.
            self.speakers.remember(speaker_id, spectrum)
        else:
            speaker_id = self.speakers.identify(spectrum, match=SPECTRAL_MATCH)
        logger.info("asr: %s (voice match %.2f, %d speakers so far%s)", Speakers.label(speaker_id),
                    self.speakers.last_score, len(self.speakers.prints),
                    ", closest one: the list is full" if self.speakers.last_was_forced else "")
        labels = {int(item[0]) for item in ranges}
        return Transcript(text=text, speaker=Speakers.label(speaker_id), speaker_id=speaker_id, started=started,
                          multi_speaker=len(labels) > 1, raw_speakers=ranges)

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
            process.wait(timeout=3)
        except Exception:
            process.kill()
