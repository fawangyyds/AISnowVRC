"""GPT-SoVITS synthesis and playback.

Three request shapes are supported:

* ``stream`` (default): ``POST /api/v2/tts`` with ``streaming_mode``: the server
  sends each synthesized fragment as soon as it is ready and it is played at
  once, so the first sound comes about a second earlier than with ``v3``.
* ``v3``: ``POST /api/v3/tts`` with ``voice_id`` -> task id, poll
  ``GET /api/v3/tts/{id}``, download ``GET /api/v3/tts/{id}/audio``.
* ``v2``: ``POST /tts`` with a reference clip, answered with raw WAV.

For ``v3``/``v2`` the reply is split into sentences; while one sentence plays the
next one is already being synthesized. When the streaming request fails before
any sound (older server), ``stream`` falls back to the ``v3`` path.
"""

from __future__ import annotations

import asyncio
import io
import logging
import queue
import re
import threading
import time
import wave
from collections import deque
from typing import Callable, Deque, List, Optional, Tuple

import httpx
import numpy as np

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]*[”’」』\"')\]]*|\n+")
_TAG_RE = re.compile(r"\[[A-Za-z][A-Za-z\s,'-]{0,40}\]")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002700-\U000027BF\U00002600-\U000026FF\U0000FE00-\U0000FE0F\U0000200D]+"
)


def split_sentences(text: str, max_chars: int = 60) -> List[str]:
    """Split a reply into speakable chunks (punctuation first, then soft cuts)."""
    cleaned = _EMOJI_RE.sub("", _TAG_RE.sub("", text or ""))
    out: List[str] = []
    for piece in _SENTENCE_END.findall(cleaned):
        piece = piece.strip()
        while len(piece) > max_chars:
            cut = max(piece.rfind(c, 0, max_chars) for c in "，,、：: ")
            if cut < max_chars // 3:
                cut = max_chars
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            out.append(piece)
    return out


def _resample(audio: np.ndarray, rate: int, target_rate: int, volume: float) -> bytes:
    """Float32 mono at ``rate`` -> int16 PCM at ``target_rate`` (linear interpolation)."""
    audio = np.asarray(audio, dtype=np.float32)
    if rate != target_rate and audio.size:
        positions = np.arange(int(audio.size * target_rate / rate)) * rate / target_rate
        audio = np.interp(positions, np.arange(audio.size), audio).astype(np.float32)
    return (np.clip(audio * volume, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class StreamResampler:
    """Linear resampling of a continuous int16 mono stream fed piece by piece.

    The sampling position is kept between pieces, so joining the pieces gives the
    same signal as resampling everything at once.
    """

    def __init__(self, rate: int, target_rate: int, volume: float):
        self.step = float(rate) / float(target_rate)
        self.volume = float(volume)
        self.position = 0.0
        self.last = np.zeros((), dtype=np.float32)
        self.pending = b""  # a lone byte of the previous piece (odd-sized pieces arrive from the network)

    def feed(self, raw: bytes) -> bytes:
        """One piece of int16 mono at the source rate -> int16 stereo at the target rate."""
        raw, self.pending = self.pending + raw, b""
        if len(raw) % 2:
            raw, self.pending = raw[:-1], raw[-1:]
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        data = np.concatenate([self.last.reshape(1), samples])
        if data.size < 2:
            self.last = data[-1]
            return b""
        limit = data.size - 1
        count = max(0, int((limit - self.position) / self.step) + 1)
        if not count:
            self.last = data[-1]
            return b""
        positions = self.position + self.step * np.arange(count)
        self.position = positions[-1] + self.step - limit
        self.last = data[-1]
        out = np.interp(positions, np.arange(data.size), data)
        mono = (np.clip(out * self.volume, -1.0, 1.0) * 32767.0).astype("<i2")
        # Same sample on the left and right channel (see _open_stream).
        return np.repeat(mono, 2).tobytes()


def wav_header_rate(header: bytes) -> Optional[Tuple[int, int]]:
    """``(sample_rate, data_offset)`` of a streamed WAV once its ``fmt`` chunk arrived."""
    if len(header) < 12 or header[:4] != b"RIFF":
        return None
    offset = 12
    while offset + 8 <= len(header):
        size = int.from_bytes(header[offset + 4:offset + 8], "little")
        if header[offset:offset + 4] == b"fmt ":
            if offset + 20 > len(header):
                return None
            return int.from_bytes(header[offset + 12:offset + 16], "little"), None
        offset += 8 + size + size % 2
    return None


def wav_to_pcm(wav_bytes: bytes, target_rate: int) -> Optional[np.ndarray]:
    """Decode a PCM WAV file to float32 mono at ``target_rate``."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
            channels, width, rate, frames = handle.getnchannels(), handle.getsampwidth(), \
                handle.getframerate(), handle.getnframes()
            raw = handle.readframes(frames)
    except (wave.Error, EOFError):
        return None
    if width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != target_rate and audio.size:
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, int(audio.size * target_rate / rate), endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


def list_output_devices() -> List[str]:
    try:
        import pyaudio
    except ImportError:
        return []
    names = []
    instance = pyaudio.PyAudio()
    try:
        for index in range(instance.get_device_count()):
            info = instance.get_device_info_by_index(index)
            if info.get("maxOutputChannels"):
                names.append(f"{index}: {info.get('name')}")
    finally:
        instance.terminate()
    return names


class EchoGuard:
    """Drop transcripts that are just our own last lines coming back."""

    def __init__(self, max_lines: int = 8):
        self._lines: Deque[str] = deque(maxlen=max_lines)

    def spoken(self, text: str) -> None:
        for sentence in split_sentences(text):
            self._lines.append(sentence)

    def is_echo(self, text: str) -> bool:
        probe = re.sub(r"[\s，。！？、,.!?]", "", text or "")
        if len(probe) < 4:
            return False
        for line in self._lines:
            norm = re.sub(r"[\s，。！？、,.!?]", "", line)
            if probe in norm or norm in probe:
                return True
        return False


class TTS:
    """GPT-SoVITS client + playback with cancellation."""

    RATE = 24000

    def __init__(self, get: Callable[[str], object]):
        # ``get("tts.base_url")`` reads live config so panel edits apply at once.
        self._get = get
        self.stream_rate = self.RATE
        self._client = httpx.AsyncClient(trust_env=False)
        self.echo = EchoGuard()
        self._interrupt = threading.Event()
        self._playing = asyncio.Event()
        self._voice_cache: Tuple[str, dict] = ("", {})
        self._selected_model: dict = {}
        self._stream_retry_at = 0.0
        #: Seconds from the start of ``speak`` to the first sample written to the device.
        self.first_audio_seconds: Optional[float] = None

    async def close(self) -> None:
        await self._client.aclose()

    def interrupt(self) -> None:
        self._interrupt.set()

    @property
    def speaking(self) -> bool:
        return self._playing.is_set()

    def _url(self, path: str) -> str:
        base = str(self._get("tts.base_url") or "").strip().rstrip("/")
        if "://" not in base:
            base = "http://" + base
        return base + path

    # -- synthesis ---------------------------------------------------------

    async def synthesize(self, text: str) -> Optional[np.ndarray]:
        try:
            return await asyncio.wait_for(self._synthesize(text),
                                          timeout=float(self._get("tts.task_timeout") or 60))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("tts: synthesis of %r failed: %s", text[:40], exc)
            return None

    async def _synthesize(self, text: str) -> Optional[np.ndarray]:
        timeout = float(self._get("tts.request_timeout") or 60)
        if str(self._get("tts.api") or "v3").lower() == "v2":
            payload = {
                "text": text,
                "text_lang": self._get("tts.text_lang") or "zh",
                "ref_audio_path": self._get("tts.ref_audio_path"),
                "prompt_text": self._get("tts.prompt_text"),
                "prompt_lang": self._get("tts.prompt_lang") or "zh",
                "media_type": "wav",
            }
            response = await self._client.post(self._url("/tts"), json=payload, timeout=timeout)
            response.raise_for_status()
            return wav_to_pcm(response.content, self.RATE)

        response = await self._client.post(
            self._url("/api/v3/tts"),
            json={"text": text, "voice_id": str(self._get("tts.voice_id") or "1"), "media_type": "wav"},
            timeout=timeout,
        )
        response.raise_for_status()
        submitted = response.json()
        task_id = submitted.get("task_id") or submitted.get("id")
        if task_id is None:
            raise RuntimeError(f"tts submit has no task_id: {str(submitted)[:120]}")
        deadline = time.monotonic() + float(self._get("tts.task_timeout") or 60)
        while time.monotonic() < deadline:
            status = (await self._client.get(self._url(f"/api/v3/tts/{task_id}"), timeout=timeout)).json()
            state = str(status.get("status") or "").lower()
            if state in {"failed", "error", "cancelled", "canceled"} or status.get("error"):
                raise RuntimeError(f"tts task failed: {status.get('error') or state}")
            if status.get("done") or state in {"done", "completed", "success"}:
                audio = await self._client.get(self._url(f"/api/v3/tts/{task_id}/audio"), timeout=timeout)
                audio.raise_for_status()
                return wav_to_pcm(audio.content, self.RATE)
            await asyncio.sleep(0.15)
        raise TimeoutError("tts task did not finish in time")

    # -- playback ----------------------------------------------------------

    def _open_stream(self, pyaudio):
        device_index = None
        wanted = str(self._get("tts.output_device") or "").strip().lower()
        if wanted:
            matches = []
            for index in range(pyaudio.get_device_count()):
                info = pyaudio.get_device_info_by_index(index)
                if info.get("maxOutputChannels") and wanted in str(info.get("name", "")).lower():
                    matches.append(index)
            # WASAPI first: the DirectSound view of a virtual cable can accept every write at
            # once and still stay silent.
            if matches:
                device_index = min(matches, key=lambda index: 0 if "wasapi" in str(
                    pyaudio.get_host_api_info_by_index(pyaudio.get_device_info_by_index(index)["hostApi"])
                    ["name"]).lower() else 1)
            if device_index is None:
                logger.warning("tts: output device %r not found, using the default", wanted)
        # WASAPI does not resample: the stream has to run at the device's own rate.
        info = pyaudio.get_device_info_by_index(device_index) if device_index is not None \
            else pyaudio.get_default_output_device_info()
        self.stream_rate = int(info.get("defaultSampleRate") or self.RATE)
        # paInt16 is a module constant (PyAudio >= 0.2.14 no longer exposes it on the object).
        import pyaudio as pyaudio_module

        # Stereo on purpose: VB-CABLE's mono WASAPI path doubles the pitch, its stereo path is correct.
        return pyaudio.open(
            format=pyaudio_module.paInt16, channels=2, rate=self.stream_rate, output=True,
            output_device_index=device_index,
        )

    async def speak(self, text: str) -> bool:
        """Speak ``text``; returns False when interrupted before finishing."""
        started = time.monotonic()
        self.first_audio_seconds = None
        api = str(self._get("tts.api") or "stream").lower()
        if api == "stream" and time.monotonic() >= self._stream_retry_at:
            done = await self._speak_stream(text, started)
            if done is not None:
                return done
        return await self._speak_batch(text, started)

    # -- streaming ---------------------------------------------------------

    async def _voice(self) -> dict:
        """Reference clip and model of the configured voice (read again when the voice changes)."""
        key = str(self._get("tts.voice_id") or "1")
        if self._voice_cache[0] != key:
            response = await self._client.get(self._url(f"/api/v3/voices/{key}"))
            response.raise_for_status()
            self._voice_cache = (key, response.json())
        return self._voice_cache[1]

    async def _select_model(self, voice: dict) -> None:
        """/api/v2/tts uses the server's currently loaded model: load the one of this voice."""
        model = dict(voice.get("model") or {})
        if not model.get("gpt_weights") or model == self._selected_model:
            return
        for endpoint, field in (("set_gpt_weights", "gpt_weights"), ("set_sovits_weights", "sovits_weights")):
            if not model.get(field):
                continue
            response = await self._client.get(self._url(f"/api/v2/{endpoint}"), params={"weights_path": model[field]})
            response.raise_for_status()
        self._selected_model = model

    async def _speak_stream(self, text: str, started: float) -> Optional[bool]:
        """Stream one reply to the device. None = nothing was played, use the batch path instead."""
        self._interrupt.clear()
        self._playing.set()
        self.echo.spoken(text)
        pieces: "queue.Queue[Optional[bytes]]" = queue.Queue()
        source_rate: List[int] = []
        loop = asyncio.get_running_loop()
        played = threading.Event()
        finished = threading.Event()

        async def read() -> None:
            try:
                voice = await self._voice()
                await self._select_model(voice)
                reference, params = voice.get("ref_audio") or {}, voice.get("params") or {}
                payload = {
                    "text": text,
                    "ref_audio_path": reference.get("path") or self._get("tts.ref_audio_path"),
                    "prompt_text": reference.get("prompt_text", "") or self._get("tts.prompt_text"),
                    "prompt_lang": reference.get("prompt_lang") or self._get("tts.prompt_lang") or "zh",
                    "text_lang": params.get("text_lang") or self._get("tts.text_lang") or "zh",
                    "text_split_method": params.get("text_split_method") or "cut5",
                    "streaming_mode": True,
                    "media_type": "wav",
                }
                timeout = float(self._get("tts.request_timeout") or 60)
                header = b""
                async with self._client.stream("POST", self._url("/api/v2/tts"), json=payload, timeout=timeout) as r:
                    if r.status_code >= 400:
                        raise RuntimeError(f"HTTP {r.status_code}: {str(await r.aread())[:160]}")
                    async for chunk in r.aiter_bytes():
                        if self._interrupt.is_set():
                            break
                        if not source_rate:
                            # The stream starts with a WAV header whose sizes are zero; what follows is raw PCM.
                            header += chunk
                            found = wav_header_rate(header)
                            if not found or len(header) < 44:
                                continue
                            source_rate.append(found[0] or self.RATE)
                            chunk = header[44:]
                        if chunk:
                            pieces.put(chunk)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("tts: streaming synthesis failed: %s", exc)
            finally:
                pieces.put(None)

        def worker() -> None:
            try:
                import pyaudio

                instance = pyaudio.PyAudio()
                try:
                    # Opened while the first fragment is still being synthesized, so it plays at once.
                    stream = self._open_stream(instance)
                    resampler = None
                    written, first_write = 0.0, 0.0
                    try:
                        while True:
                            try:
                                piece = pieces.get(timeout=0.2)
                            except queue.Empty:
                                if self._interrupt.is_set():
                                    break
                                continue
                            if piece is None or self._interrupt.is_set():
                                break
                            if resampler is None:
                                resampler = StreamResampler(source_rate[0], self.stream_rate,
                                                            float(self._get("tts.volume") or 1.0))
                            pcm = resampler.feed(piece)
                            if not pcm:
                                continue
                            if not written:
                                first_write = time.monotonic()
                                self.first_audio_seconds = first_write - started
                            stream.write(pcm)
                            written += len(pcm) / (self.stream_rate * 4)
                            played.set()
                        # write() only queues the audio. With some output devices it returns at
                        # once, and closing the stream would drop everything not played yet.
                        while not self._interrupt.is_set():
                            remaining = written - (time.monotonic() - first_write)
                            if remaining <= 0:
                                break
                            time.sleep(min(0.05, remaining))
                        stream.stop_stream()
                    finally:
                        stream.close()
                finally:
                    instance.terminate()
            except Exception as exc:
                logger.error("tts: streaming playback failed: %s", exc)
            finally:
                finished.set()

        reader = asyncio.ensure_future(read())
        threading.Thread(target=worker, name="tts-stream", daemon=True).start()
        try:
            await reader
            # The playback thread cannot touch the event loop: poll for its end. It only ends after
            # every queued piece is played, so "nothing played" can be decided afterwards.
            deadline = time.monotonic() + float(self._get("tts.task_timeout") or 60)
            while not finished.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            if not played.is_set() and not self._interrupt.is_set():
                # Not one sample arrived: the server probably cannot stream. Try again later.
                self._stream_retry_at = time.monotonic() + 300
                return None
            return not self._interrupt.is_set()
        finally:
            reader.cancel()
            self._interrupt.set()
            self._playing.clear()

    async def _speak_batch(self, text: str, started: float = 0.0) -> bool:
        """Sentence by sentence: synthesize one while the previous plays."""
        sentences = split_sentences(text)
        if not sentences:
            return True
        self._interrupt.clear()
        self._playing.set()
        self.echo.spoken(text)
        started = started or time.monotonic()
        pending = asyncio.ensure_future(self.synthesize(sentences[0]))
        try:
            for index, sentence in enumerate(sentences):
                if index + 1 < len(sentences):
                    # Prefetch the next sentence while the current one plays.
                    nxt = asyncio.ensure_future(self.synthesize(sentences[index + 1]))
                audio = await pending
                if index + 1 < len(sentences):
                    pending = nxt
                if audio is None:
                    continue
                if not await self._play(audio):
                    return False
            return True
        finally:
            pending.cancel()
            self._playing.clear()

    async def _play(self, audio: np.ndarray) -> bool:
        """Play one chunk in a worker thread; returns False when interrupted."""
        loop = asyncio.get_running_loop()
        done: asyncio.Future = loop.create_future()
        volume = float(self._get("tts.volume") or 1.0)

        def worker() -> None:
            try:
                import pyaudio

                instance = pyaudio.PyAudio()
                try:
                    stream = self._open_stream(instance)
                    mono = np.frombuffer(_resample(audio, self.RATE, self.stream_rate, volume), "<i2")
                    # Same sample on the left and right channel (see _open_stream).
                    pcm = np.repeat(mono, 2).tobytes()
                    chunk = self.stream_rate * 2 * 2 // 10  # 100 ms of stereo int16
                    started = time.monotonic()
                    written = 0.0  # seconds of audio handed to the stream
                    try:
                        for offset in range(0, len(pcm), chunk):
                            if self._interrupt.is_set():
                                break
                            stream.write(pcm[offset:offset + chunk])
                            written += len(pcm[offset:offset + chunk]) / (self.stream_rate * 4)
                        # write() only queues the audio. With some output devices it returns
                        # at once, and closing the stream would drop everything not played yet.
                        while not self._interrupt.is_set():
                            remaining = written - (time.monotonic() - started)
                            if remaining <= 0:
                                break
                            time.sleep(min(0.05, remaining))
                        stream.stop_stream()
                    finally:
                        stream.close()
                finally:
                    instance.terminate()
                loop.call_soon_threadsafe(done.set_result, not self._interrupt.is_set())
            except Exception as exc:
                logger.error("tts: playback failed: %s", exc)
                loop.call_soon_threadsafe(done.set_result, False)

        threading.Thread(target=worker, name="tts-play", daemon=True).start()
        return await done
