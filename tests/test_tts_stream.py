import asyncio
import time

import numpy as np

from aisnow.asr_client import SPECTRAL_MATCH, Speakers, voice_print
from aisnow.tts import StreamResampler, TTS, wav_header_rate


def sine(rate, seconds=2.0):
    return (np.sin(np.arange(int(rate * seconds)) * 0.05) * 8000).astype("<i2").tobytes()


def test_resampler_keeps_its_place_between_pieces():
    raw = sine(44100, 3.0)
    whole = StreamResampler(44100, 48000, 1.0).feed(raw)
    # Odd-sized pieces exercise the lone-byte carry over.
    resampler = StreamResampler(44100, 48000, 1.0)
    pieces = b"".join(resampler.feed(raw[i:i + 997]) for i in range(0, len(raw), 997))
    assert pieces == whole
    # Stereo int16: four bytes per output sample.
    assert len(whole) == 4 * (round(132300 * 48000 / 44100) + 1)
    # Stereo: left and right sample are the same, and the volume scales the signal.
    mono = np.frombuffer(whole, "<i2").reshape(-1, 2)
    assert (mono[:, 0] == mono[:, 1]).all()
    quiet = np.frombuffer(StreamResampler(44100, 48000, 0.5).feed(sine(44100, 0.5)), "<i2")
    assert np.abs(quiet.astype(np.float32)).max() < 0.55 * 8000


def test_stream_header_gives_the_sample_rate_only_once_complete():
    assert wav_header_rate(b"RIFF$\x00\x00\x00WAVEfmt ") is None
    header = b"RIFF$\x00\x00\x00WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little")
    header += (1).to_bytes(2, "little") + (44100).to_bytes(4, "little") + (88200).to_bytes(4, "little")
    assert wav_header_rate(header) == (44100, None)


def test_spectral_print_needs_a_stricter_match_than_the_speaker_vector():
    speakers = Speakers(0.91)
    first = np.zeros(8, dtype=np.float32)
    first[0] = 1.0
    near = np.array([0.92, 0.39191836, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    assert speakers.identify(first) == 0
    # 0.92: close enough for the diarizer's vector, not for a plain spectrum (prints adapt, so
    # the stricter check starts from a fresh cluster set).
    assert speakers.identify(near) == 0
    strict = Speakers(0.91)
    assert strict.identify(first, match=SPECTRAL_MATCH) == 0
    assert strict.identify(near, match=SPECTRAL_MATCH) == 1


def test_prints_of_different_kinds_are_never_compared():
    """A diarizer vector (512 numbers) and a spectrum (400) describe the same speakers."""
    speakers = Speakers(0.91)
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0
    spectrum = np.zeros(400, dtype=np.float32)
    spectrum[0] = 1.0
    first = speakers.identify(vector)
    speakers.remember(first, spectrum)
    assert speakers.identify(spectrum, match=SPECTRAL_MATCH) == first
    # A vector unlike the first speaker's is a new speaker, whatever the spectra say.
    assert speakers.identify(np.roll(vector, 1)) == first + 1
    # Mostly the first speaker's spectrum with a little of another: scored against spectra only,
    # so the vector of the second speaker never takes part and the score stays below the limit.
    other = spectrum + 0.5 * np.roll(spectrum, 1)
    assert speakers.identify(other, match=SPECTRAL_MATCH) == first + 2
    assert 0.8 < speakers.last_score < SPECTRAL_MATCH


def test_no_more_speakers_than_the_limit():
    """Once the list is full an unknown voice goes to the closest speaker, without a new label."""
    speakers = Speakers(0.95, max_speakers=2)
    voices = []
    for axis in range(6):
        voice = np.zeros(8, dtype=np.float32)
        voice[axis] = 1.0
        voices.append(voice)
    assert [speakers.identify(voice) for voice in voices[:2]] == [0, 1]
    # An unknown voice: closest to the second speaker (half of it, 0.71), and not blended in.
    unknown = voices[1] + voices[3]
    speakers.last_score = 0.0
    assert speakers.identify(unknown) == 1 and speakers.last_was_forced
    assert 0.6 < speakers.last_score < 0.8 and len(speakers.prints) == 2
    assert speakers.prints[1][0].tolist() == voices[1].tolist()
    # A clear match is still matched as usual.
    assert speakers.identify(voices[0]) == 0 and not speakers.last_was_forced


def test_voice_print_ignores_loudness():
    pcm = (np.sin(np.arange(16000) * 0.03) * 3000).astype(np.float32)
    a, b = voice_print(pcm), voice_print(pcm * 0.3)
    assert float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) > 0.99


def _fake_tts(monkeypatch, chunks, fail=None):
    """A TTS whose /api/v2/tts answers ``chunks`` (after the 44-byte WAV header) or raises ``fail``."""
    import httpx

    tts = TTS(lambda key, default=None: {"tts.api": "stream", "tts.voice_id": "9"}.get(key, default))
    # The 44-byte WAV header the server sends: RIFF/WAVE, fmt (16 bytes), data.
    header = (b"RIFF" + bytes(4) + b"WAVEfmt " + (16).to_bytes(4, "little")
              + bytes([1, 0, 1, 0]) + (32000).to_bytes(4, "little") + (88200).to_bytes(4, "little")
              + bytes([2, 0, 16, 0]) + b"data" + bytes(4))
    assert len(header) == 44

    class Stream:
        status_code = 200

        def __init__(self, content):
            self.content = content

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def aread(self):
            return b""

        async def aiter_bytes(self):
            for piece in self.content:
                await asyncio.sleep(0)
                yield piece

    class Client:
        async def get(self, url, **kwargs):
            if fail:
                raise fail
            return httpx.Response(200, request=httpx.Request("GET", url),
                                  json={"ref_audio": {"path": "a.wav"}, "model": {"gpt_weights": "g"}})

        # httpx's stream() is a plain method returning an async context manager.
        def stream(self, method, url, **kwargs):
            if fail:
                raise fail
            return Stream([header] + chunks)

    tts._client = Client()
    return tts


def test_stream_speak_plays_every_piece_and_reports_first_sound(monkeypatch):
    played = []
    monkeypatch.setattr(TTS, "_open_stream", lambda self, instance: played.append("open") or _Stream(played))
    monkeypatch.setattr("pyaudio.PyAudio", lambda: _Instance(), raising=False)
    tts = _fake_tts(monkeypatch, [sine(32000, 0.2), sine(32000, 0.2)])
    assert asyncio.run(asyncio.wait_for(tts.speak("你好呀"), 5)) is True
    assert tts.first_audio_seconds is not None and tts.first_audio_seconds < 5
    # 0.2 s at 32 kHz resampled to the device rate, four bytes per sample, two pieces.
    expected = 2 * 4 * round(6400 * tts.stream_rate / 32000)
    assert played[0] == "open" and abs(sum(played[1:]) - expected) < 16


def test_stream_speak_falls_back_when_nothing_streams(monkeypatch):
    import httpx

    fallback = []
    tts = _fake_tts(monkeypatch, [], fail=httpx.ConnectError("old server"))
    monkeypatch.setattr(TTS, "_speak_batch",
                        lambda self, text, started=0.0: fallback.append(text) or asyncio.sleep(0, result=True))
    assert asyncio.run(asyncio.wait_for(tts.speak("你好呀"), 5)) is True
    assert fallback == ["你好呀"] and tts._stream_retry_at > time.monotonic()


class _Stream:
    def __init__(self, played):
        self.played = played

    def write(self, pcm):
        self.played.append(len(pcm))

    def stop_stream(self):
        pass

    def close(self):
        pass


class _Instance:
    def terminate(self):
        pass
