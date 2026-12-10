"""ASR worker: runs in a separate interpreter that has torch + qwen_asr (+ NeMo).

Protocol: one JSON request line on stdin -> one JSON response line on stdout.

    -> {"id": 7, "pcm": "<base64 int16 mono 16 kHz>", "gap": 1.5}
    <- {"id": 7, "text": "...", "speakers": [[0, 0.0, 1.2], [1, 1.3, 2.0]]}

``gap`` is the silence before the utterance; it keeps the streaming diarizer's
timeline aligned with real time. ``speakers`` lists ``[label, start, end]``
ranges inside the utterance.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import traceback

import numpy as np

RATE = 16000
# Both pipes carry UTF-8: the parent decodes them that way, and a Windows error message in it
# would otherwise arrive as the console code page (GBK) and show up as mojibake.
for _stream in (sys.stdout, sys.stderr):
    _stream.reconfigure(encoding="utf-8", errors="replace")
# Library chatter (NeMo, torch) goes to stderr; stdout carries protocol lines only.
_OUTPUT = sys.stdout
sys.stdout = sys.stderr
_LANGUAGE_ALIASES = {"zh": "Chinese", "cmn": "Chinese", "en": "English", "yue": "Cantonese", "ja": "Japanese",
                     "ko": "Korean", "auto": "", "": ""}


def _restore_without_cleanup_race(load):
    """NeMo unpacks a .nemo into a TemporaryDirectory and deletes it afterwards; on
    Windows that deletion can raise WinError 145 ("directory not empty") although the
    model was read fine. Tolerate a failed cleanup of that scratch directory."""
    import tempfile

    original = tempfile.TemporaryDirectory

    class TolerantTemporaryDirectory(original):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("ignore_cleanup_errors", True)
            super().__init__(*args, **kwargs)

    tempfile.TemporaryDirectory = TolerantTemporaryDirectory
    try:
        return load()
    finally:
        tempfile.TemporaryDirectory = original


def _emit(payload: dict) -> None:
    # ASCII escapes only: a piped stdout on Windows uses the ANSI code page (GBK here), and the
    # parent reads UTF-8, so raw Chinese text would arrive as mojibake.
    _OUTPUT.write(json.dumps(payload, ensure_ascii=True) + "\n")
    _OUTPUT.flush()


class Sortformer:
    """Streaming speaker diarization over one continuous session.

    Besides the speaker turns it keeps ``embedding``: the diarizer's own speaker vector of
    whoever talked most in the last utterance. Across utterances that vector separates voices
    better than a plain spectrum does, so it is sent along with every answer.
    """

    #: FIFO frames (about 8 s) averaged into one speaker vector.
    EMBEDDING_FRAMES = 94

    def __init__(self, model_path: str, max_speakers: int = 4):
        from whisperlivekit.diarization.sortformer_backend import SortformerDiarization, \
            SortformerDiarizationOnline

        self.shared = _restore_without_cleanup_race(
            lambda: SortformerDiarization(model_path=model_path or None))
        self.online = SortformerDiarizationOnline(self.shared, sample_rate=RATE, max_speakers=max_speakers)

    async def process(self, pcm: np.ndarray, gap: float) -> list:
        self.online.insert_silence(float(gap))
        segments = []
        step = RATE // 10
        for offset in range(0, len(pcm), step):
            self.online.insert_audio_chunk(pcm[offset:offset + step])
            segments.extend(await self.online.diarize())
        return [[int(s.speaker), float(s.start), float(s.end)] for s in segments]

    def embedding(self, segments: list) -> list:
        """Speaker vector of the channel that talked longest in ``segments`` (empty list if none)."""
        if not segments:
            return []
        import torch

        totals: dict = {}
        for label, start, end in segments:
            totals[label] = totals.get(label, 0.0) + max(0.0, end - start)
        channel = max(totals, key=totals.get)
        state = self.online.streaming_state
        # The backend keeps the FIFO at its full length (oldest frames roll out) and does not
        # maintain its *_lengths fields, so the tensor's own size is the only reliable count.
        try:
            length = int(state.fifo.shape[1])
        except (TypeError, ValueError, IndexError, AttributeError):
            return []
        # The newest frames. A short line after another speaker is partly described by that
        # speaker, but on synthesized voices this window merged far fewer voices than a window
        # cut to the utterance did.
        count = min(self.EMBEDDING_FRAMES, length)
        vectors = state.fifo[0, length - count:length].float()
        weights = state.fifo_preds[0, length - count:length, channel].float()
        total = (vectors * weights[:, None]).sum(0)
        if float(weights.sum()) < 1e-6:
            return []
        vector = (total / weights.sum()).cpu().numpy().astype(np.float32)
        return (vector / (np.linalg.norm(vector) or 1.0)).tolist()


async def amain() -> int:
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    import torch
    from qwen_asr import Qwen3ASRModel

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        str(options.get("dtype") or "bfloat16").lower(), torch.bfloat16)
    language = _LANGUAGE_ALIASES.get(str(options.get("language") or "Chinese").lower(),
                                     str(options.get("language") or "Chinese"))
    model = Qwen3ASRModel.from_pretrained(options["model_path"], dtype=dtype,
                                          device_map=options.get("device") or "cuda:0")
    diarizer = None
    if options.get("diarization", True) and options.get("sortformer_path"):
        try:
            diarizer = Sortformer(options["sortformer_path"], int(options.get("max_speakers") or 4))
        except Exception as exc:
            print(f"diarization disabled: {exc}", file=sys.stderr, flush=True)
    # One silent decode so CUDA kernels are compiled before the first real speech.
    model.transcribe((np.zeros(int(0.3 * RATE), dtype=np.float32), RATE), context="", language=language)
    _emit({"type": "ready", "diarization": diarizer is not None})

    request: dict = {}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = {}
        try:
            request = json.loads(line)
            pcm = np.frombuffer(base64.b64decode(request["pcm"]), dtype=np.int16).astype(np.float32) / 32768.0
            # Text and speakers do not depend on each other: recognize in a thread while the
            # diarizer runs, so the answer is ready when the slower of the two finishes.
            text_task = asyncio.ensure_future(asyncio.to_thread(
                model.transcribe, (pcm, RATE), context="", language=language))
            speakers, embedding = [], []
            if diarizer:
                speakers = await diarizer.process(pcm, float(request.get("gap") or 0.0))
                embedding = diarizer.embedding(speakers)
            results = await text_task
            text = str(getattr(results[0], "text", "") or "") if results else ""
            _emit({"id": request.get("id"), "text": text.strip(), "speakers": speakers,
                   "embedding": embedding})
        except Exception as exc:
            print(traceback.format_exc(), file=sys.stderr, flush=True)
            _emit({"id": request.get("id"), "error": str(exc)})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(amain()))
    except BaseException as exc:
        # BaseException: a library that calls sys.exit() while loading must still report why.
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        _emit({"type": "fatal", "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(1)
