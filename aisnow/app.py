"""Wiring: build every subsystem, run the main loop, shut down in a safe order.

Startup: OSC -> memory -> avatar catalog -> TTS -> ASR worker -> capture ->
brain loops -> panel. Shutdown always releases the input axes first
(``zero_all``), then stops speech, capture and the worker.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from .asr_client import AsrClient, Transcript
from .avatar import Catalog, newest_avatar_id, worn_avatar_id
from .brain import MODES, Brain
from .capture import GameCapture
from .config import Config
from .llm import LLM
from .memory import Memory
from .osc import OSC, Actions, register_default_actions
from .panel import Panel
from .tts import TTS
from .vad import VadSegmenter
from .vision import Eyes

logger = logging.getLogger(__name__)


class App:
    def __init__(self, config: Config):
        self.config = config
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.stop_event = asyncio.Event()
        self.osc = OSC(str(config.get("osc.host") or "127.0.0.1"), int(config.get("osc.port") or 9000),
                       int(config.get("osc.recv_port") or 0), self._on_avatar_change)
        self.actions = Actions(self.osc, int(config.get("osc.turn_sign") or 1),
                               float(config.get("osc.turn_seconds_per_90") or 0.25),
                               int(config.get("osc.pitch_sign") or 1),
                               float(config.get("osc.pitch_seconds") or 0.4))
        self.actions.configure_stock(config.get("osc.stock_emotes") or {},
                                     float(config.get("osc.stock_emote_seconds") or 4.0),
                                     float(config.get("osc.dance_seconds") or 10.0))
        self.actions.dance_require_request = bool(config.get("osc.dance_require_request", True))
        register_default_actions(self.actions)
        self.llm = LLM(config)
        self.memory = Memory(config.path_of("memory.dir"), int(config.get("memory.auto_summarize_chars") or 0),
                             int(config.get("memory.keep_recent_turns") or 4),
                             int(config.get("memory.summary_max_chars") or 200))
        self.catalog = Catalog(config.path_of("osc.avatar_catalog"))
        self.tts = TTS(config.get)
        self.eyes = Eyes(config)
        self.asr: Optional[AsrClient] = None
        self.capture: Optional[GameCapture] = None
        self.brain = Brain(self)
        self.panel = Panel(str(config.get("panel.host") or "127.0.0.1"),
                           int(config.get("panel.port") or 8790), self.handle_panel,
                           frame=lambda: self.eyes.overlay)
        self._tasks: list = []
        self._vad = VadSegmenter(self._utterance,
                                 float(config.get("capture.vad_threshold") or 0.012),
                                 int(config.get("capture.silence_ms") or 500),
                                 int(config.get("capture.min_speech_ms") or 300),
                                 int(config.get("capture.max_utterance_ms") or 25000),
                                 int(config.get("capture.preroll_ms") or 300))

    # -- avatar ------------------------------------------------------------

    def _on_avatar_change(self, avatar_id: str) -> None:
        asyncio.run_coroutine_threadsafe(self._load_catalog(avatar_id), self.loop)

    async def _load_catalog(self, avatar_id: str) -> None:
        # Avatar-specific expressions are switched off. VRChat only exposes parameter names
        # (Facial Ex, VRCEmote, ...), never which value of a parameter is which entry of the
        # avatar's menu (R key), so no single expression can be named or chosen. The
        # classification is kept here for when the game offers that mapping.
        #
        # async def classify(names: str) -> str:
        #     return await self.llm.converse(CATALOG_SYSTEM, [{"role": "user", "content": names}])
        #
        # emotes = await self.catalog.resolve(avatar_id, classify)
        # self.actions.set_catalog(emotes)
        # logger.info("catalog: %d avatar emote(s) for %s (%s)", len(emotes), self.catalog.avatar_name or avatar_id,
        #             ", ".join(e["name"] for e in emotes) or "stock gestures only")
        logger.info("catalog: avatar expressions are switched off (avatar %s), see README", avatar_id)

    async def load_avatar(self) -> None:
        avatar_id = (str(self.config.get("osc.avatar_id") or "").strip()
                     or worn_avatar_id(str(self.config.get("osc.log_dir") or ""))
                     or newest_avatar_id() or "")
        if not avatar_id:
            logger.warning("catalog: no avatar parameter dump found; only stock gestures are available")
            return
        await self._load_catalog(avatar_id)

    # -- audio in ----------------------------------------------------------

    def _utterance(self, utterance) -> None:
        if self.asr is not None:
            self.asr.submit(utterance.pcm, utterance.gap, utterance.started)

    def _on_transcript(self, line: Transcript) -> None:
        self.loop.create_task(self.brain.on_transcript(line))

    def start_audio(self) -> None:
        self.asr = AsrClient(self.config, self._on_transcript, self.loop)
        try:
            self.asr.start()
        except OSError as exc:
            logger.error("asr: cannot start worker: %s", exc)
            self.asr.error = str(exc)
            self.asr = None
        self.capture = GameCapture(self._vad.feed, str(self.config.get("capture.process") or "VRChat.exe"),
                                   str(self.config.get("capture.window_title") or "VRChat"),
                                   poll_seconds=1.0)
        self.capture.start()

    # -- panel -------------------------------------------------------------

    def handle_panel(self, method: str, path: str, payload: Any) -> Dict[str, Any]:
        try:
            return self._panel(method, path, payload)
        except Exception as exc:
            logger.exception("panel request failed: %s", path)
            return {"ok": False, "error": str(exc)}

    def _panel(self, method: str, path: str, payload: Any) -> Dict[str, Any]:
        if method == "GET" and path == "config":
            masked = self.config.masked()
            masked["llm"]["api_key_set"] = bool(self.config.get("llm.api_key"))
            return masked
        if method == "POST" and path == "config":
            changed = self.config.apply(payload or {})
            if changed:
                self.config.save()
                self._after_config_change(changed)
            return {"ok": True, "changed": changed}
        if method == "POST" and path == "memory/clear":
            self.memory.clear()
            return {"ok": True}
        if method == "POST" and path == "memory/summarize":
            future = asyncio.run_coroutine_threadsafe(self.brain.summarize_memory(), self.loop)
            return {"ok": True, "summary": future.result(timeout=90)}
        if method == "POST" and path == "mode":
            mode = str(payload.get("mode") or "")
            if mode not in MODES:
                return {"ok": False, "error": f"unknown mode {mode!r}"}
            self.loop.call_soon_threadsafe(self.brain.set_mode, mode)
            return {"ok": True}
        if method == "POST" and path == "test/llm":
            future = asyncio.run_coroutine_threadsafe(self.llm.converse("你是测试助手。", [
                {"role": "user", "content": "只回复两个字：正常"}]), self.loop)
            started = time.monotonic()
            reply = future.result(timeout=60)
            return {"ok": True, "reply": reply[:60], "seconds": round(time.monotonic() - started, 1)}
        if method == "GET" and path == "status":
            status = self.brain.status()
            status.update({
                "asr": "就绪" if self.asr and self.asr.ready.is_set() and not self.asr.error else
                       ((self.asr.error or "启动中") if self.asr else "未启动"),
                "capture": self.capture.status if self.capture else "未启动",
                "vision": self.eyes.status(),
                "emotes": "、".join(self.actions.emote_names()) or "无",
                "memory": self.memory.stats(),
            })
            return status
        return {"ok": False, "error": "unknown endpoint"}

    def _after_config_change(self, changed: list) -> None:
        if any(key.startswith("osc.") for key in changed):
            self.actions.configure_stock(self.config.get("osc.stock_emotes") or {},
                                         float(self.config.get("osc.stock_emote_seconds") or 4.0),
                                         float(self.config.get("osc.dance_seconds") or 10.0))
        if "memory.auto_summarize_chars" in changed:
            self.memory.auto_summarize_chars = int(self.config.get("memory.auto_summarize_chars") or 0)
        if "modes.default" in changed:
            self.brain.set_mode(str(self.config.get("modes.default")))
        self.brain.note("设置已更新：" + "、".join(changed))

    # -- lifecycle ---------------------------------------------------------

    async def run(self) -> None:
        self.memory.load()
        self.osc.start_receiver()
        self.panel.start()
        self._tasks = [self.loop.create_task(self.brain.converse_loop()),
                       self.loop.create_task(self.brain.mode_loop()),
                       self.loop.create_task(self.eyes.run())]
        self._tasks.append(self.loop.create_task(self.load_avatar()))
        self.start_audio()
        if self.asr is not None:
            self._tasks.append(self.loop.create_task(self._report_asr_ready()))
        else:
            self.brain.hearing.set()
        self._tasks.append(self.loop.create_task(self._allow_moving()))
        logger.info("AISnowVRC running - panel http://%s:%d - Ctrl+C to stop",
                    self.config.get("panel.host"), int(self.config.get("panel.port") or 8790))
        await self.stop_event.wait()

    async def _report_asr_ready(self) -> None:
        timeout = float(self.config.get("asr.startup_timeout") or 180)
        try:
            await asyncio.wait_for(self.asr.ready.wait(), timeout)
        except asyncio.TimeoutError:
            self.asr.error = f"worker not ready after {timeout:.0f}s"
            self.brain.note("语音识别启动超时")
            self.brain.hearing.set()
            return
        if self.asr.error:
            self.brain.note(f"语音识别不可用：{self.asr.error}")
        else:
            self.brain.note("语音识别就绪" + ("（含说话人区分）" if self.asr.diarization else ""))
        self.brain.hearing.set()

    async def _allow_moving(self) -> None:
        """Moving waits until she can hear; after ``modes.hearing_wait_seconds`` it goes ahead anyway."""
        limit = float(self.config.get("modes.hearing_wait_seconds") or 60)
        if self.brain.hearing.is_set():
            return
        self.brain.note("等待语音识别就绪后再走动")
        try:
            await asyncio.wait_for(self.brain.hearing.wait(), limit)
        except asyncio.TimeoutError:
            self.brain.note(f"语音识别 {limit:.0f} 秒内未就绪，照常走动")

    async def shutdown(self) -> None:
        logger.info("shutting down: releasing inputs first")
        self.brain.running = False
        try:
            self.osc.zero_all()
            await self.actions.shutdown()
        except Exception as exc:
            logger.warning("shutdown: osc cleanup: %s", exc)
        self.tts.interrupt()
        await self.eyes.stop()
        await self.brain.rss.close()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.capture is not None:
            self.capture.stop()
        if self.asr is not None:
            self.asr.stop()
        self.panel.stop()
        await self.tts.close()
        await self.llm.close()
        self.osc.stop()


def run(config: Config) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    # Every TTS poll and model call would otherwise get its own INFO line.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not str(config.get("llm.api_key") or "").strip():
        logging.getLogger(__name__).warning("llm.api_key is empty: set it in the panel before talking")
    app = App(config)
    try:
        app.loop.run_until_complete(app.run())
    except KeyboardInterrupt:
        pass
    finally:
        app.loop.run_until_complete(app.shutdown())
        app.loop.close()
    return 0
