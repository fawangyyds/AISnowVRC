"""Conversation + behaviour: wake word, dialogue turn and the two moving modes.

Modes (switched by voice, the panel or ``modes.default``):

* ``follow`` – find the owner by the name tag above a detected player, walk up
  to them and stay near them. Where the owner is comes from the local detector
  (``vision.Eyes``), about ten pictures a second; no language model looks at
  the game.
* ``socialize`` – pick the nearest player, walk up, introduce herself, then
  face them while chatting; move on after a long silence. She never cuts into
  a lively conversation (judged from what is being said around her).
* ``idle`` – stand still.

Every player line must contain the wake word to be answered; lines without it
are only kept as background context.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from .asr_client import Transcript
from .detector import Scene
from .llm import build_system_prompt, parse_reply, redact, wrap_memory, wrap_player
from .osc import Actions
from .rss import INSTRUCTION, NUDGE, RSS
from .tts import TTS
from .vision import Eyes, control_step

logger = logging.getLogger(__name__)

MODES = ("follow", "socialize", "idle")
_MODE_ACK = {
    "follow": "好，我跟着你。",
    "socialize": "好，那我自己去逛逛，找人聊聊。",
    "idle": "好，我先待着不动。",
}
# Checked in order; the negative patterns come first so "别跟着我" is not read as "跟随".
_MODE_PATTERNS = (
    (re.compile(r"(别|不要|不用|别再|停止|关闭)[^。]{0,6}(跟|搭讪|社交|找人)"), "idle"),
    (re.compile(r"(待机|休息|别动|停下|停一下|停止|关闭|退出)"), "idle"),
    (re.compile(r"(跟随|跟着|跟紧|跟我)"), "follow"),
    (re.compile(r"(搭讪|社交|找人|聊天|自己.{0,3}(玩|逛|聊))"), "socialize"),
)
_PUNCT = re.compile(r"[\s，。！？、,.!?~～…·\"'“”‘’]")


def normalize(text: str) -> str:
    return _PUNCT.sub("", text or "").lower()


def contains_wake(text: str, words: List[str]) -> bool:
    probe = normalize(text)
    return any(normalize(str(word)) in probe for word in words or [] if str(word).strip())


def parse_mode_command(text: str) -> Optional[str]:
    probe = normalize(text)
    for pattern, mode in _MODE_PATTERNS:
        if pattern.search(probe):
            return mode
    return None


def core_name(owner: str) -> str:
    """Owner name without decoration: '°ʚ法王ɞ°' -> '法王'."""
    core = "".join(ch for ch in owner if ch.isascii() and ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
    return core or owner


class Brain:
    def __init__(self, app):
        self.app = app
        self.cfg = app.config
        self.llm = app.llm
        self.actions: Actions = app.actions
        self.tts: TTS = app.tts
        self.memory = app.memory
        self.eyes: Eyes = app.eyes
        self.rss = RSS(self.cfg)
        #: Set once speech recognition is ready (or given up on); moving waits for it.
        self.hearing = asyncio.Event()
        self.running = True
        self.mode: str = str(self.cfg.get("modes.default") or "follow")
        if self.mode not in MODES:
            self.mode = "follow"
        self.social_state = "search"
        self.tracking = False
        self._approach_started = 0.0
        self._chat_started = 0.0
        self._cooldown_until = 0.0
        self._lost = 0
        self._arrived_streak = 0
        self._target_id = 0
        self._last_partner_id = 0
        self._arrived = False
        self._last_note = 0.0
        self.background: Deque[Tuple[float, str, str]] = deque(maxlen=12)
        self._pending: Deque[Tuple[str, str, float, float]] = deque()
        self._new_line = asyncio.Event()
        self._conversing = False
        self._side_tasks: set = set()
        self.owner_speaker: Optional[int] = None
        self.log: Deque[str] = deque(maxlen=40)
        self.last_reply = ""

    # -- helpers -----------------------------------------------------------

    @property
    def busy(self) -> bool:
        """True while she is thinking or talking (movement waits for that)."""
        return self._conversing or any(not task.done() for task in self._side_tasks)

    def note(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log.appendleft(f"{stamp} {message}")
        logger.info("%s", message)

    def set_mode(self, mode: str, announce: bool = False) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        changed = mode != self.mode
        self.mode = mode
        self.social_state = "search"
        self.tracking = False
        self._pending.clear()
        self.actions.cancel_motion()
        self.note(f"mode -> {mode}")
        if announce and changed:
            self.say(_MODE_ACK[mode])

    def say(self, text: str) -> None:
        """Speak a fixed line (acks, the introduction) outside the dialogue turn."""
        task = asyncio.get_running_loop().create_task(self._side_speak(text))
        self._side_tasks.add(task)
        task.add_done_callback(self._side_tasks.discard)

    async def _side_speak(self, text: str) -> None:
        self.actions.cancel_motion()
        try:
            await self.tts.speak(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("speak %r failed: %s", text, exc)

    def _room_is_busy(self) -> bool:
        """Lively conversation nearby: enough utterances from several speakers lately."""
        window = float(self.cfg.get("modes.socialize.busy_window_seconds") or 12)
        need = int(self.cfg.get("modes.socialize.busy_utterances") or 3)
        now = time.time()
        recent = [(speaker, text) for stamp, speaker, text in self.background if now - stamp <= window]
        return len(recent) >= need and len({speaker for speaker, _ in recent}) >= 2

    # -- hearing -----------------------------------------------------------

    async def on_transcript(self, line: Transcript) -> None:
        text = (line.text or "").strip()
        if not text or self.tts.echo.is_echo(text):
            return
        self.background.append((time.time(), line.speaker, text))
        self.note(f"{line.speaker}: {text}")
        wake_words = list(self.cfg.get("wake.words") or [])
        addressed = contains_wake(text, wake_words)
        core = core_name(str(self.cfg.get("persona.owner") or ""))
        if core and core in text and addressed:
            self.owner_speaker = line.speaker_id
        mode = parse_mode_command(text) if addressed else None
        if mode:
            owner_only = bool(self.cfg.get("modes.owner_only_commands"))
            if not owner_only or self.owner_speaker in (None, line.speaker_id):
                self.set_mode(mode, announce=True)
                return
        if not addressed:
            return
        self._pending.append((line.speaker, text, time.time(), float(line.asr_seconds or 0.0)))
        self._new_line.set()
        if self._conversing:
            # Barge-in: a new line addressed to her cuts off what she is saying.
            self.tts.interrupt()

    # -- talking -----------------------------------------------------------

    def _history(self) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if self.memory.summary:
            messages.append({"role": "user", "content": wrap_memory(self.memory.summary)})
        for entry in self.memory.recent(int(self.cfg.get("memory.history_messages") or 16)):
            messages.append({"role": "user", "content": wrap_player(str(entry.get("speaker", "")),
                                                                   str(entry.get("user", "")))})
            messages.append({"role": "assistant", "content": str(entry.get("reply", ""))})
        return messages

    async def converse_loop(self) -> None:
        while self.running:
            try:
                await self._new_line.wait()
                self._new_line.clear()
                lines = [item for item in self._pending if time.time() - item[2] < 12]
                self._pending.clear()
                if lines:
                    self._conversing = True
                    try:
                        await self._turn(lines)
                    finally:
                        self._conversing = False
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("conversation turn crashed")
                self._conversing = False
                await asyncio.sleep(0.5)

    async def _turn(self, lines: List[Tuple]) -> None:
        self.actions.cancel_motion()
        user_text = "\n".join(str(item[1]) for item in lines)
        line_asr = [float(item[3] if len(item) > 3 else 0.0) for item in lines] or [0.0]
        current = "\n".join(wrap_player(str(item[0]), str(item[1])) for item in lines)
        system = build_system_prompt(self.cfg, self.actions)
        started = time.monotonic()
        try:
            # First answer; when it asks for a resource (time, weather, ...) the answer is fetched
            # locally and sent back, and the model answers again with the facts.
            tools = self.rss.schemas()
            if tools:
                system += "\n\n" + INSTRUCTION
            messages = self._history() + [{"role": "user", "content": current}]
            raw, calls = await self.llm.chat(system, messages, tools=tools)
            if tools and not calls and raw.strip() and self.rss.wanted(user_text):
                # It answered "let me check" without calling anything: ask once more, firmly.
                messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": NUDGE}]
                raw, calls = await self.llm.chat(system, messages, tools=tools)
            for _round in range(2):
                if not calls:
                    break
                self.note("查询资源：" + "、".join(str(c.get("function", {}).get("name")) for c in calls[:3]))
                messages.append({"role": "assistant", "content": raw, "tool_calls": calls[:3]})
                for call in calls[:3]:
                    function = call.get("function", {})
                    answer = await self.rss.call(function.get("name"), function.get("arguments"))
                    messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": answer})
                raw, calls = await self.llm.chat(system, messages)
        except Exception as exc:
            logger.error("llm call failed: %s", exc)
            self.note(f"大模型调用失败: {exc}")
            return
        reply = parse_reply(raw)
        text = redact(reply.text, str(self.cfg.get("llm.api_key") or ""))
        self.note(f"雪儿: {text or '(空回复)'} [{time.monotonic() - started:.1f}s] "
                  f"emote={reply.emote_name or '-'} action={reply.action}")
        self.last_reply = text
        await self.actions.run(reply, user_text)
        label = "/".join(sorted({str(item[0]) for item in lines}))
        if raw.strip():
            self.memory.add(label, user_text, raw.strip())
        if text:
            await self.tts.speak(text)
        # Where the time went: speech end -> transcript -> model answer -> first sound.
        timing = [f"识别 {max(line_asr):.1f}s", f"大模型 {time.monotonic() - started:.1f}s"]
        first = getattr(self.tts, "first_audio_seconds", None)
        if first is not None:
            timing.append(f"首音 {first:.1f}s")
        self.log.appendleft(time.strftime("%H:%M:%S") + " " + "，".join(timing))
        logger.info("timing: %s", "，".join(timing))
        threshold = int(self.cfg.get("memory.auto_summarize_chars") or 0)
        if threshold and self.memory.needs_auto_summary():
            try:
                await self.memory.summarize(self._summarize_chat,
                                            int(self.cfg.get("memory.keep_recent_turns") or 4))
            except Exception as exc:
                logger.warning("auto summary failed: %s", exc)

    async def _summarize_chat(self, system: str, user: str) -> str:
        return await self.llm.converse(system, [{"role": "user", "content": user}])

    async def summarize_memory(self) -> str:
        self._conversing = True
        try:
            return await self.memory.summarize(self._summarize_chat, 0)
        finally:
            self._conversing = False

    # -- moving ------------------------------------------------------------
    #
    # Every step is one short movement order computed from the newest tracked box
    # (vision.control_step); the next picture, about 0.1 s later, corrects it.

    async def mode_loop(self) -> None:
        while self.running:
            try:
                if (self.busy or self.mode == "idle" or not self.eyes.ready or not self.eyes.seeing
                        or not self.hearing.is_set()):
                    await asyncio.sleep(0.3)
                    continue
                if self.mode == "follow":
                    await self._follow_step()
                else:
                    await self._socialize_step()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("mode loop step failed: %s", exc)
                await asyncio.sleep(1.0)
        self.actions.cancel_motion()

    def _turn_rate(self) -> float:
        return float(self.cfg.get("osc.turn_seconds_per_90") or 0.25)

    async def _scan(self) -> None:
        """Look around for somebody: a small turn, then a pause.

        Turning further or without pausing spins faster than the detector can
confirm a player (it needs several consecutive frames), so the room is never
        seen sharply and nobody is found.
        """
        settings = self.cfg.get("modes.follow") or {}
        degrees = float(settings.get("scan_degrees") or 30)
        await self.actions.move(look=0.5, seconds=degrees / 90.0 * self._turn_rate() / 0.5)
        await asyncio.sleep(float(settings.get("scan_pause_seconds") or 0.5))

    async def _follow_step(self) -> None:
        settings = self.cfg.get("modes.follow") or {}
        core = core_name(str(self.cfg.get("persona.owner") or ""))
        target = self.eyes.find(core)
        if target is None:
            if self.tracking:
                self.note("跟随：看不到主人，原地找")
            self.tracking = False
            await self._scan()
            return
        if not self.tracking:
            self.note(f"跟随：找到主人（{target.name}）")
        self.tracking = True
        view = self.eyes.view(target)
        await self._apply(control_step(view["angle"], view["height"], settings, self._turn_rate()), "跟随")

    async def _socialize_step(self) -> None:
        settings = self.cfg.get("modes.socialize") or {}
        now = time.monotonic()
        if self.social_state == "cooldown":
            if now >= self._cooldown_until:
                self.social_state = "search"
            else:
                await asyncio.sleep(0.3)
                return
        if self.social_state == "chat":
            # Face the partner while talking; leave after a long silence.
            quiet = time.time() - (self.background[-1][0] if self.background else self._chat_started)
            if quiet >= float(settings.get("end_silence_seconds") or 40):
                self._back_to_search("搭讪：聊天结束，去找下一位")
                self._cooldown_until = time.monotonic() + float(settings.get("cooldown_seconds") or 12)
                self.social_state = "cooldown"
            else:
                target = self.eyes.get(self._target_id)
                if target is not None:
                    view = self.eyes.view(target)
                    align = float((self.cfg.get("modes.follow") or {}).get("align_degrees") or 15)
                    if abs(view["angle"]) > align:
                        await self.actions.move(look=1.0 if view["angle"] > 0 else -1.0, seconds=0.1)
            await asyncio.sleep(0.1)
            return
        if self._room_is_busy():
            if self.social_state == "approach":
                self._back_to_search("搭讪：旁边聊得正欢，不打扰")
            else:
                # Not approaching anybody, but keep looking around instead of standing frozen.
                await self._scan()
            return
        if self.social_state == "search":
            others = [t for t in self.eyes.candidates() if t.id != self._last_partner_id]
            found = others or self.eyes.candidates()
            if not found:
                await self._scan()
                return
            self._target_id = found[0].id
            self.social_state = "approach"
            self._approach_started = now
            self._lost = 0
            self._arrived_streak = 0
            self._arrived = False
            name = f"（{found[0].name}）" if found[0].name else ""
            self.note(f"搭讪：发现目标{name}，走过去")
        if now - self._approach_started > float(settings.get("approach_timeout") or 30):
            self._back_to_search("搭讪：走太久，换一个目标")
            return
        target = self.eyes.get(self._target_id)
        if target is None:
            # The tracker keeps an unseen target for a few frames; wait for it to come back.
            self._lost += 1
            if self._lost > Scene.MIN_HITS * 2:
                self._back_to_search("搭讪：目标走丢了")
            return
        view = self.eyes.view(target)
        step = control_step(view["angle"], view["height"], self.cfg.get("modes.follow") or {}, self._turn_rate())
        # One "arrived" picture is not enough (a passing box, a stumble): the next must agree.
        self._arrived_streak = self._arrived_streak + 1 if step["arrived"] else 0
        if self._arrived_streak >= 2:
            self.actions.cancel_motion()
            self._arrived = True
            self.social_state = "chat"
            self._chat_started = time.time()
            self.background.clear()
            self.note("搭讪：到了，自我介绍")
            self.say(str(self.cfg.get("persona.intro") or ""))
            return
        await self._apply(step, "搭讪")

    def _back_to_search(self, message: str) -> None:
        self.note(message)
        self.actions.cancel_motion()
        self._arrived = False
        self._last_partner_id = self._target_id
        self.social_state = "search"

    async def _apply(self, step: Dict[str, Any], label: str) -> None:
        """Send one movement order and log what is happening, at most every two seconds."""
        if step["arrived"]:
            if not self._arrived:
                self.actions.cancel_motion()
                self._arrived = True
                self.note(f"{label}：到了，站定")
            return
        self._arrived = False
        look, forward, seconds = float(step["look"]), float(step["forward"]), float(step["seconds"])
        if seconds > 0:
            await self.actions.move(look=look, forward=forward, seconds=seconds, run=bool(step["run"]))
        now = time.monotonic()
        if now - self._last_note >= 2.0:
            self._last_note = now
            done = []
            if forward:
                done.append("跑" if step["run"] else "走")
            if look > 0.05:
                done.append(f"向右修正{look:.2f}")
            elif look < -0.05:
                done.append(f"向左修正{-look:.2f}")
            self.note(f"{label}：{'、'.join(done) or '转向目标'}")

    def status(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "social_state": self.social_state,
            "tracking": self.tracking,
            "busy": self.busy,
            "speaking": self.tts.speaking,
            "hearing": self.hearing.is_set(),
            "last_reply": self.last_reply,
            "speakers": len(self.app.asr.speakers.prints) if self.app.asr else 0,
            "log": list(self.log),
        }

    async def shutdown(self) -> None:
        self.running = False
        self._new_line.set()
        for task in self._side_tasks:
            task.cancel()
