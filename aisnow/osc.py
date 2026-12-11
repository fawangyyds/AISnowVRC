"""VRChat OSC link: a tiny OSC encoder/decoder, the UDP client and the action table.

Movement and emotes are only ever written from here. Every input axis write is
paired with a reset to 0 (``finally``), and ``zero_all`` is the fail-safe used on
shutdown and on every cancel.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_AXES = ("Vertical", "Horizontal", "LookHorizontal", "LookVertical", "Jump", "Run")


def _pad4(data: bytes) -> bytes:
    return data + b"\0" * (-len(data) % 4)


def _osc_string(text: str) -> bytes:
    """OSC strings are always zero-terminated and then padded to a multiple of 4."""
    return _pad4(text.encode("utf-8") + b"\0")


def encode_message(address: str, *args: Any) -> bytes:
    """Encode one OSC message (types f, i, s, T, F)."""
    types = ""
    body = b""
    for arg in args:
        if isinstance(arg, bool):
            types += "T" if arg else "F"
        elif isinstance(arg, int):
            types += "i"
            body += struct.pack(">i", arg)
        elif isinstance(arg, float):
            types += "f"
            body += struct.pack(">f", arg)
        else:
            types += "s"
            body += _osc_string(str(arg))
    return _osc_string(address) + _osc_string("," + types) + body


def decode_message(data: bytes) -> Optional[Tuple[str, List[Any]]]:
    """Decode one OSC message; returns ``(address, args)`` or None if malformed."""
    try:
        end = data.index(b"\0", 0, 4 * ((len(data) + 3) // 4))
        address = data[:end].decode("utf-8")
        pos = (end + 4) & ~3
        if pos >= len(data) or data[pos:pos + 1] != b",":
            return None
        types_end = data.index(b"\0", pos)
        types = data[pos + 1:types_end].decode("ascii")
        pos = (types_end + 4) & ~3
        args: List[Any] = []
        for code in types:
            if code == "f":
                args.append(struct.unpack(">f", data[pos:pos + 4])[0])
                pos += 4
            elif code == "i":
                args.append(struct.unpack(">i", data[pos:pos + 4])[0])
                pos += 4
            elif code == "s":
                stop = data.index(b"\0", pos)
                args.append(data[pos:stop].decode("utf-8", "replace"))
                pos = (stop + 4) & ~3
            elif code == "T":
                args.append(True)
            elif code == "F":
                args.append(False)
            else:
                return None
        return address, args
    except (ValueError, struct.error):
        return None


class OSC:
    """UDP client to VRChat (port 9000) plus the avatar-change listener (9001)."""

    def __init__(self, host: str, port: int, recv_port: int = 9001,
                 on_avatar_change: Optional[Callable[[str], None]] = None):
        self._addr = (host, int(port))
        self._recv_port = int(recv_port)
        self._on_avatar_change = on_avatar_change
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._receiver: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def send(self, address: str, *args: Any) -> None:
        try:
            self._sock.sendto(encode_message(address, *args), self._addr)
        except OSError as exc:
            logger.debug("osc send %s failed: %s", address, exc)

    def param(self, name: str, value: Any) -> None:
        self.send(f"/avatar/parameters/{name}", value)

    def axis(self, name: str, value: float) -> None:
        self.send(f"/input/{name}", float(value))

    def chatbox(self, text: str) -> None:
        self.send("/chatbox/input", text[:144], True)

    def zero_all(self) -> None:
        """Fail-safe: release every input axis and the emote channel."""
        for axis in _AXES:
            self.axis(axis, 0)
        self.param("VRCEmote", 0)

    def start_receiver(self) -> bool:
        """Listen for ``/avatar/change``; returns False when the port is taken."""
        if self._recv_port <= 0 or self._receiver is not None:
            return False
        try:
            self._sock.bind(("127.0.0.1", self._recv_port))
        except OSError as exc:
            logger.warning("osc: cannot listen on port %d (%s); avatar changes will be missed",
                           self._recv_port, exc)
            return False
        self._sock.settimeout(0.5)
        self._stop.clear()
        self._receiver = threading.Thread(target=self._recv_loop, name="osc-recv", daemon=True)
        self._receiver.start()
        return True

    def _recv_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            decoded = decode_message(data)
            if not decoded or decoded[0] != "/avatar/change" or not decoded[1]:
                continue
            avatar_id = str(decoded[1][0])
            logger.info("osc: avatar changed -> %s", avatar_id)
            if self._on_avatar_change:
                try:
                    self._on_avatar_change(avatar_id)
                except Exception as exc:
                    logger.warning("osc: avatar-change handler failed: %s", exc)

    def stop(self) -> None:
        self._stop.set()
        self.zero_all()
        try:
            self._sock.close()
        except OSError:
            pass


@dataclass
class Reply:
    """One parsed model reply."""

    text: str = ""
    emote: int = 0
    emote_name: str = ""
    action: str = "none"


Handler = Callable[[], Awaitable[None]]


class Actions:
    """Pre-registered ``name -> handler`` table plus the movement primitives.

    The model only ever returns a name; ``run`` looks it up and executes it.
    Movement is exclusive: a new move cancels the previous one and resets the axes.
    """

    def __init__(self, osc: OSC, turn_sign: int = 1, turn_seconds_per_90: float = 0.25,
                 pitch_sign: int = 1, pitch_seconds: float = 0.4):
        self.osc = osc
        self.turn_sign = turn_sign
        self.turn_seconds_per_90 = turn_seconds_per_90
        self.pitch_sign = pitch_sign
        self.pitch_seconds = pitch_seconds
        self._handlers: Dict[str, Handler] = {}
        self._tasks: set = set()
        # Bumped by every cancel; a move holds the axes only while its token is current.
        self._motion_token = 0
        self.catalog: Dict[str, Dict[str, Any]] = {}
        self.dance_require_request = True
        self.stock_emotes: Dict[str, int] = {}
        self.stock_emote_seconds = 4.0
        self.dance_seconds = 10.0
        self.configure_stock({}, 4.0, 10.0)

    # -- registration ------------------------------------------------------

    def configure_stock(self, emotes: Dict[str, int], seconds: float, dance_seconds: float) -> None:
        self.stock_emotes = {str(k).lower(): int(v) for k, v in (emotes or {}).items()}
        self.stock_emote_seconds = float(seconds)
        self.dance_seconds = float(dance_seconds)

    def register(self, name: str, handler: Handler) -> None:
        self._handlers[name.strip().lower()] = handler

    def set_catalog(self, entries: List[Dict[str, Any]]) -> None:
        """Avatar-specific emotes from the parameter dump (name -> parameter/value)."""
        self.catalog = {}
        for entry in entries or []:
            name = str(entry.get("name") or "").strip()
            if name and entry.get("parameter"):
                self.catalog[name] = entry

    def emote_names(self) -> List[str]:
        return list(self.stock_emotes) + [n for n in self.catalog if n not in self.stock_emotes]

    def action_names(self) -> List[str]:
        return sorted(self._handlers)

    def is_dance(self, emote_name: str) -> bool:
        return "舞" in emote_name or "dance" in emote_name.lower()

    # -- execution ---------------------------------------------------------

    async def run(self, reply: Reply, user_text: str) -> bool:
        """Run the emote and the action named in ``reply``.

        Returns True when at least one of them was valid. A dance asked for by
        the model without a matching request in the player's line is dropped,
        whether it arrives as emote_name or as action.
        """
        ran = False
        emote_name = reply.emote_name.strip() if reply.emote == 1 else ""
        if emote_name and emote_name not in self.emote_names():
            logger.info("action: unknown emote %r ignored", emote_name)
            emote_name = ""
        if emote_name and self.dance_require_request and self.is_dance(emote_name) \
                and not _mentions_dance(user_text):
            logger.info("action: dance %r dropped (nobody asked for it)", emote_name)
            emote_name = ""
        if emote_name:
            ran = True
            self.spawn(self.fire(emote_name))
        action = reply.action.strip().lower()
        handler = self._handlers.get(action)
        if handler is not None and action in self.stock_emotes and self.dance_require_request \
                and self.is_dance(action) and not _mentions_dance(user_text):
            logger.info("action: dance %r dropped (nobody asked for it)", action)
            return ran
        if handler is None:
            if action != "none":
                logger.info("action: unknown action %r ignored", action)
            return ran
        self.spawn(handler())
        return True

    def spawn(self, coro: Awaitable[Any]) -> None:
        """Run a handler in the background on the running loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        task = loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def fire(self, name: str) -> None:
        """Trigger an emote by name: stock VRCEmote value or a catalog parameter."""
        key = name.strip().lower()
        try:
            if key in self.stock_emotes:
                seconds = self.dance_seconds if self.is_dance(key) else self.stock_emote_seconds
                await self.hold_param("VRCEmote", self.stock_emotes[key], seconds)
            elif key in self.catalog:
                entry = self.catalog[key]
                await self.hold_param(str(entry["parameter"]), entry.get("value", 1),
                                      float(entry.get("duration") or 3.0))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("action: emote %r failed: %s", name, exc)

    async def hold_param(self, parameter: str, value: Any, seconds: float) -> None:
        self.osc.param(parameter, value)
        try:
            await asyncio.sleep(max(0.1, float(seconds)))
        finally:
            self.osc.param(parameter, 0)

    # -- movement ----------------------------------------------------------

    def cancel_motion(self) -> None:
        """Release the axes; a move in progress notices within one tick and returns.

        The move is not cancelled as a task: it usually runs inside the caller's
        own task (the mode loop), and cancelling that would kill the caller.
        """
        self._motion_token += 1
        for axis in _AXES:
            self.osc.axis(axis, 0)

    async def move(self, look: float = 0.0, forward: float = 0.0, seconds: float = 0.0,
                   run: bool = False, pitch: float = 0.0) -> None:
        """Hold the given axes for ``seconds`` (exclusive; cancels an older move).

        The axis values are re-sent every 0.1 s for the whole duration, the same
        way the reference implementations drive VRChat's OSC input.
        """
        self.cancel_motion()
        token = self._motion_token
        values = (("LookHorizontal", self.turn_sign * max(-1.0, min(1.0, float(look)))),
                  ("LookVertical", self.pitch_sign * max(-1.0, min(1.0, float(pitch)))),
                  ("Vertical", max(-1.0, min(1.0, float(forward)))),
                  ("Run", 1 if run else 0))
        deadline = time.monotonic() + max(0.0, float(seconds))
        try:
            while True:
                for axis, value in values:
                    self.osc.axis(axis, value)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._motion_token != token:
                    return
                await asyncio.sleep(min(0.1, remaining))
        finally:
            if self._motion_token == token:
                for axis in _AXES:
                    self.osc.axis(axis, 0)

    async def turn(self, seconds: float) -> None:
        """Turn in place: positive seconds turn right, negative turn left."""
        await self.move(look=1.0 if seconds >= 0 else -1.0, seconds=abs(seconds))

    async def walk(self, seconds: float, run: bool = False) -> None:
        await self.move(forward=1.0, seconds=seconds, run=run)

    async def pitch(self, seconds: float) -> None:
        """Tilt the view: positive seconds look down, negative look up."""
        await self.move(pitch=1.0 if seconds >= 0 else -1.0, seconds=abs(seconds))

    async def stop(self) -> None:
        self.cancel_motion()

    async def shutdown(self) -> None:
        self.cancel_motion()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.osc.zero_all()


def _mentions_dance(text: str) -> bool:
    lowered = (text or "").lower()
    return "舞" in lowered or "dance" in lowered


def register_default_actions(actions: Actions) -> None:
    """The built-in action names the model may return."""
    for name in actions.stock_emotes:
        actions.register(name, (lambda n=name: actions.fire(n)))
    actions.register("stop", actions.stop)
    actions.register("turn_left", lambda: actions.turn(-0.12))
    actions.register("turn_right", lambda: actions.turn(0.12))
    # A full circle clockwise, and a tilt of the view.
    actions.register("turn_circle", lambda: actions.turn(2.0))
    actions.register("look_up", lambda: actions.pitch(-actions.pitch_seconds))
    actions.register("look_down", lambda: actions.pitch(actions.pitch_seconds))
    actions.register("step_forward", lambda: actions.walk(0.6))
