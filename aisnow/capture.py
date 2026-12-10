"""Game audio capture through the WASAPI process-loopback device (Windows).

VRChat renders every other player's voice into its own audio session. The
audio engine can hand out a capture stream for one process tree only
(``ActivateAudioInterfaceAsync`` on ``VAD\\Process_Loopback``), which yields the
game's sound without our own TTS or anything else on the machine. The module
is plain ``ctypes``.

    capture = GameCapture(on_audio=lambda pcm_int16: ...)
    capture.start()
    ...
    capture.stop()

``on_audio`` runs on the capture thread with int16 mono PCM at 16 kHz.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
import uuid
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

RATE = 16000
AVAILABLE = sys.platform == "win32"

_IID_AUDIO_CLIENT = "{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}"
_IID_CAPTURE_CLIENT = "{C8ADBD64-E71E-48A0-A4DE-185C395CD317}"
_IID_ACTIVATE_HANDLER = "{41D949AB-9862-444A-80F6-C261334DA5EB}"
_IID_AGILE = "{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}"
_IID_UNKNOWN = "{00000000-0000-0000-C000-000000000046}"

if AVAILABLE:
    import ctypes.wintypes as wt

    _ole32 = ctypes.WinDLL("ole32")
    _mm = ctypes.WinDLL("Mmdevapi")
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class GUID(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16),
                    ("d", ctypes.c_ubyte * 8)]

    class WAVEFORMATEX(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("tag", ctypes.c_uint16), ("channels", ctypes.c_uint16), ("rate", ctypes.c_uint32),
                    ("bytes_per_sec", ctypes.c_uint32), ("align", ctypes.c_uint16),
                    ("bits", ctypes.c_uint16), ("extra", ctypes.c_uint16)]

    class BLOB(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("data", ctypes.c_void_p)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort),
                    ("r3", ctypes.c_ushort), ("blob", BLOB)]

    class LOOPBACK_PARAMS(ctypes.Structure):
        _fields_ = [("activation_type", ctypes.c_int), ("pid", ctypes.c_uint32), ("mode", ctypes.c_int)]

    HRESULT = ctypes.c_long
    LPVOID = ctypes.c_void_p

    def _iid(text: str) -> GUID:
        value = uuid.UUID(text)
        tail = ctypes.c_ubyte * 8
        return GUID(value.fields[0], value.fields[1], value.fields[2], tail(*value.bytes[8:]))

    _IID_AC = _iid(_IID_AUDIO_CLIENT)
    _IID_CC = _iid(_IID_CAPTURE_CLIENT)
    _IID_AH = _iid(_IID_ACTIVATE_HANDLER)
    _IID_AG = _iid(_IID_AGILE)
    _IID_UK = _iid(_IID_UNKNOWN)

    _k32.CreateEventW.argtypes = [LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR]
    _k32.CreateEventW.restype = wt.HANDLE
    _k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    _k32.WaitForSingleObject.restype = wt.DWORD
    _k32.CloseHandle.argtypes = [wt.HANDLE]
    _ole32.CoInitializeEx.argtypes = [LPVOID, wt.DWORD]
    _ole32.CoInitializeEx.restype = HRESULT
    _mm.ActivateAudioInterfaceAsync.argtypes = [wt.LPCWSTR, ctypes.POINTER(GUID), ctypes.POINTER(PROPVARIANT),
                                                LPVOID, ctypes.POINTER(LPVOID)]
    _mm.ActivateAudioInterfaceAsync.restype = HRESULT

    def _method(obj: LPVOID, index: int, *argtypes):
        """Resolve COM vtable slot ``index`` into a callable taking ``this`` first."""
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(LPVOID))).contents
        return ctypes.WINFUNCTYPE(HRESULT, LPVOID, *argtypes)(table[index])

    def _release(obj: LPVOID) -> None:
        if obj:
            _method(obj, 2)(obj)

    def _check(hr: int, what: str) -> None:
        if hr < 0:
            raise OSError(f"{what} failed (hr=0x{hr & 0xFFFFFFFF:08X})")

    class _ActivationHandler:
        """Minimal IActivateAudioInterfaceCompletionHandler: signals an event."""

        def __init__(self) -> None:
            self.event = _k32.CreateEventW(None, False, False, None)
            iid_ah, iid_ag, iid_uk = _IID_AH, _IID_AG, _IID_UK

            def query(this, riid, out):
                mine = {bytes(ctypes.string_at(ctypes.byref(g), 16)) for g in (iid_ah, iid_ag, iid_uk)}
                if riid and out and ctypes.string_at(riid, 16) in mine:
                    out[0] = this
                    return 0
                return -2147467262  # E_NOINTERFACE

            def completed(this, _operation):
                _k32.SetEvent(self.event)
                return 0

            self._keep = (ctypes.WINFUNCTYPE(HRESULT, LPVOID, ctypes.POINTER(GUID), ctypes.POINTER(LPVOID))(query),
                          # ActivateCompleted(this, IActivateAudioInterfaceAsyncOperation*): two arguments.
                          ctypes.WINFUNCTYPE(HRESULT, LPVOID, LPVOID)(completed),
                          ctypes.WINFUNCTYPE(ctypes.c_ulong, LPVOID)(lambda this: 1),
                          ctypes.WINFUNCTYPE(ctypes.c_ulong, LPVOID)(lambda this: 1))
            # The COM object is one pointer to a vtbl: QueryInterface, AddRef, Release, ActivateCompleted.
            self._vtbl = (LPVOID * 4)(ctypes.cast(self._keep[0], LPVOID), ctypes.cast(self._keep[2], LPVOID),
                                      ctypes.cast(self._keep[3], LPVOID), ctypes.cast(self._keep[1], LPVOID))
            self._object = ctypes.pointer(self._vtbl)
            self.this = LPVOID(ctypes.addressof(self._object))

        def close(self) -> None:
            if self.event:
                _k32.CloseHandle(self.event)
                self.event = None

    def _process_ids() -> "dict[int, str]":
        """pid -> lower-cased exe name via the Toolhelp snapshot (no process handle needed)."""
        class ENTRY(ctypes.Structure):
            _fields_ = [("size", wt.DWORD), ("usage", wt.DWORD), ("pid", wt.DWORD),
                        ("heap", ctypes.c_size_t), ("module", wt.DWORD), ("threads", wt.DWORD),
                        ("parent", wt.DWORD), ("priority", ctypes.c_long), ("flags", wt.DWORD),
                        ("exe", wt.WCHAR * 260)]

        _k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
        _k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
        _k32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(ENTRY)]
        _k32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(ENTRY)]
        snapshot = _k32.CreateToolhelp32Snapshot(0x2, 0)
        result: "dict[int, str]" = {}
        if snapshot in (None, ctypes.c_void_p(-1).value):
            return result
        try:
            entry = ENTRY()
            entry.size = ctypes.sizeof(ENTRY)
            more = _k32.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                if entry.exe:
                    result[int(entry.pid)] = entry.exe.lower()
                more = _k32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            _k32.CloseHandle(snapshot)
        return result

    def _window_pid(title: str) -> Optional[int]:
        """Fallback when process enumeration is blinded: match a top-level window title."""
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        callback_type = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        found: list = []

        @callback_type
        def visit(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            text = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, text, length + 1)
            if text.value.strip().lower() == title.lower():
                pid = wt.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                found.append(int(pid.value))
                return False
            return True

        user32.EnumWindows(visit, 0)
        return found[0] if found else None

    class _Stream:
        """One open process-loopback capture stream."""

        FORMATS = ((RATE, 1, 16), (RATE, 2, 16), (48000, 2, 16), (44100, 2, 16))

        def __init__(self, pid: int):
            self.pid = pid
            self.client = self.capture = self.event = None
            self.rate, self.channels = RATE, 1

        def open(self) -> None:
            params = LOOPBACK_PARAMS(1, self.pid, 0)
            blob = (ctypes.c_ubyte * ctypes.sizeof(params)).from_buffer_copy(params)
            prop = PROPVARIANT()
            prop.vt = 65  # VT_BLOB
            prop.blob.size = ctypes.sizeof(params)
            prop.blob.data = ctypes.cast(blob, LPVOID)
            last_error: Optional[Exception] = None
            for rate, channels, bits in self.FORMATS:
                # A refused Initialize leaves the audio client unusable, and every later attempt
                # on the same object fails with the same error: activate a fresh one per format.
                unknown = self._activate(prop)
                client = LPVOID()
                try:
                    hr = _method(unknown, 0, ctypes.POINTER(GUID), ctypes.POINTER(LPVOID))(
                        unknown, ctypes.byref(_IID_AC), ctypes.byref(client))
                    _check(hr, "QueryInterface(IAudioClient)")
                    try:
                        self._initialize(client, rate, channels, bits)
                        self.client, self.rate, self.channels = client, rate, channels
                        break
                    except OSError as exc:
                        _release(client)
                        last_error = exc
                finally:
                    _release(unknown)
            if self.client is None:
                raise last_error or OSError("IAudioClient.Initialize refused every format")
            self.event = _k32.CreateEventW(None, False, False, None)
            _check(_method(self.client, 13, LPVOID)(self.client, self.event), "SetEventHandle")
            self.capture = LPVOID()
            _check(_method(self.client, 14, ctypes.POINTER(GUID), ctypes.POINTER(LPVOID))(
                self.client, ctypes.byref(_IID_CC), ctypes.byref(self.capture)), "GetService")
            _check(_method(self.client, 10)(self.client), "IAudioClient.Start")

        def _activate(self, prop: "PROPVARIANT") -> LPVOID:
            """Activate the process-loopback device once; returns the IAudioClient pointer."""
            handler = _ActivationHandler()
            operation = LPVOID()
            try:
                _check(_mm.ActivateAudioInterfaceAsync("VAD\\Process_Loopback", ctypes.byref(_IID_AC),
                                                       ctypes.byref(prop), handler.this,
                                                       ctypes.byref(operation)), "ActivateAudioInterfaceAsync")
                if _k32.WaitForSingleObject(handler.event, 15000) != 0:
                    raise OSError("process loopback activation timed out")
                status, unknown = HRESULT(), LPVOID()
                _check(_method(operation, 3, ctypes.POINTER(HRESULT), ctypes.POINTER(LPVOID))(
                    operation, ctypes.byref(status), ctypes.byref(unknown)), "GetActivateResult")
                _check(status.value, "process loopback activation")
                return unknown
            finally:
                _release(operation)
                handler.close()

        def _initialize(self, client: LPVOID, rate: int, channels: int, bits: int) -> None:
            fmt = WAVEFORMATEX(1, channels, rate, rate * channels * bits // 8, channels * bits // 8, bits, 0)
            # AUDCLNT_STREAMFLAGS_LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM | SRC_DEFAULT_QUALITY.
            # AUTOCONVERTPCM is rejected unless SRC_DEFAULT_QUALITY (0x08000000) is set too.
            hr = _method(client, 3, ctypes.c_int, ctypes.c_uint32, ctypes.c_longlong, ctypes.c_longlong,
                         LPVOID, LPVOID)(client, 0, 0x88060000, 0, 0, ctypes.byref(fmt), None)
            _check(hr, f"IAudioClient.Initialize({rate}Hz/{channels}ch)")

        def read(self, timeout_ms: int = 100) -> Optional[np.ndarray]:
            if _k32.WaitForSingleObject(self.event, timeout_ms) != 0:
                return None
            get_buffer = _method(self.capture, 3, ctypes.POINTER(LPVOID), ctypes.POINTER(ctypes.c_uint32),
                                 ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
                                 ctypes.POINTER(ctypes.c_uint64))
            release = _method(self.capture, 4, ctypes.c_uint32)
            packets = []
            while True:
                available = ctypes.c_uint32()
                _check(_method(self.capture, 5, ctypes.POINTER(ctypes.c_uint32))(
                    self.capture, ctypes.byref(available)), "GetNextPacketSize")
                if not available.value:
                    break
                data, frames, flags = LPVOID(), ctypes.c_uint32(), ctypes.c_uint32()
                _check(get_buffer(self.capture, ctypes.byref(data), ctypes.byref(frames), ctypes.byref(flags),
                                  None, None), "GetBuffer")
                try:
                    count = int(frames.value)
                    if count:
                        silent = bool(flags.value & 0x2) or not data.value
                        raw = (np.zeros(count * self.channels, np.int16) if silent else
                               np.frombuffer(ctypes.string_at(data, count * self.channels * 2), np.int16).copy())
                        mono = raw if self.channels == 1 else raw.reshape(count, self.channels).mean(axis=1)
                        packets.append(self._resample(mono.astype(np.float32)))
                finally:
                    release(self.capture, frames.value)
            if not packets:
                return None
            return np.concatenate(packets).clip(-32768, 32767).astype(np.int16)

        def _resample(self, mono: np.ndarray) -> np.ndarray:
            if self.rate == RATE or mono.size == 0:
                return mono
            positions = np.arange(int(mono.size * RATE / self.rate)) * self.rate / RATE
            return np.interp(positions, np.arange(mono.size), mono)

        def close(self) -> None:
            for obj in (self.capture, self.client):
                if obj:
                    try:
                        if obj is self.client:
                            _method(obj, 11)(obj)  # Stop
                        _release(obj)
                    except Exception:
                        pass
            self.capture = self.client = None
            if self.event:
                _k32.CloseHandle(self.event)
                self.event = None


class GameCapture:
    """Attach to the game process and stream its audio; re-attach across restarts."""

    def __init__(self, on_audio: Callable[[np.ndarray], None], process: str = "VRChat.exe",
                 window_title: str = "VRChat", poll_seconds: float = 1.0):
        self._on_audio = on_audio
        self._exe = process.lower() if process.lower().endswith(".exe") else f"{process.lower()}.exe"
        self._title = window_title or process
        self._poll = max(0.2, float(poll_seconds))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status = "idle"
        self.active = False

    def start(self) -> bool:
        if not AVAILABLE:
            self.status = "unsupported: process loopback is Windows only"
            logger.error("capture: %s", self.status)
            return False
        if self._thread is not None:
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="game-capture", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self.active = False

    def _find_pid(self) -> Optional[int]:
        ids = _process_ids()
        pids = [pid for pid, name in ids.items() if name == self._exe]
        if pids:
            return max(pids)
        pid = _window_pid(self._title)
        if pid:
            logger.info("capture: process list blinded, found %s window at pid %d", self._title, pid)
        return pid

    def _run(self) -> None:
        com_ready = _ole32.CoInitializeEx(None, 0) >= 0  # COINIT_MULTITHREADED
        announced = False
        try:
            while not self._stop.is_set():
                pid = None
                try:
                    pid = self._find_pid()
                except Exception as exc:
                    logger.warning("capture: process lookup failed: %s", exc)
                if pid is None:
                    self.status = f"waiting for {self._exe}"
                    if not announced:
                        logger.info("capture: %s", self.status)
                        announced = True
                    self._stop.wait(self._poll)
                    continue
                announced = False
                self._capture(pid)
                if not self._stop.is_set():
                    self._stop.wait(2.0)
        finally:
            self.active = False
            self.status = "stopped"
            if com_ready:
                _ole32.CoUninitialize()

    def _capture(self, pid: int) -> None:
        stream = _Stream(pid)
        try:
            stream.open()
        except OSError as exc:
            self.status = f"attach failed (pid {pid}): {exc}"
            logger.warning("capture: %s", self.status)
            return
        self.active = True
        self.status = f"capturing pid {pid} ({stream.rate} Hz, {stream.channels} ch)"
        logger.info("capture: %s", self.status)
        try:
            checked = time.monotonic()
            while not self._stop.is_set():
                chunk = stream.read(100)
                if chunk is not None and chunk.size:
                    try:
                        self._on_audio(chunk)
                    except Exception as exc:
                        logger.warning("capture: audio callback failed: %s", exc)
                # A closed game keeps the stream open but silent, so poll for it.
                if time.monotonic() - checked > 1.0:
                    checked = time.monotonic()
                    if pid not in _process_ids():
                        logger.info("capture: pid %d exited", pid)
                        break
        except OSError as exc:
            logger.warning("capture: stream lost: %s", exc)
        finally:
            stream.close()
            self.active = False
            self.status = "waiting for game process"
