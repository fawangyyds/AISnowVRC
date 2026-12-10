"""Game window capture, the 10 Hz local vision loop and the movement decisions.

``grab_frame`` renders the game window even when it is behind others
(``PrintWindow`` with ``PW_RENDERFULLCONTENT``) and falls back to copying the
window area from the screen. When the game window does not exist it returns
None; nothing else on the screen is ever captured.

``Eyes`` captures, detects and tracks at ``vision.fps``. A picture is never sent
to a language model: YOLO-World finds players and creatures
(``detector.Detector``), the name tags above them are read with local OCR and
``control_step`` turns one tracked box into one short movement order.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from .detector import (Scene, Track, bearing_degrees, draw_tracks, height_ratio, name_matches)

logger = logging.getLogger(__name__)


def enable_dpi_awareness() -> None:
    """Ask Windows for real pixels instead of scaled ones; call once before any window is touched.

    Without it a DPI-unaware process sees a 150 % display at two thirds size: the window
    rectangle is reported too small and only the top-left block of the game is captured.
    """
    if sys.platform != "win32":
        return
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE. Fails harmlessly when the process is already set.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        logger.debug("dpi awareness not set", exc_info=True)


def grab_frame(title: str) -> Optional["Any"]:
    """BGR numpy array of the game window, or None when there is no such window."""
    image = _print_window(title) or _grab_screen(title)
    if image is None:
        return None
    import numpy as np

    return np.asarray(image)[:, :, ::-1].copy()


def window_exists(title: str) -> bool:
    return _find_window(title) is not None


def _find_window(title: str):
    if sys.platform != "win32":
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    found: list = []
    needle = (title or "VRChat").lower()

    @callback_type
    def visit(hwnd, _lparam):
        length = user32.GetWindowTextLengthW(hwnd)
        text = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, text, length + 1)
        # Exact title match: a substring ("VRChat") also hits editors showing files under VRChatCache.
        if user32.IsWindowVisible(hwnd) and length and text.value.strip().lower() == needle:
            found.append(hwnd)
            return 0
        return 1

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def _game_area(user32, hwnd) -> "tuple[int, int, int, int, int, int]":
    """The game's picture inside the window: ``(left, top, width, height, window width, window height)``.

    A windowed game has a title bar and borders, and the window rectangle covers them. The
    detector is only shown the game itself, so the picture is cut out of the window.
    """
    import ctypes.wintypes as wt

    client, window, origin = wt.RECT(), wt.RECT(), wt.POINT(0, 0)
    user32.GetClientRect(hwnd, ctypes.byref(client))
    user32.GetWindowRect(hwnd, ctypes.byref(window))
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    return (origin.x - window.left, origin.y - window.top, client.right - client.left, client.bottom - client.top,
            window.right - window.left, window.bottom - window.top)


def _print_window(title: str):
    hwnd = _find_window(title)
    if hwnd is None:
        return None
    user32, gdi32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("gdi32", use_last_error=True)
    left, top, width, height, full_width, full_height = _game_area(user32, hwnd)
    if width < 64 or height < 64:
        return None
    window_dc = user32.GetWindowDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, full_width, full_height)
    old = gdi32.SelectObject(memory_dc, bitmap)
    try:
        # 2 = PW_RENDERFULLCONTENT: asks DirectX windows for their real frame buffer.
        # It draws the whole window, title bar and borders included.
        if not user32.PrintWindow(hwnd, memory_dc, 2):
            return None
        return _bitmap_to_image(gdi32, memory_dc, bitmap, full_width, full_height, (left, top, width, height))
    finally:
        gdi32.SelectObject(memory_dc, old)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)
        user32.ReleaseDC(hwnd, window_dc)


def _array_to_image(array, area=None):
    """RGB image of ``array`` (BGRA rows of a whole window), cut down to ``area``."""
    from PIL import Image

    left, top, width, height = area or (0, 0, array.shape[1], array.shape[0])
    game = array[top:top + height, left:left + width, :3]
    return Image.fromarray(game[:, :, ::-1], "RGB")


def _bitmap_to_image(gdi32, dc, bitmap, width: int, height: int, area=None):
    import numpy as np

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("width", ctypes.c_int32), ("height", ctypes.c_int32),
                    ("planes", ctypes.c_uint16), ("bits", ctypes.c_uint16), ("compression", ctypes.c_uint32),
                    ("image_size", ctypes.c_uint32), ("xppm", ctypes.c_int32), ("yppm", ctypes.c_int32),
                    ("used", ctypes.c_uint32), ("important", ctypes.c_uint32)]

    header = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    pixels = ctypes.create_string_buffer(width * height * 4)
    # Negative height = top-down rows, so no flip is needed.
    if gdi32.GetDIBits(dc, bitmap, 0, height, pixels, ctypes.byref(header), 0) != height:
        return None
    return _array_to_image(np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4), area)


def _grab_screen(title: str):
    """Fallback: copy the game window's rectangle from the visible screen.

    Only the game window is ever captured. Without a window (game closed) this
    returns None instead of some other application's picture.
    """
    hwnd = _find_window(title)
    if hwnd is None:
        return None
    try:
        import ctypes.wintypes as wt

        import mss
        from PIL import Image
    except ImportError:
        return None
    rect, origin = wt.RECT(), wt.POINT(0, 0)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    # The game's area only: without the title bar and borders of a windowed game.
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width < 64 or height < 64:
        return None
    with mss.mss() as grabber:
        shot = grabber.grab({"left": origin.x, "top": origin.y, "width": width, "height": height})
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def control_step(angle: float, height: float, settings: Dict[str, Any], turn_seconds_per_90: float) -> Dict[str, Any]:
    """One short move (``look``, ``forward``, ``seconds``, ``run``, ``arrived``) towards a tracked box.

    Closed loop: this is called again with a fresh picture about ten times a
    second, so every order is deliberately short and only has to point the right
    way. ``angle`` is the viewing angle of the box centre (degrees, positive to
    the right), ``height`` the box height as a fraction of the frame height.

    * Far off-centre: turn in place, slowly and a little at a time (at most
      ``max_turn_seconds`` per order at ``turn_speed``): a fast, long swing
      carries the target out of the picture before the next one.
    * Roughly ahead: walk, steering a little while walking. ``run`` when the box
      is still small.
    * Large enough and centred: ``arrived``; nothing is sent.
    """
    align = float(settings.get("align_degrees") or 15)
    stop_height = float(settings.get("stop_height") or 0.4)
    gain = float(settings.get("turn_gain") or 0.5)
    speed = float(settings.get("turn_speed") or 0.5)
    per_degree = float(turn_seconds_per_90 or 0.25) / 90.0
    step = {"look": 0.0, "forward": 0.0, "seconds": float(settings.get("step_seconds") or 0.12),
            "run": False, "arrived": False}
    if abs(angle) >= 2 * align:
        # 1 = full turn speed. The order covers only part of the remaining angle so a
        # wrong turn rate cannot overshoot; the next picture corrects the rest.
        seconds = min(float(settings.get("max_turn_seconds") or 0.12), abs(angle) * gain * per_degree / speed)
        step.update(look=speed if angle > 0 else -speed, seconds=max(0.05, seconds))
        return step
    if abs(angle) > align:
        step["look"] = max(-1.0, min(1.0, angle / (2 * align)))
    if height >= stop_height:
        step["arrived"] = True
        step["seconds"] = 0.0
        return step
    step.update(forward=1.0, run=height < float(settings.get("run_below_height") or 0.12))
    return step


def track_view(track: Track, frame_width: float, frame_height: float, horizontal_fov: float) -> Dict[str, float]:
    """Viewing angle (degrees, positive to the right) and relative height of one track."""
    return {"angle": bearing_degrees(track.box, frame_width, horizontal_fov),
            "height": height_ratio(track.box, frame_height)}


class Eyes:
    """Captures the game window and keeps the list of tracked players and creatures."""

    def __init__(self, config):
        self.config = config
        self.ready = False
        self.last_error: Optional[str] = None
        self.tracks: List[Track] = []
        self.size = (0, 0)
        self.fps = 0.0
        self.overlay: Optional[bytes] = None  # annotated JPEG for the panel
        self._scene: Optional[Scene] = None
        self._detector = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vision")
        self._ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr")
        self._reading: set = set()
        self._frames = 0
        self._counted = time.monotonic()
        self._overlay_at = 0.0
        self._picture_width = int(config.get("vision.picture_width") or 1920)
        self._picture_quality = int(config.get("vision.picture_quality") or 90)
        self._no_window_reported = False
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self.run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._ocr_pool.shutdown(wait=False, cancel_futures=True)

    async def run(self) -> None:
        await self._load()
        if not self.ready:
            return
        interval = 1.0 / max(1.0, float(self.config.get("vision.fps") or 10))
        while True:
            started = time.monotonic()
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("vision: tick failed: %s", exc)
                self.tracks = []
            await asyncio.sleep(max(0.0, interval - (time.monotonic() - started)))

    async def _load(self) -> None:
        """Load the detector (and OCR) off the event loop; sets ``ready`` or ``last_error``."""
        from .detector import Detector

        detector = Detector(self.config.get)
        self._detector = detector
        try:
            # Loading torch, the weights and the OCR models takes a few seconds: off the event loop.
            await asyncio.to_thread(detector.load)
            if self.config.get("vision.ocr", True):
                await asyncio.to_thread(detector.load_ocr)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = f"检测模型加载失败: {exc}"
            logger.error("vision: %s", self.last_error)
            return
        self._scene = Scene(detector, int(self.config.get("vision.lost_frames") or 8))
        self.ready = True
        logger.info("vision: local detector ready")

    async def _tick(self) -> None:
        title = str(self.config.get("capture.window_title") or "VRChat")
        frame = await asyncio.get_running_loop().run_in_executor(self._pool, grab_frame, title)
        if frame is None:
            if not self._no_window_reported:
                self.last_error = "no VRChat window found"
                logger.warning("vision: %s (waiting for the game)", self.last_error)
            self._no_window_reported = True
            self.tracks = []
            self.size = (0, 0)
            return
        if self._no_window_reported:
            self._no_window_reported = False
            self.last_error = None
        loop = asyncio.get_running_loop()
        self.tracks = await loop.run_in_executor(self._pool, self._scene.analyze, frame)
        self.size = self._scene.size
        self._request_names(frame)
        self._count()
        if time.monotonic() - self._overlay_at >= 0.5:
            self._overlay_at = time.monotonic()
            self.overlay = await loop.run_in_executor(self._pool, self._encode_overlay, frame, list(self.tracks))

    def _request_names(self, frame) -> None:
        """Queue at most one name tag per frame for the OCR thread (one tag takes ~70 ms+)."""
        if self._detector.ocr is None or self._reading:
            return
        for track in self.tracks:
            if track.id in self._reading or not Scene.needs_name(track):
                continue
            track.name_tries += 1
            self._reading.add(track.id)
            future = self._ocr_pool.submit(self._detector.read_name, frame, track.box, self.size)
            future.add_done_callback(lambda done, track=track: self._named(done, track))
            return

    def _named(self, future, track: Track) -> None:
        try:
            track.name = future.result()
        except Exception as exc:
            logger.warning("vision: name tag OCR failed: %s", exc)
        finally:
            self._reading.discard(track.id)

    def _count(self) -> None:
        self._frames += 1
        now = time.monotonic()
        if now - self._counted >= 2.0:
            self.fps = self._frames / (now - self._counted)
            self._frames, self._counted = 0, now

    def _encode_overlay(self, frame, tracks: List[Track]) -> bytes:
        """The annotated picture for the panel, at most ``vision.picture_width`` pixels wide.

        By default the game's own resolution: the panel shows the picture large, and a
        960-pixel copy enlarged to that size looks soft next to the game.
        """
        import cv2

        picture = draw_tracks(frame, tracks)
        width = max(160, self._picture_width)
        if picture.shape[1] > width:
            picture = cv2.resize(picture, (width, round(picture.shape[0] * width / picture.shape[1])))
        ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, self._picture_quality])
        return jpeg.tobytes() if ok else b""

    # -- what the behaviour modes ask for -----------------------------------

    @property
    def seeing(self) -> bool:
        """True while a game window is being captured (nothing is moved otherwise)."""
        return self.size[0] > 0

    def find(self, core: str) -> Optional[Track]:
        """The confirmed track whose name tag contains ``core`` (the owner's core name)."""
        for track in self.tracks:
            if track.hits >= Scene.MIN_HITS and track.name and name_matches(track.name, core):
                return track
        return None

    def get(self, track_id: int) -> Optional[Track]:
        for track in self.tracks:
            if track.id == track_id:
                return track
        return None

    def candidates(self) -> List[Track]:
        """Confirmed player tracks, biggest (nearest) first."""
        found = [t for t in self.tracks if t.hits >= Scene.MIN_HITS and t.cls == "person"]
        return sorted(found, key=lambda t: t.width * t.height, reverse=True)

    def view(self, track: Track) -> Dict[str, float]:
        return track_view(track, self.size[0], self.size[1],
                          float(self.config.get("vision.horizontal_fov") or 108))

    def status(self) -> str:
        if self.last_error and not self.ready:
            return self.last_error
        if not self.ready:
            return "加载中"
        if not self.size[0]:
            return "等待游戏窗口"
        people = len(self.candidates())
        others = len([t for t in self.tracks if t.hits >= Scene.MIN_HITS and t.cls != "person"])
        text = f"{self.fps:.0f} 帧/秒，看到 {people} 人"
        if others:
            text += f"、{others} 个其他生物"
        names = [t.name or f"#{t.id}" for t in self.tracks if t.hits >= Scene.MIN_HITS][:4]
        return text + ("：" + "、".join(names) if names else "")
