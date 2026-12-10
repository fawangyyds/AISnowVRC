"""Local vision: detection of players and creatures, short tracking and name-tag OCR.

Everything here runs on the game picture on the local GPU/CPU; nothing is sent to
a language model. ``Scene.analyze`` is the only entry point the vision loop needs.

Box coordinates are always pixels of the captured frame: ``(x1, y1, x2, y2)``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: Detector weights and the CLIP text encoder live here (never the global ultralytics settings).
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
Box = Tuple[float, float, float, float]
_NAME_STRIP = re.compile(r"[\s·•|丨<>《》【】「」『』\[\]()（）\:：,，.。!！?？\"'“”‘’~～]+")


@dataclass
class Detection:
    box: Box
    cls: str
    conf: float


@dataclass
class Track:
    """One detected object kept alive over consecutive frames."""

    id: int
    box: Box
    cls: str
    conf: float
    hits: int = 1
    misses: int = 0
    name: str = ""
    name_tries: int = 0

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


def bearing_degrees(box: Box, frame_width: float, horizontal_fov: float) -> float:
    """Angle of the box centre away from the view axis, in degrees, positive to the right.

    Rectilinear projection: tan(angle) = offset / half_width * tan(fov / 2). The
    result is a viewing angle only; it says nothing about distance in metres.
    """
    offset = (box[0] + box[2]) / 2.0 - frame_width / 2.0
    return math.degrees(math.atan(2.0 * offset / frame_width * math.tan(math.radians(horizontal_fov) / 2.0)))


def height_ratio(box: Box, frame_height: float) -> float:
    """Box height as a fraction of the frame height: the only distance proxy used."""
    return max(0.0, box[3] - box[1]) / max(1.0, float(frame_height))


def _iou(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inner = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inner
    return inner / union if union > 0 else 0.0


def squash(text: str) -> str:
    """Lower-case letters, digits and CJK only: '°ʚ 法王 ɞ°' -> '法王', 'Cat Girl' -> 'catgirl'."""
    return "".join(ch.lower() for ch in text or ""
                   if ch.isascii() and ch.isalnum() or "\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")


def name_matches(name: str, core: str) -> bool:
    """A read name tag counts as the owner when it contains the owner's core name."""
    needle = squash(core)
    return len(needle) >= 1 and needle in squash(name)


def clean_name(text: str, limit: int = 24) -> str:
    return _NAME_STRIP.sub("", text or "")[:limit]


_OVERLAY = re.compile(r"\d+\s*(fps|ms|ping|mb|gb|%)\b|fps|ping|gpu|cpu|vram|帧|显存", re.IGNORECASE)
_DIGITS = re.compile(r"\d")


def looks_like_overlay(text: str) -> bool:
    """True for text of performance overlays (Steam frame counter, GPU/CPU readouts).

    Such text sits in a screen corner and is not a player's name tag.
    """
    probe = (text or "").strip()
    if not probe or _OVERLAY.search(probe):
        return True
    letters = [ch for ch in probe if ch.isalnum()]
    # A name made mostly of digits ("110", "3.2") is a readout; real names contain letters or CJK.
    return len(letters) >= 2 and len(_DIGITS.findall(probe)) * 10 >= len(letters) * 7


def in_screen_corner(quad, scale: float, offset: Tuple[int, int], shape: Sequence[int]) -> bool:
    """True when an OCR line sits in a top corner of the frame, where overlays are drawn."""
    try:
        points = [[float(p[0]) / scale + offset[0], float(p[1]) / scale + offset[1]] for p in quad]
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return False
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    return y <= 0.12 * shape[0] and (x <= 0.2 * shape[1] or x >= 0.8 * shape[1])


def name_region(box: Box, shape: Sequence[int]) -> Tuple[int, int, int, int]:
    """The strip above a detected body where VRChat draws the name tag.

    Wide enough for decorated names; it starts a little below the box top because
    the detector sometimes includes the tag in the body box.
    """
    x1, y1, x2, _ = box
    width, height = x2 - x1, box[3] - y1
    frame_h, frame_w = shape[0], shape[1]
    return (max(0, int(x1 - 0.3 * width)), max(0, int(y1 - 0.40 * height)),
            min(frame_w, int(x2 + 0.3 * width)), min(frame_h, int(y1 + 0.10 * height)))


class Tracker:
    """Greedy IoU matching between frames; an unseen track survives ``max_misses`` frames."""

    def __init__(self, max_misses: int = 8):
        self.max_misses = int(max_misses)
        self.tracks: List[Track] = []
        self._next_id = 1

    def update(self, detections: Sequence[Detection]) -> List[Track]:
        pairs = sorted(((_iou(track.box, det.box), i, j) for i, track in enumerate(self.tracks)
                        for j, det in enumerate(detections) if _iou(track.box, det.box) >= 0.3), reverse=True)
        taken_tracks, taken_detections = set(), set()
        for _, i, j in pairs:
            if i in taken_tracks or j in taken_detections:
                continue
            track, det = self.tracks[i], detections[j]
            taken_tracks.add(i)
            taken_detections.add(j)
            track.box, track.cls, track.conf = det.box, det.cls, det.conf
            track.hits, track.misses = track.hits + 1, 0
        kept: List[Track] = []
        for i, track in enumerate(self.tracks):
            if i not in taken_tracks:
                track.misses += 1
                if track.misses > self.max_misses:
                    continue
            kept.append(track)
        for j, det in enumerate(detections):
            if j not in taken_detections:
                kept.append(Track(self._next_id, det.box, det.cls, det.conf))
                self._next_id += 1
        self.tracks = kept
        return kept

    def get(self, track_id: int) -> Optional[Track]:
        for track in self.tracks:
            if track.id == track_id:
                return track
        return None


class Scene:
    """One ``analyze`` call per captured frame: detect and track.

    All methods run in a single worker thread; the vision loop only reads the
    returned track list between two calls. Name tags are read elsewhere (slow OCR).
    """
    #: A track is trusted (moved to, named) only after this many consecutive frames.
    MIN_HITS = 3
    #: Name tags are not read from tracks shorter than this (too small to OCR).
    MIN_NAME_PX = 40
    NAME_TRIES = 4

    def __init__(self, detector: "Detector", max_misses: int = 8):
        self.detector = detector
        self.tracker = Tracker(max_misses)
        self.size = (0, 0)

    def analyze(self, frame) -> List[Track]:
        self.size = (frame.shape[1], frame.shape[0])
        self.tracker.update(self.detector.detect(frame))
        return self.tracker.tracks

    @staticmethod
    def needs_name(track: Track) -> bool:
        """A settled track whose tag has not been read successfully, nor tried often enough."""
        if track.name or track.hits < Scene.MIN_HITS or track.name_tries >= Scene.NAME_TRIES:
            return False
        return track.height >= Scene.MIN_NAME_PX


def draw_tracks(frame, tracks: Sequence[Track]) -> "Any":
    """Copy of the frame with boxes, names and ids drawn on it (for the panel / debug picture)."""
    import cv2

    out = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.box)
        color = (0, 200, 255) if track.hits >= Scene.MIN_HITS else (0, 140, 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{track.id} {track.cls} {track.conf:.2f}" + (f" {track.name}" if track.name else "")
        cv2.putText(out, label, (x1, max(18, y2 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if not track.name and track.hits >= Scene.MIN_HITS and track.name_tries >= Scene.NAME_TRIES:
            cv2.putText(out, "?", (x2 - 18, max(28, y1 + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return out


class Detector:
    """Player detector plus the OCR engine for name tags.

    Two kinds of weights: YOLO-World with a fixed vocabulary (``vision.classes``),
    where the CLIP text encoder runs once at load time to turn the class names into
    embeddings; or a fine-tuned single-class detector, chosen with an empty
    ``vision.classes``, whose every box is a player. Per frame it is a plain detector call.
    """

    def __init__(self, get: Callable[[str, Any], Any]):
        self.path = MODELS_DIR / str(get("vision.model", "") or "")
        self.classes = [str(c).strip() for c in (get("vision.classes", None) or []) if str(c).strip()]
        self.device = str(get("vision.device", "") or "")
        self.conf = float(get("vision.conf", 0.25) or 0.25)
        self.imgsz = int(get("vision.imgsz", 640) or 640)
        self.name_min_score = float(get("vision.name_min_score", 0.5) or 0.5)
        self.model = None
        self.ocr = None

    def load(self) -> None:
        import torch
        from ultralytics import YOLO

        if not self.path.is_file():
            raise FileNotFoundError(f"detector weights not found: {self.path}")
        model = YOLO(str(self.path))
        if self.classes:
            self._set_classes(model, torch)
        if self.device:
            model.to(self.device)
        self.model = model
        logger.info("detector: %s on %s, classes %s", self.path.name, self.device or "auto", self.classes or "player")

    def _set_classes(self, model, torch) -> None:
        """Same three writes as WorldModel.set_classes, with the text encoder loaded from MODELS_DIR.

        The library's own loader stores its CLIP file under the global ultralytics
        settings directory; this keeps every weight inside AISnowVRC/models.
        """
        import clip

        encoder, _ = clip.load("ViT-B/32", device="cpu", download_root=str(MODELS_DIR / "clip"))
        with torch.no_grad():
            features = encoder.encode_text(clip.tokenize(self.classes)).float()
        features = (features / features.norm(dim=-1, keepdim=True)).reshape(1, len(self.classes), -1)
        inner = model.model
        inner.txt_feats = features
        inner.model[-1].nc = len(self.classes)
        inner.names = self.classes
        del encoder

    def detect(self, frame) -> List[Detection]:
        result = self.model(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        names, found = result.names, []
        for box in result.boxes:
            # A fine-tuned detector has one class (whatever its training name): every box is a player.
            cls = "person" if not self.classes else str(names[int(box.cls[0])])
            found.append(Detection(tuple(float(v) for v in box.xyxy[0].tolist()), cls, float(box.conf[0])))
        return found

    def load_ocr(self) -> None:
        # Default settings enlarge every crop to a 736 px short side (about 1 s per tag);
        # capping the long side and using 4 threads brings a tag down to ~70 ms.
        from rapidocr_onnxruntime import RapidOCR

        self.ocr = RapidOCR(det_limit_type="max", det_limit_side_len=960, intra_op_num_threads=4)
        logger.info("detector: name tag OCR ready")

    def read_name(self, frame, box: Box, shape: Sequence[int]) -> str:
        """OCR the name tag above one body; '' when nothing readable is there.

        Only ever called from the vision loop's single OCR thread.
        """
        if self.ocr is None:
            return ""
        import cv2

        x1, y1, x2, y2 = name_region(box, shape)
        crop = frame[y1:y2, x1:x2]
        if crop.shape[0] < 12 or crop.shape[1] < 24:
            return ""
        scale = min(4.0, max(1.0, 200.0 / crop.shape[0]))
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result, _ = self.ocr(crop)
        texts = []
        for quad, text, score in result or []:
            if float(score) < self.name_min_score or looks_like_overlay(str(text)):
                continue
            if in_screen_corner(quad, scale, (x1, y1), shape):
                continue
            texts.append(str(text))
        return clean_name("".join(texts))
