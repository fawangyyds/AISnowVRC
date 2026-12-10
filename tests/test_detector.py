import pytest

from aisnow.config import DEFAULTS
from aisnow.detector import (Detection, Detector, Scene, Tracker, bearing_degrees, clean_name, height_ratio,
                             in_screen_corner, looks_like_overlay, name_matches,
                             name_region, squash)
from aisnow.vision import control_step

FRAME = (1080, 1920)


def test_bearing_is_a_viewing_angle_not_a_screen_offset():
    assert bearing_degrees((900, 0, 1020, 500), 1920, 108) == pytest.approx(0.0)
    right = bearing_degrees((1500, 0, 1700, 500), 1920, 108)
    left = bearing_degrees((220, 0, 420, 500), 1920, 108)
    assert 40 < right < 45 and right == -left
    # A box touching the right edge is at about half the field of view.
    assert bearing_degrees((1910, 0, 1920, 10), 1920, 108) == pytest.approx(54.0, abs=0.5)


def test_height_ratio_is_the_only_distance_proxy():
    assert height_ratio((0, 280, 100, 820), 1080) == pytest.approx(0.5)
    assert height_ratio((0, 500, 100, 500), 1080) == 0.0


def test_tracker_keeps_identity_over_gaps_and_drops_the_lost():
    tracker = Tracker(max_misses=2)
    first = tracker.update([Detection((100, 100, 200, 400), "person", 0.8)])
    assert len(first) == 1 and first[0].hits == 1
    # Same object moved a little: same id, hits grow.
    moved = tracker.update([Detection((110, 100, 210, 400), "person", 0.9)])[0]
    assert moved.id == first[0].id and moved.hits == 2 and moved.box == (110, 100, 210, 400)
    # Gone for two frames: still there; the third frame drops it.
    assert len(tracker.update([])) == 1 and len(tracker.update([])) == 1
    assert tracker.update([]) == []
    # Two overlapping boxes never collapse into one track: larger overlap wins.
    tracker.update([Detection((0, 0, 100, 100), "person", 0.9), Detection((300, 0, 400, 100), "person", 0.9)])
    before = {t.id for t in tracker.tracks}
    after = tracker.update([Detection((305, 0, 405, 100), "person", 0.9), Detection((5, 0, 105, 100), "person", 0.9)])
    assert {t.id for t in after} == before and tracker.get(999) is None


def test_names_are_matched_without_decoration():
    assert squash("°ʚ 法王 ɞ°") == "法王" and squash("Cat Girl") == "catgirl"
    assert name_matches("°Fawang°", "°ʚ法王ɞ°") is False
    assert name_matches("[Cat] Girl", "catgirl") is True
    assert name_matches("anything", "") is False
    assert clean_name("「 雪儿 」!!") == "雪儿"


def test_name_region_sits_above_the_body_and_stays_inside_the_frame():
    assert name_region((600, 400, 800, 800), FRAME) == (540, 240, 860, 440)
    assert name_region((0, 0, 100, 100), FRAME) == (0, 0, 130, 10)
    assert name_region((1900, 1000, 1920, 1080), FRAME)[2] == 1920


def test_overlay_readouts_are_not_names():
    """The Steam frame counter in a screen corner must not become a player's name."""
    assert looks_like_overlay("142 FPS") and looks_like_overlay("3.2 ms")
    assert looks_like_overlay("142FPS  3.2ms") and looks_like_overlay("GPU 63%") and looks_like_overlay("110")
    assert not looks_like_overlay("Jnonoo13") and not looks_like_overlay("阿洋憨y")
    assert not looks_like_overlay("xiao12345678")


def test_text_in_a_top_screen_corner_is_skipped():
    frame = (1080, 1920, 3)
    # A crop taken from the top-left of the frame, upscaled 4x; the line sits at 3% / 2% of the frame.
    corner = [[20, 10], [300, 10], [300, 60], [20, 60]]
    assert in_screen_corner(corner, 4.0, (0, 0), frame) is True
    # The same line in the middle of the frame is a normal name tag.
    assert in_screen_corner(corner, 4.0, (900, 500), frame) is False
    assert in_screen_corner(None, 4.0, (0, 0), frame) is False


def test_scene_reads_names_only_from_settled_big_tracks():
    class FakeDetector:
        def __init__(self):
            self.frames = 0

        def detect(self, _frame):
            self.frames += 1
            if self.frames > 3:
                return []
            return [Detection((600, 400, 800, 800), "person", 0.8)]

    scene = Scene(FakeDetector(), max_misses=1)
    import numpy as np

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(2):
        track = scene.analyze(frame)[0]
    assert not scene.needs_name(track)  # two frames only
    track = scene.analyze(frame)[0]
    assert track.hits == 3 and scene.needs_name(track)
    track.name = "法王"
    assert not scene.needs_name(track)


class _FakeUltralytics:
    """Stands in for the ``ultralytics`` module."""

    class YOLO:
        def __init__(self, path):
            self.path = path
            self.to_calls = []

        def to(self, device):
            self.to_calls.append(device)


class _FakeClip:
    @staticmethod
    def load(*_args, **_kwargs):
        raise AssertionError("CLIP must not be loaded for a fine-tuned detector")


def _detector(tmp_path, classes, monkeypatch):
    import sys

    weights = tmp_path / "avatar.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setitem(sys.modules, "ultralytics", _FakeUltralytics)
    monkeypatch.setitem(sys.modules, "clip", _FakeClip)
    get = {"vision.model": weights.name, "vision.classes": classes}.get
    detector = Detector(get)
    detector.path = weights
    return detector


def test_fine_tuned_weights_load_without_a_class_list(tmp_path, monkeypatch):
    """avatar.pt needs no CLIP vocabulary (the text encoder is never loaded) and no ``vision.classes``."""
    detector = _detector(tmp_path, [], monkeypatch)
    detector.load()
    assert detector.model.path == str(detector.path)


def test_detect_labels_every_box_of_a_fine_tuned_detector_as_person(tmp_path, monkeypatch):
    """avatar.pt has one class with its own training name; every box it finds is a player."""
    detector = _detector(tmp_path, [], monkeypatch)
    detector.load()

    class Box:
        def __init__(self, cls):
            self.cls = [cls]
            self.conf = [0.9]

            class Xyxy(list):
                def tolist(self):
                    return list(self)

            self.xyxy = [Xyxy([10.0, 20.0, 110.0, 220.0])]

    class Result:
        names = {0: "avatar"}

        def __init__(self, *boxes):
            self.boxes = list(boxes)

    detector.model = lambda *_args, **_kwargs: [Result(Box(0))]
    assert detector.detect(None) == [Detection((10.0, 20.0, 110.0, 220.0), "person", 0.9)]


def test_yolo_world_weights_still_use_the_class_list(tmp_path, monkeypatch):
    detector = _detector(tmp_path, ["person", "animal"], monkeypatch)
    calls = []
    monkeypatch.setattr(detector, "_set_classes", lambda model, torch: calls.append(model))
    detector.load()
    assert calls == [detector.model] and detector.classes == ["person", "animal"]


def test_panel_picture_keeps_the_game_resolution():
    """The panel shows the picture large, so a 1920-pixel frame is not shrunk to 960."""
    import cv2
    import numpy as np

    from aisnow.vision import Eyes

    eyes = Eyes.__new__(Eyes)
    eyes._picture_width, eyes._picture_quality = DEFAULTS["vision"]["picture_width"], 90
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    decoded = cv2.imdecode(np.frombuffer(eyes._encode_overlay(frame, []), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (1080, 1920)
    eyes._picture_width = 960
    decoded = cv2.imdecode(np.frombuffer(eyes._encode_overlay(frame, []), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (540, 960)


@pytest.mark.parametrize("angle,height,expect", [
    (60, 0.2, "turn"), (20, 0.2, "walk"), (0, 0.45, "arrived"),
])
def test_control_step_modes(angle, height, expect):
    step = control_step(angle, height, {}, 0.45)
    if expect == "turn":
        # A slow, short turn in place: a full-speed spin blurs the picture before a player is confirmed.
        assert step["look"] == 0.5 and step["forward"] == 0.0
        assert 0 < step["seconds"] <= 0.12
        assert control_step(-angle, height, {}, 0.45)["look"] == -0.5
    elif expect == "walk":
        assert step["forward"] == 1.0 and step["seconds"] > 0
    else:
        assert step["arrived"] and step["seconds"] == 0.0
