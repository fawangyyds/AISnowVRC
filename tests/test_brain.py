import asyncio
import time
import wave
import io
from pathlib import Path

import numpy as np
import pytest

from aisnow import app as app_module
from aisnow.brain import Brain, contains_wake, core_name, parse_mode_command
from aisnow.config import DEFAULTS, Config
from aisnow.memory import Memory
from aisnow.tts import EchoGuard, _resample, split_sentences, wav_to_pcm
from aisnow.vad import VadSegmenter
from aisnow.detector import Track
from aisnow.vision import control_step, track_view

WORDS = DEFAULTS["wake"]["words"]


@pytest.mark.parametrize("text", ["雪儿你好", "学儿你过来", "薛而 过来一下", "雪，你在吗"])
def test_wake_words_and_homophones(text):
    assert contains_wake(text, WORDS)


def test_wake_word_is_required_for_everyone():
    assert not contains_wake("你好呀，今天天气不错", WORDS)
    assert not contains_wake("法王来了", WORDS)
    assert contains_wake("雪儿，法王来了", WORDS)


def test_mode_commands():
    assert parse_mode_command("雪儿开启跟随模式") == "follow"
    assert parse_mode_command("雪儿开启搭讪模式") == "socialize"
    assert parse_mode_command("雪儿，别跟着我了") == "idle"
    assert parse_mode_command("雪儿停下") == "idle"
    assert parse_mode_command("雪儿你好漂亮") is None
    assert core_name("°ʚ法王ɞ°") == "法王"


def test_room_is_busy_rule():
    config = Config(DEFAULTS, None)
    brain = Brain.__new__(Brain)
    brain.cfg = config
    brain.background = __import__("collections").deque(maxlen=12)
    now = time.time()
    assert brain._room_is_busy() is False
    brain.background.extend([(now, "A", "雪儿"), (now, "B", "雪儿"), (now, "A", "雪儿")])
    assert brain._room_is_busy() is True
    # One talkative player is not a lively group conversation.
    brain.background.clear()
    brain.background.extend([(now, "A", "1"), (now, "A", "2"), (now, "A", "3")])
    assert brain._room_is_busy() is False
    # Old chatter does not count.
    brain.background.clear()
    brain.background.extend([(now - 60, "A", "1"), (now - 60, "B", "2"), (now - 60, "A", "3")])
    assert brain._room_is_busy() is False


def test_control_step_orders():
    settings = DEFAULTS["modes"]["follow"]
    # Far to the right: turn in place, a short order so the next picture can correct it.
    turn = control_step(60, 0.2, settings, 0.45)
    assert turn["look"] == settings["turn_speed"] and turn["forward"] == 0.0
    assert 0 < turn["seconds"] <= settings["max_turn_seconds"]
    assert control_step(-60, 0.2, settings, 0.45)["look"] == -settings["turn_speed"]
    # Even a target far to the side is turned to a little at a time (about 20 degrees here),
    # so it cannot swing out of the picture before the next one.
    wide = control_step(170, 0.2, settings, 0.25)
    assert wide["seconds"] == settings["max_turn_seconds"]
    assert wide["seconds"] * wide["look"] * 90 / 0.25 <= 25
    # Roughly ahead: walk and steer a little; run while the box is small.
    walk = control_step(20, 0.1, settings, 0.45)
    assert walk["forward"] == 1.0 and 0 < walk["look"] < 1.0 and walk["run"] is True
    straight = control_step(5, 0.2, settings, 0.45)
    assert straight == {"look": 0.0, "forward": 1.0, "seconds": settings["step_seconds"], "run": False,
                        "arrived": False}
    # Tall enough: close enough to talk; nothing is sent.
    assert control_step(5, 0.45, settings, 0.45) == {"look": 0.0, "forward": 0.0, "seconds": 0.0, "run": False,
                                                     "arrived": True}
    assert control_step(0, 0.45, settings, 0.45)["arrived"] is True


def _track(box, hits=5, name="", track_id=1, cls="person"):
    return Track(track_id, box, cls, 0.6, hits=hits, name=name)


class _FakeEyes:
    """Tracks fixed by the test; ``find`` answers through ``owner``."""

    def __init__(self, tracks=(), owner=None):
        self.tracks = list(tracks)
        self.owner = owner
        self.size = (1920, 1080)
        self.ready = True
        self.seeing = True

    def find(self, _core):
        return self.owner

    def get(self, track_id):
        return next((t for t in self.tracks if t.id == track_id), None)

    def candidates(self):
        return [t for t in self.tracks if t.hits >= 3]

    def view(self, track):
        return track_view(track, 1920, 1080, 108)


class _FakeActions:
    def __init__(self):
        self.calls = []

    async def move(self, look=0.0, forward=0.0, seconds=0.0, run=False):
        self.calls.append(("move", look, forward, seconds, run))

    def cancel_motion(self):
        self.calls.append(("cancel",))


def _moving_brain(mode, eyes):
    brain = Brain.__new__(Brain)
    brain.cfg = Config(DEFAULTS, None)
    brain.mode, brain.eyes, brain.actions = mode, eyes, _FakeActions()
    brain.log = __import__("collections").deque(maxlen=40)
    brain.background = __import__("collections").deque(maxlen=12)
    brain.social_state = "approach"
    brain._approach_started = time.monotonic()
    brain._target_id, brain._last_partner_id, brain._lost = 1, 0, 0
    brain._arrived_streak, brain._arrived, brain._last_note = 0, False, 0.0
    brain.tracking, brain.running = False, True
    return brain


def test_follow_walks_to_the_owner_and_stops():
    # Far away, left of centre: walk and steer left.
    eyes = _FakeEyes(owner=_track((540, 500, 740, 650)))
    brain = _moving_brain("follow", eyes)
    asyncio.run(brain._follow_step())
    assert brain.tracking and brain.actions.calls[0][2] == 1.0 and brain.actions.calls[0][1] < 0
    assert any("找到主人" in line for line in brain.log)
    # Close and centred: stop, and send nothing more.
    eyes.owner = _track((700, 100, 1220, 1000))
    brain.actions.calls.clear()
    asyncio.run(brain._follow_step())
    asyncio.run(brain._follow_step())
    assert brain.actions.calls == [("cancel",)]
    assert any("到了" in line for line in brain.log)


def test_follow_scans_while_the_owner_is_not_in_view():
    eyes = _FakeEyes()
    brain = _moving_brain("follow", eyes)
    asyncio.run(brain._follow_step())
    assert brain.tracking is False
    # A small turn (30 degrees at half speed) that is then held still for a moment.
    settings = DEFAULTS["modes"]["follow"]
    expected = settings["scan_degrees"] / 90.0 * DEFAULTS["osc"]["turn_seconds_per_90"] / 0.5
    assert brain.actions.calls == [("move", 0.5, 0.0, expected, False)]


def test_follow_does_nothing_without_a_game_picture():
    brain = _moving_brain("follow", _FakeEyes(owner=_track((540, 500, 740, 650))))
    brain.eyes.seeing = False

    async def scenario():
        brain._conversing, brain._side_tasks = False, set()
        task = __import__("asyncio").get_running_loop().create_task(brain.mode_loop())
        await __import__("asyncio").sleep(0.35)
        brain.running = False
        await task

    asyncio.run(scenario())
    assert brain.actions.calls == [("cancel",)]


def test_socialize_moves_towards_an_off_centre_target():
    brain = _moving_brain("socialize", _FakeEyes([_track((540, 500, 740, 650))]))
    asyncio.run(brain._socialize_step())
    assert brain.social_state == "approach" and brain._target_id == 1
    assert brain.actions.calls[0][2] == 1.0 and brain.actions.calls[0][1] < 0


def test_socialize_needs_two_close_pictures_before_talking():
    brain = _moving_brain("socialize", _FakeEyes([_track((700, 100, 1220, 1000))]))

    class FakeTTS:
        async def speak(self, _text):
            return True

    brain.tts = FakeTTS()
    brain._side_tasks = set()

    async def scenario():
        # First "arrived" picture: she stops moving, but does not speak yet.
        await brain._socialize_step()
        assert brain.social_state == "approach" and brain.actions.calls == [("cancel",)]
        await brain._socialize_step()
        await asyncio.sleep(0)
        assert brain.social_state == "chat"
        # Stopping twice before speaking, once more when the introduction starts: axes are zero.
        assert brain.actions.calls == [("cancel",)] * 3
        assert any("到了" in line for line in brain.log)

    asyncio.run(scenario())


def test_socialize_waits_for_a_lost_target_then_searches_again():
    brain = _moving_brain("socialize", _FakeEyes())
    asyncio.run(brain._socialize_step())
    assert brain.social_state == "approach" and brain._lost == 1 and brain.actions.calls == []
    # Six more frames without the target: back to searching on the seventh.
    for _ in range(6):
        asyncio.run(brain._socialize_step())
    assert brain.social_state == "search" and brain._last_partner_id == 1
    assert brain.actions.calls == [("cancel",)]


def test_socialize_does_not_cut_into_a_busy_conversation():
    brain = _moving_brain("socialize", _FakeEyes([_track((540, 500, 740, 650))]))
    now = time.time()
    brain.background.extend([(now, "A", "1"), (now, "B", "2"), (now, "A", "3")])
    asyncio.run(brain._socialize_step())
    assert brain.social_state == "search" and brain.actions.calls == [("cancel",)]
    asyncio.run(brain._socialize_step())
    # Still only looking: one small scan, never an approach.
    settings = DEFAULTS["modes"]["follow"]
    scan = settings["scan_degrees"] / 90.0 * DEFAULTS["osc"]["turn_seconds_per_90"] / 0.5
    assert brain.social_state == "search"
    assert brain.actions.calls == [("cancel",), ("move", 0.5, 0.0, scan, False)]


# -- memory ------------------------------------------------------------------

def _memory(tmp_path):
    return Memory(tmp_path / "mem", auto_summarize_chars=40, keep_recent_turns=1)


def test_memory_clear_and_summarize(tmp_path):
    memory = _memory(tmp_path)
    memory.clear()
    calls = []

    async def chat(system, user):
        calls.append(user)
        return "法王喜欢下雪天"

    memory.add("说话人1", "雪儿，我喜欢下雪天", '{"text":"好呀"}')
    memory.add("说话人2", "雪儿你好", '{"text":"你好"}')
    assert memory.needs_auto_summary() is False
    memory.add("说话人2", "雪儿，我们明天去雪山镇吧", '{"text":"好，明天见"}')
    assert memory.needs_auto_summary() is True
    asyncio.run(memory.summarize(chat, keep_recent_turns=1))
    assert memory.summary == "法王喜欢下雪天" and len(memory.entries) == 1
    assert "明天去雪山镇" not in calls[0] and "下雪天" in calls[0]
    memory.add("说话人2", "雪儿再见", '{"text":"再见"}')
    asyncio.run(memory.summarize(chat, 0))
    assert memory.entries == [] and memory.summary
    memory.clear()
    assert memory.entries == [] and memory.summary == "" and not memory._entries_file.exists()


# -- tts ---------------------------------------------------------------------

def test_split_sentences():
    assert split_sentences("你好呀！我是雪儿。今天过得怎么样？") == ["你好呀！", "我是雪儿。", "今天过得怎么样？"]
    assert split_sentences("[happy] 哈哈😀") == ["哈哈"]
    long = "这是一段很长很长的话" * 10
    pieces = split_sentences(long)
    assert all(len(p) <= 60 for p in pieces) and "".join(pieces) == long
    assert split_sentences("") == []


def test_wav_decode_and_resample():
    audio = np.sin(np.linspace(0, 800, 4800)).astype(np.float32)
    pcm = (audio * 16000).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(pcm)
    out = wav_to_pcm(buffer.getvalue(), 24000)
    assert out is not None and abs(len(out) - 2400) <= 2
    assert wav_to_pcm(b"not a wav", 24000) is None


def test_resample_follows_the_device_rate():
    # One second of a 440 Hz tone at 24 kHz, played on a 48 kHz device.
    audio = np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000).astype(np.float32)
    pcm = np.frombuffer(_resample(audio, 24000, 48000, 1.0), "<i2")
    assert pcm.size == 48000 and int(np.abs(pcm.astype(np.int32)).max()) > 32000
    assert _resample(audio, 24000, 24000, 0.5) != _resample(audio, 24000, 24000, 1.0)


def test_echo_guard():
    guard = EchoGuard()
    guard.spoken("大家好，我是雪儿。")
    assert guard.is_echo("大家好我是雪儿") is True
    assert guard.is_echo("雪儿你今天过得怎么样") is False


# -- vad ---------------------------------------------------------------------

def test_vad_emits_one_utterance_per_burst():
    found = []
    vad = VadSegmenter(found.append, threshold=0.01, silence_ms=150, min_speech_ms=90, max_utterance_ms=5000,
                       preroll_ms=0)
    speech = (np.sin(np.linspace(0, 3000, 16000)) * 8000).astype(np.int16)
    silence = np.zeros(1600, dtype=np.int16)
    for offset in range(0, 16000, 1600):
        vad.feed(speech[offset:offset + 1600])
    for _ in range(4):
        vad.feed(silence)
    assert len(found) == 1 and found[0].pcm.size >= 16000 - 480
    for _ in range(6):
        vad.feed(silence)
    assert len(found) == 1


def test_vad_ignores_a_click():
    found = []
    vad = VadSegmenter(found.append, threshold=0.01, silence_ms=150, min_speech_ms=120, max_utterance_ms=5000,
                       preroll_ms=0)
    vad.feed((np.ones(480) * 20000).astype(np.int16))
    for _ in range(12):
        vad.feed(np.zeros(480, dtype=np.int16))
    assert found == []


# -- config + panel ------------------------------------------------------------

def test_config_apply_ignores_secret_echo_and_unknown_keys(tmp_path):
    config = Config(DEFAULTS, tmp_path / "config.yml")
    config.data["llm"]["api_key"] = "sk-secret"
    assert config.apply({"llm": {"api_key": None, "model": "qwen-max", "nope": 1}}) == ["llm.model"]
    assert config.get("llm.model") == "qwen-max" and config.get("llm.api_key") == "sk-secret"
    assert config.apply({"llm": {"api_key": "sk-new"}}) == ["llm.api_key"]
    masked = config.masked()
    assert masked["llm"]["api_key"] is None
    config.save()
    reloaded = Config.load(config.path)
    assert reloaded.get("llm.api_key") == "sk-new" and reloaded.get("llm.model") == "qwen-max"


def _app(tmp_path):
    data = __import__("copy").deepcopy(DEFAULTS)
    data["llm"]["api_key"] = "sk-secret"
    data["memory"]["dir"] = str(tmp_path / "mem")
    data["panel"]["port"] = 0
    config = Config(data, tmp_path / "config.yml")
    return app_module.App(config)


def test_panel_endpoints(tmp_path):
    app = _app(tmp_path)
    try:
        get = app.handle_panel("GET", "config", None)
        assert get["llm"]["api_key"] is None and get["llm"]["api_key_set"] is True
        assert app.handle_panel("POST", "config", {"llm": {"api_key": "sk-panel", "model": "qwen3.8-flash"}})["ok"]
        assert app.config.get("llm.api_key") == "sk-panel"
        assert Config.load(app.config.path).get("llm.api_key") == "sk-panel"
        status = app.handle_panel("GET", "status", None)
        assert status["mode"] == "follow" and status["memory"]["entries"] == 0
        assert app.handle_panel("POST", "mode", {"mode": "idle"})["ok"]
        app.loop.run_until_complete(asyncio.sleep(0))
        assert app.brain.mode == "idle"
        assert app.handle_panel("POST", "mode", {"mode": "fly"})["ok"] is False
        app.memory.add("说话人1", "雪儿你好", '{"text":"你好"}')
        assert app.handle_panel("POST", "memory/clear", {})["ok"] and app.memory.entries == []
        assert "sk-secret" not in str(app.handle_panel("GET", "status", None))
    finally:
        app.loop.run_until_complete(app.llm.close())
        app.loop.run_until_complete(app.tts.close())
        app.loop.close()
