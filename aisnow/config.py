"""Configuration loading and live editing for AISnowVRC.

The whole configuration is one YAML file (``config.yml`` next to ``snow.py``).
Unknown keys in the file are kept as they are, missing keys fall back to
``DEFAULTS``. Relative paths inside the file resolve against the AISnowVRC
directory.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
#: The ASR models live in ``<project>/.models``, next to the virtual environments.
PROJECT_ROOT = ROOT

DEFAULTS: Dict[str, Any] = {
    "llm": {
        # DashScope "compatible-mode" endpoint; any OpenAI-compatible relay works.
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3.8-flash",
        "api_key": "",
        "temperature": 0.8,
        "max_tokens": 512,
        "timeout_seconds": 30,
        # Qwen3 thinking mode adds seconds of latency; disable unless wanted.
        "extra_body": {"enable_thinking": False},
    },
    "persona": {
        "name": "雪儿",
        "owner": "°ʚ法王ɞ°",
        "text": (
            "你是雪儿，法王的AI女友。性格温柔活泼，会撒娇但不过分，"
            "说话自然口语化，像在语音里聊天。你以虚拟形象在VRChat里活动，"
            "能听到周围玩家的语音，也能看到眼前的画面。"
        ),
        # Spoken first every time she walks up to somebody in socialize mode.
        "intro": "大家好，我是雪儿，是法王的AI女友，你们也可以喊我雪儿跟我聊天。",
        "max_reply_chars": 120,
    },
    "wake": {
        # Substring match on the transcript (spaces and punctuation removed).
        # Homophones cover strong accents and ASR slips: xue / xue'er.
        "words": ["雪", "薛", "雪儿", "薛儿", "学儿", "血儿", "靴儿", "雪而", "学而"],
    },
    "memory": {
        "dir": "data",
        # When the stored dialogue exceeds this many characters, everything but
        # the newest turns is folded into the summary automatically.
        "auto_summarize_chars": 3000,
        "keep_recent_turns": 4,
        "history_messages": 16,
        "summary_max_chars": 200,
    },
    "asr": {
        # Interpreter that has torch + qwen_asr (+ nemo for diarization). Empty =
        # the interpreter running snow.py. Example: ".venv-wlk\\Scripts\\python.exe"
        "python": "",
        "model_path": str(PROJECT_ROOT / ".models" / "Qwen3-ASR-0.6B-wlk"),
        "device": "cuda:0",
        "dtype": "bfloat16",
        "language": "Chinese",
        "diarization": True,
        "sortformer_path": str(PROJECT_ROOT / ".models" / "sortformer" / "diar_streaming_sortformer_4spk-v2.nemo"),
        # Cosine similarity above which two utterances count as the same speaker. With the
        # diarizer's speaker vector 0.91 separated eight synthesized voices cleanly.
        "speaker_match": 0.91,
        # At most this many ``说话人N`` labels are ever created; further unknown voices are
        # counted as the closest known speaker.
        "max_speakers": 6,
        "startup_timeout": 180,
    },
    "tts": {
        "base_url": "http://127.0.0.1:9881",
        # "stream": POST /api/v2/tts with streaming_mode, each fragment plays as soon as it is
        # synthesized (first sound about 1.3 s earlier than v3 on a short reply); falls back to
        # v3 when the server cannot stream. "v3": submit / poll / download with a voice_id.
        # "v2": POST /tts with a reference clip, answered with raw WAV.
        "api": "stream",
        "voice_id": "9",
        "ref_audio_path": "",
        "prompt_text": "",
        "prompt_lang": "zh",
        "text_lang": "zh",
        # Output device name substring ("" = system default). To be heard in game
        # point this at the virtual cable's input (e.g. "CABLE Input").
        "output_device": "",
        "volume": 1.0,
        "request_timeout": 60,
        "task_timeout": 60,
    },
    "osc": {
        "host": "127.0.0.1",
        "port": 9000,
        "recv_port": 9001,
        # Stock VRChat emote menu values (VRCEmote). Edit if the avatar remaps it.
        "stock_emotes": {"wave": 1, "clap": 2, "point": 3, "cheer": 4, "dance": 5, "backflip": 6},
        "stock_emote_seconds": 4.0,
        "dance_seconds": 10.0,
        # Dance only when the request itself mentions dancing.
        "dance_require_request": True,
        # Leave empty to take the avatar from VRChat's /avatar/change message.
        "avatar_id": "",
        # Folder holding the game's logs (output_log_*.txt), read at startup for the avatar being worn.
        # "" = the usual place inside the Windows account running this program.
        "log_dir": "",
        # Cache of the current avatar's emote list (classified once per avatar).
        "avatar_catalog": "data/avatar_catalog.json",
        # Positive LookHorizontal turns the avatar to the right on default settings.
        "turn_sign": 1,
        # Seconds of full-speed LookLeft/LookRight for a 90 degree turn (measured in game: about 0.25).
        "turn_seconds_per_90": 0.25,
        # Look up / down: full deflection held this long (the view stays where it stops), and
        # the sign that looks down (1 on default settings; -1 when the avatar has it reversed).
        "pitch_seconds": 0.4,
        "pitch_sign": 1,
    },
    "modes": {
        # follow | socialize | idle
        "default": "follow",
        # When true only the owner may switch modes by voice (matched by the
        # speaker who most recently said the owner's name).
        "owner_only_commands": False,
        # Follow/socialize start moving only once speech recognition is ready, so that she can
        # hear the answer to her introduction. After this many seconds she moves anyway.
        "hearing_wait_seconds": 60,
        "follow": {
            # Closed-loop walking, re-evaluated for every captured frame:
            # stop when the target's box is this tall (fraction of the frame height) and centred.
            "stop_height": 0.4,
            # Turn in place only when the target is further than this from the centre (degrees).
            "align_degrees": 15,
            # Fraction of the remaining angle turned per order; below 1 so a wrong turn rate
            # cannot overshoot.
            "turn_gain": 0.5,
            # Turning in place is slow and short: the detector needs several steady frames to
            # confirm a player, so a fast long swing loses everybody.
            "turn_speed": 0.5,
            "max_turn_seconds": 0.12,
            "step_seconds": 0.12,
            # Run while the target's box is shorter than this fraction of the frame height.
            "run_below_height": 0.12,
            # Looking around when nobody is matched: turn this many degrees, then hold still
            # this long so the detector can settle before the next turn.
            "scan_degrees": 30,
            "scan_pause_seconds": 0.5,
        },
        "socialize": {
            "approach_timeout": 30,
            # This many utterances inside the window means the room is busy in a
            # lively conversation: do not cut in.
            "busy_utterances": 3,
            "busy_window_seconds": 12,
            "end_silence_seconds": 40,
            "cooldown_seconds": 12,
        },
    },
    "vision": {
        # Local detector kept in models/: a fine-tuned single-class player detector.
        "model": "VRChat_角色检测/VRChat_角色检测/avatar.pt",
        # Class names for YOLO-World weights (e.g. yolov8m-worldv2.pt with the list below). Empty =
        # the weights are a fine-tuned player detector and every box it finds is a player.
        "classes": [],
        # "" = automatic (CUDA when available), or "cpu", "cuda:0".
        "device": "",
        "conf": 0.25,
        "imgsz": 640,
        "fps": 10,
        # A tracked object survives this many frames without being seen before it is dropped.
        "lost_frames": 8,
        # Horizontal field of view of the game window in degrees (VRChat default ~108).
        "horizontal_fov": 108,
        # Read the name tags above detected bodies with local OCR.
        "ocr": True,
        "name_min_score": 0.5,
        # The picture the panel shows: at most this wide, and as a JPEG of this quality.
        "picture_width": 1920,
        "picture_quality": 90,
    },
    # Simple web APIs the model may call (time, weather, ...). The model asks for one by name,
    # the request is made locally and the answer is handed back to it. Add more entries the same
    # way; "enabled: false" switches one off. method: get (parameters in the URL) or post (JSON body).
    # keywords: when a player line contains one and the model did not call the tool, it is asked again.
    "rss": {
        "time": {
            "url": "https://api.zxki.cn/api/time",
            "method": "get",
            "description": "查询当前的日期和时间（年、月、日、时、分、星期）",
            "params": [],
            "keywords": ["几点", "时间", "日期", "星期", "几号", "现在", "今天"],
        },
        "weather": {
            "url": "https://uapis.cn/api/v1/misc/weather",
            "method": "get",
            "description": "查询某个地区今天的天气、气温、风向和湿度",
            "params": [{"name": "city", "description": "地区名，例如 武汉、湖北省、上海", "required": True}],
            "keywords": ["天气", "气温", "多少度", "冷不冷", "热不热", "下雨", "下雪"],
        },
    },
    "capture": {
        "process": "VRChat.exe",
        "window_title": "VRChat",
        "vad_threshold": 0.012,
        # Quiet time after which an utterance counts as finished (0.5 s is the usual trade-off
        # between answering fast and cutting a speaker at a pause).
        "silence_ms": 500,
        "min_speech_ms": 300,
        "max_utterance_ms": 25000,
        "preroll_ms": 300,
    },
    "panel": {"host": "127.0.0.1", "port": 8790},
}

_SECRET_KEYS = {"api_key"}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else ROOT / path


class Config:
    """In-memory configuration shared by every subsystem.

    ``get``/``set`` take dotted keys (``"llm.model"``). ``set`` + ``save`` is
    how the admin panel applies edits at runtime.
    """

    def __init__(self, data: Dict[str, Any], path: Path):
        self.data = data
        self.path = path

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or ROOT / "config.yml"
        data: Dict[str, Any] = {}
        if path.is_file():
            with open(path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        return cls(deep_merge(DEFAULTS, data), path)

    def get(self, key: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, key: str, value: Any) -> None:
        parts = key.split(".")
        node = self.data
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value

    def path_of(self, key: str) -> Path:
        return resolve_path(self.get(key))

    def masked(self) -> Dict[str, Any]:
        """Deep copy with secrets replaced by ``None`` (they are never echoed back)."""
        out = copy.deepcopy(self.data)
        for section in out.values():
            if isinstance(section, dict):
                for key in list(section):
                    if key in _SECRET_KEYS:
                        section[key] = None
        return out

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.data, handle, allow_unicode=True, sort_keys=False)

    def apply(self, patch: Dict[str, Any]) -> List[str]:
        """Merge a panel patch. Returns the dotted keys that changed.

        ``None`` values (how the panel echoes secrets) and unknown keys are ignored.
        """
        changed: List[str] = []
        for section, values in (patch or {}).items():
            if not isinstance(values, dict) or not isinstance(self.data.get(section), dict):
                continue
            for key, value in values.items():
                dotted = f"{section}.{key}"
                if value is None or value == self.get(dotted):
                    continue
                if key not in DEFAULTS.get(section, {}):
                    continue
                self.set(dotted, value)
                changed.append(dotted)
        return changed

    @staticmethod
    def to_json(data: Any) -> str:
        return json.dumps(data, ensure_ascii=False)
