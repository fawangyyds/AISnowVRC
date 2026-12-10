import asyncio
import json

import pytest

from aisnow.config import DEFAULTS, Config
from aisnow.llm import LLM, parse_reply
from aisnow.rss import RSS


def _config():
    return Config(json.loads(json.dumps(DEFAULTS)), None)


class _Transport:
    """Records the last request and answers with a fixed status and text."""

    def __init__(self, status=200, text='{"temperature": 3}'):
        self.status, self.text, self.last = status, text, None

    async def __call__(self, source, url, query, body):
        self.last = (source.method, url, query, body)
        return self.status, self.text


def test_sources_come_from_the_configuration_and_become_tools():
    rss = RSS(_config())
    assert set(rss.sources()) == {"time", "weather"}
    schema = rss.schemas()[1]["function"]
    assert schema["name"] == "weather" and schema["parameters"]["required"] == ["city"]
    assert schema["parameters"]["properties"]["city"]["type"] == "string"


def test_post_sources_send_their_parameters_as_body():
    config = _config()
    config.set("rss.echo", {"url": "https://example.invalid/echo", "method": "post", "params": ["text"]})
    source = RSS(config).sources()["echo"]
    assert source.request({"text": "你好", "extra": 1}) == ("https://example.invalid/echo", {}, {"text": "你好"})


def test_bad_entries_are_skipped_not_fatal(caplog):
    config = _config()
    config.set("rss.ftp", "https://example.invalid")
    config.set("rss.nourl", {"method": "get"})
    config.set("rss.bad method", {"url": "https://example.invalid", "method": "delete"})
    config.set("rss.off", {"url": "https://example.invalid", "enabled": False})
    assert set(RSS(config).sources()) == {"time", "weather"}


def test_get_request_puts_arguments_in_the_url_and_returns_the_answer():
    rss = RSS(_config())
    transport = _Transport()
    rss._fetch = transport
    answer = asyncio.run(rss.call("weather", '{"city": "武汉"}'))
    assert json.loads(answer) == {"temperature": 3}
    assert transport.last == ("get", DEFAULTS["rss"]["weather"]["url"], {"city": "武汉"}, None)


def test_failures_are_reported_to_the_model_as_text():
    rss = RSS(_config())
    transport = _Transport(status=503)
    rss._fetch = transport
    assert "HTTP 503" in asyncio.run(rss.call("time", {}))
    assert asyncio.run(rss.call("weather", {})).startswith("缺少必需的参数：city")
    assert asyncio.run(rss.call("nope", {})).startswith("没有名为 nope")


def test_long_answers_are_cut():
    rss = RSS(_config())
    rss._fetch = _Transport(text="x" * 5000)
    assert len(asyncio.run(rss.call("time", {}))) == 800


def test_chat_returns_text_and_tool_calls(monkeypatch):
    message = {"content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "武汉"}'}}]}

    async def fake(self, messages, tools, max_tokens, timeout):
        return message["content"], message["tool_calls"]

    monkeypatch.setattr(LLM, "_complete", fake)
    config = _config()
    text, calls = asyncio.run(LLM(config).chat("系统", [{"role": "user", "content": "武汉天气"}],
                                             tools=[{"type": "function", "function": {}}]))
    assert text is None and calls[0]["function"]["name"] == "weather"


def test_chat_falls_back_when_the_rejects_tools(monkeypatch):
    """A relay that answers 400 to the tools field must still answer a plain request."""

    seen = []

    async def fake(self, messages, tools, max_tokens, timeout):
        seen.append(bool(tools))
        if tools:
            raise RuntimeError("HTTP 400 unknown field: tools")
        return "好的", []

    monkeypatch.setattr(LLM, "_complete", fake)
    text, calls = asyncio.run(LLM(_config()).chat("系统", [{"role": "user", "content": "你好"}],
                                             tools=[{"type": "function", "function": {}}]))
    assert text == "好的" and calls == [] and seen == [True, False]


def test_brain_feeds_tool_results_back_to_the_model():
    from aisnow import brain as brain_module

    class FakeLLM:
        def __init__(self):
            self.requests = []

        async def chat(self, system, messages, tools=None):
            self.requests.append((tools is not None, messages))
            if len(self.requests) == 1:
                return None, [{"id": "c1", "type": "function", "function": {
                    "name": "time", "arguments": "{}"}}]
            return '{"text": "现在是半夜。", "emote": 0, "action": "none"}', []

    class FakeRSS:
        def __init__(self):
            self.calls = []

        def schemas(self):
            return [{"type": "function", "function": {"name": "time"}}]

        async def call(self, name, arguments):
            self.calls.append((name, arguments))
            return '{"hour": 0}'

    class FakeTTS:
        async def speak(self, text):
            brain.tts_spoken = text

    brain = brain_module.Brain.__new__(brain_module.Brain)
    class FakeMemory:
        summary = ""

        def recent(self, _limit):
            return []

        def add(self, *_args):
            pass

        def needs_auto_summary(self):
            return False

    brain.cfg, brain.llm, brain.rss, brain.tts = _config(), FakeLLM(), FakeRSS(), FakeTTS()
    brain.memory = FakeMemory()
    brain.actions = brain_module.Actions.__new__(brain_module.Actions)
    brain.actions.cancel_motion = lambda: None
    async def run(reply, user):
        pass

    brain.actions.run = run
    brain.actions.emote_names = lambda: []
    brain.actions.action_names = lambda: []
    brain.actions.stock_emotes = {}
    brain.log = __import__("collections").deque(maxlen=40)
    brain.last_reply = ""

    async def scenario():
        await brain._turn([("玩家", "雪儿，现在几点了", 0)])
        assert brain.tts_spoken == "现在是半夜。"
        assert brain.rss.calls == [("time", "{}")]

    asyncio.run(scenario())
    first, second = brain.llm.requests[0][1], brain.llm.requests[1][1]
    assert brain.llm.requests[0][0] and not brain.llm.requests[1][0]
    assert second[-2]["tool_calls"][0]["id"] == "c1"
    assert second[-1] == {"role": "tool", "tool_call_id": "c1", "content": '{"hour": 0}'}


def test_wanted_matches_player_lines_by_keyword():
    rss = RSS(_config())
    assert rss.wanted("雪儿，现在几点了？") == "time"
    assert rss.wanted("今天湖北省的天气怎么样") in ("time", "weather")
    assert rss.wanted("雪儿你好呀") is None


def test_brain_asks_again_when_the_model_only_says_it_will_look():
    """“好嘞，我查一下” with no tool call must not be the final answer to a time question."""
    from collections import deque

    from aisnow import brain as brain_module

    class FakeLLM:
        def __init__(self):
            self.requests = []

        async def chat(self, system, history, tools=None):
            self.requests.append(len(history))
            if len(self.requests) == 1:
                return '{"text":"好嘞，我查一下哦～","emote":0,"action":"none"}', []
            if len(self.requests) == 2:
                return "", [{"id": "c1", "type": "function", "function": {"name": "time", "arguments": "{}"}}]
            return '{"text":"现在是三点。","emote":0,"action":"none"}', []

    class FakeRSS:
        def schemas(self):
            return [{"type": "function", "function": {"name": "time"}}]

        def wanted(self, text):
            return "time" if "几点" in text else None

        async def call(self, name, arguments):
            return '{"hour": 3}'

    brain = brain_module.Brain.__new__(brain_module.Brain)
    brain.cfg, brain.llm, brain.rss = _config(), FakeLLM(), FakeRSS()
    brain.actions = brain_module.Actions.__new__(brain_module.Actions)
    brain.actions.cancel_motion = lambda: None
    ran = []

    async def run(reply, user):
        ran.append(reply)

    brain.actions.run = run
    brain.actions.emote_names = lambda: []
    brain.actions.action_names = lambda: []
    brain.actions.stock_emotes = {}
    brain.log, brain.last_reply = deque(maxlen=40), ""
    memory = type("Memory", (), {"summary": "", "recent": lambda self, limit: [],
                                 "needs_auto_summary": lambda self: False})()
    memory.add = lambda *args: None
    brain.memory = memory
    spoken = []
    brain.tts = type("TTS", (), {"speak": lambda self, text: asyncio.sleep(0, result=spoken.append(text))})()
    asyncio.run(brain._turn([("玩家", "雪儿，现在几点了？", 0)]))
    assert spoken == ["现在是三点。"]
    assert brain.llm.requests == [1, 3, 5]


def test_reply_format_survives_a_tool_round():
    reply = parse_reply('{"text": "武汉今天 3 度。", "emote": 0, "action": "none"}')
    assert reply.text == "武汉今天 3 度。" and reply.action == "none"
