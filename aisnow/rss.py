"""Registry of simple web APIs the model may consult (section ``rss`` in the configuration).

Each entry has a name, a URL, a method and a list of parameters, for example::

    rss:
      weather:
        url: https://uapis.cn/api/v1/misc/weather
        method: get
        description: 查询某个地区今天的天气
        params:
          - name: city
            description: 地区名，例如 武汉
            required: true

The model cannot make requests itself. The entries are handed to it as callable
tools; when it asks for one, ``RSS.call`` performs the request locally and the
answer is fed back to the model, which then puts it into words.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: Longer answers are cut here before they go to the model.
MAX_RESULT_CHARS = 800
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
INSTRUCTION = (
    "【可查询的实时信息】你可以调用工具获取时间、天气这类信息。有人问到这些时，必须直接调用对应的工具，"
    "再用工具返回的结果用口语回答；不要只说“我去查一下”“稍等”而不调用工具。"
    "工具没有返回结果就直说现在查不到。不要凭空编造时间和天气。"
)
# Sent to the model when it announced a lookup but called nothing.
NUDGE = "（系统提示：请直接调用工具查询上面的问题，不要只回答要去查。）"


class Source:
    """One API: fixed URL and method, a few named parameters."""

    def __init__(self, name: str, raw: Dict[str, Any]):
        if not _NAME.match(name):
            raise ValueError(f"resource name {name!r} must be letters, digits, '-' or '_'")
        if not isinstance(raw, dict):
            raise ValueError(f"resource {name!r} must be a mapping")
        self.name = name
        self.url = str(raw.get("url") or "").strip()
        self.method = str(raw.get("method") or "get").strip().lower()
        self.description = str(raw.get("description") or "").strip()
        self.headers = {str(k): str(v) for k, v in (raw.get("headers") or {}).items()}
        self.timeout = float(raw.get("timeout_seconds") or 10)
        self.keywords = [str(word) for word in (raw.get("keywords") or [])]
        self.params: List[Dict[str, str]] = []
        for item in raw.get("params") or []:
            if isinstance(item, str):
                item = {"name": item}
            if isinstance(item, dict) and str(item.get("name") or "").strip():
                self.params.append({"name": str(item["name"]).strip(),
                                    "description": str(item.get("description") or "").strip(),
                                    "required": bool(item.get("required"))})
        if not self.url.startswith(("http://", "https://")):
            raise ValueError(f"resource {name!r} needs an http(s) url")
        if self.method not in ("get", "post"):
            raise ValueError(f"resource {name!r}: method must be get or post")

    def schema(self) -> Dict[str, Any]:
        """The entry as an OpenAI function-calling tool description."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or self.name,
                "parameters": {
                    "type": "object",
                    "properties": {p["name"]: {"type": "string", "description": p["description"] or p["name"]}
                                    for p in self.params},
                    "required": [p["name"] for p in self.params if p["required"]],
                },
            },
        }

    def check(self, arguments: Dict[str, Any]) -> Optional[str]:
        """Why the call cannot be made, or None when it can."""
        missing = [p["name"] for p in self.params if p["required"] and not str(arguments.get(p["name"]) or "").strip()]
        if missing:
            return f"缺少必需的参数：{'、'.join(missing)}"
        return None

    def request(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, str], Optional[Dict[str, Any]]]:
        """``(url, query, body)`` with only the declared parameters, as strings."""
        values = {p["name"]: str(arguments[p["name"]]) for p in self.params if arguments.get(p["name"]) is not None}
        return self.url, (values if self.method == "get" else {}), (values if self.method == "post" else None)


def _as_arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class RSS:
    """Reads the ``rss`` section live from the configuration and runs the requests."""

    def __init__(self, config):
        self.config = config
        self._client = None

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def sources(self) -> Dict[str, Source]:
        found: Dict[str, Source] = {}
        for name, raw in (self.config.get("rss") or {}).items():
            try:
                source = Source(str(name), raw if isinstance(raw, dict) else {})
            except ValueError as exc:
                logger.warning("rss: %s", exc)
                continue
            if isinstance(raw, dict) and raw.get("enabled", True) is False:
                continue
            found[source.name] = source
        return found

    def schemas(self) -> List[Dict[str, Any]]:
        return [source.schema() for source in self.sources().values()]

    def wanted(self, text: str) -> Optional[str]:
        """The source whose keyword appears in the player's line, if any (used to notice a missed lookup)."""
        probe = (text or "").lower()
        for source in self.sources().values():
            if any(word and word.lower() in probe for word in source.keywords):
                return source.name
        return None

    async def call(self, name: str, arguments: Any) -> str:
        """Run one request; the answer text for the model (a short reason when it failed)."""
        sources = self.sources()
        source = sources.get(str(name))
        if source is None:
            return f"没有名为 {name} 的资源。可用：" + "、".join(sources) if sources else "没有可用的资源"
        arguments = _as_arguments(arguments)
        problem = source.check(arguments)
        if problem:
            return problem
        url, query, body = source.request(arguments)
        try:
            status, text = await self._fetch(source, url, query, body)
        except Exception as exc:
            logger.warning("rss %s failed: %s", name, exc)
            return f"请求失败（{type(exc).__name__}），请告诉对方现在查不到。"
        if status >= 400:
            return f"接口返回 HTTP {status}，请告诉对方现在查不到。"
        return text[:MAX_RESULT_CHARS]

    async def _fetch(self, source: Source, url: str, query: Dict[str, str], body: Optional[Dict[str, Any]]):
        # trust_env=False: these are domestic services reached directly, not through a system proxy.
        import httpx

        if self._client is None:
            self._client = httpx.AsyncClient(trust_env=False)
        response = await self._client.request(source.method.upper(), url, params=query, json=body,
                                              headers=source.headers, timeout=source.timeout)
        return response.status_code, response.text
