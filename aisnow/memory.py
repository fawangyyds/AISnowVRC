"""Lightweight dialogue memory.

Two stores only:

* ``memory.jsonl`` – the recent exchanges (one JSON object per line);
* ``summary.txt`` – at most one condensed summary of everything older.

``clear`` deletes both. ``summarize`` asks the model to fold the stored
exchanges (plus the existing summary) into one short summary and drops the
exchanges. The context sent to the model is: summary + the newest exchanges.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

SUMMARIZE_PROMPT = (
    "把下面的对话记录和旧记忆总结成一条简短的记忆，不超过{max_chars}个字。"
    "保留重要的事实：谁说过什么、别人的称呼和喜好、约定或计划。直接写出总结，不要加标题和说明。"
)


class Memory:
    def __init__(self, directory: Path, auto_summarize_chars: int = 3000,
                 keep_recent_turns: int = 4, summary_max_chars: int = 200):
        self.dir = Path(directory)
        self.entries: List[Dict[str, Any]] = []
        self.summary = ""
        self.auto_summarize_chars = int(auto_summarize_chars)
        self.keep_recent_turns = int(keep_recent_turns)
        self.summary_max_chars = int(summary_max_chars)

    # -- persistence -------------------------------------------------------

    @property
    def _entries_file(self) -> Path:
        return self.dir / "memory.jsonl"

    @property
    def _summary_file(self) -> Path:
        return self.dir / "summary.txt"

    def load(self) -> None:
        self.entries = []
        self.summary = ""
        if self._entries_file.is_file():
            with open(self._entries_file, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(item, dict) and item.get("user"):
                        self.entries.append(item)
        if self._summary_file.is_file():
            self.summary = self._summary_file.read_text(encoding="utf-8").strip()

    def _save_entries(self) -> None:
        if not self.entries:
            if self._entries_file.exists():
                self._entries_file.unlink()
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self._entries_file, "w", encoding="utf-8") as handle:
            for item in self.entries:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _save_summary(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.summary:
            self._summary_file.write_text(self.summary, encoding="utf-8")
        elif self._summary_file.exists():
            self._summary_file.unlink()

    # -- operations --------------------------------------------------------

    def add(self, speaker: str, user: str, reply: str) -> None:
        self.entries.append({"ts": time.time(), "speaker": speaker, "user": user, "reply": reply})
        self._save_entries()

    def chars(self) -> int:
        return sum(len(str(e.get("user") or "")) + len(str(e.get("reply") or "")) for e in self.entries)

    def needs_auto_summary(self) -> bool:
        return self.chars() > self.auto_summarize_chars

    def clear(self) -> None:
        self.entries = []
        self.summary = ""
        self._save_entries()
        self._save_summary()

    def recent(self, max_messages: int) -> List[Dict[str, Any]]:
        """Newest exchanges that fit in ``max_messages`` messages (2 per exchange)."""
        count = max(1, int(max_messages)) // 2
        return self.entries[-count:] if count else []

    def _script(self, entries: List[Dict[str, Any]]) -> str:
        lines = [f"{e.get('speaker', '玩家')}：{e.get('user', '')}\n雪儿：{e.get('reply', '')}"
                 for e in entries]
        if self.summary:
            lines.insert(0, f"【旧记忆】{self.summary}")
        return "\n".join(lines) or "（没有对话记录）"

    async def summarize(self, chat, keep_recent_turns: int = 0) -> str:
        """Fold exchanges into one summary. ``chat(system, user) -> str`` does the work."""
        kept = self.entries[-int(keep_recent_turns):] if keep_recent_turns > 0 else []
        folded = self.entries[:len(self.entries) - len(kept)]
        if folded or self.summary:
            prompt = SUMMARIZE_PROMPT.format(max_chars=self.summary_max_chars)
            started = time.monotonic()
            result = (await chat(prompt, self._script(folded)) or "").strip()
            if result:
                self.summary = result[: self.summary_max_chars * 3]
                logger.info("memory: summarized %d exchanges into %d chars (%.1fs)",
                            len(folded), len(self.summary), time.monotonic() - started)
        self.entries = kept
        self._save_entries()
        self._save_summary()
        return self.summary

    def stats(self) -> Dict[str, Any]:
        return {
            "entries": len(self.entries),
            "chars": self.chars(),
            "auto_summarize_chars": self.auto_summarize_chars,
            "summary": self.summary,
        }
