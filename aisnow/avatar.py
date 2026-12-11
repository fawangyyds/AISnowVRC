"""Avatar emote catalog: read VRChat's parameter dump and classify the emotes.

VRChat writes one JSON dump per avatar under
``%USERPROFILE%/AppData/LocalLow/VRChat/VRChat/OSC/usr_*/Avatars/avtr_*.json``
(the file has a UTF-8 BOM). It lists parameter names and types but not their
meaning, so the names are classified once by the LLM and cached in
``data/avatar_catalog.json`` keyed by avatar id + parameter hash. The stock
VRCEmote gestures (wave, dance, ...) work on every avatar and are added by
``Actions``; this catalog only holds the avatar-specific extras.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_AVTR_RE = re.compile(r"avtr_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def osc_root() -> Path:
    return Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat" / "OSC"


#: The game writes "Saving Avatar Data" only for its local player's avatar; other players' avatars
#: are only loaded.
_WORN_AVATAR = re.compile(r"Saving Avatar Data:(" + _AVTR_RE.pattern + r")", re.I)


def log_root() -> Path:
    """The game's log folder inside the Windows account that runs this program (as ``osc_root``)."""
    return Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat"


def worn_avatar_id(log_dir: str = "") -> Optional[str]:
    """The avatar the game put on its local player last, read from the newest game log.

    VRChat announces an avatar change on OSC only at the moment of the switch, and it does not
    rewrite the parameter dump of an avatar that was worn before, so a program started
    afterwards finds the current avatar only here.
    """
    root = Path(log_dir).expanduser() if log_dir else log_root()
    try:
        logs = sorted(root.glob("output_log_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    if not logs:
        return None
    found = None
    try:
        with open(logs[0], "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = _WORN_AVATAR.search(line)
                if match:
                    found = match.group(1)
    except OSError:
        return None
    return found


def find_dump(avatar_id: str) -> Optional[Path]:
    matches = sorted(osc_root().glob(f"usr_*/Avatars/{avatar_id}.json"))
    return matches[0] if matches else None


def newest_avatar_id() -> Optional[str]:
    """Most recently written dump; used until VRChat announces the real avatar."""
    dumps = [p for p in osc_root().glob("usr_*/Avatars/avtr_*.json") if _AVTR_RE.fullmatch(p.stem)]
    if not dumps:
        return None
    return max(dumps, key=lambda p: p.stat().st_mtime).stem


def writable_parameters(dump_path: Path) -> List[Dict[str, str]]:
    """Parameters VRChat accepts OSC input on (those with an ``input`` block)."""
    try:
        with open(dump_path, "r", encoding="utf-8-sig") as handle:
            dump = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("catalog: cannot read %s: %s", dump_path, exc)
        return []
    out: List[Dict[str, str]] = []
    for param in dump.get("parameters") or []:
        if param.get("input") and param.get("name"):
            out.append({"name": str(param["name"]), "type": str(param["input"].get("type", ""))})
    return out


def _hash(params: List[Dict[str, str]]) -> str:
    blob = json.dumps(params, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:16]


class Catalog:
    """Disk cache ``{avatar_id: {"hash": ..., "name": ..., "emotes": [...]}}``."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: Dict[str, Any] = {}
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (OSError, ValueError):
                self._data = {}
        self.avatar_id: Optional[str] = None
        self.avatar_name: str = ""

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def cached(self, avatar_id: str, param_hash: str) -> Optional[List[Dict[str, Any]]]:
        entry = self._data.get(avatar_id)
        if entry and entry.get("hash") == param_hash:
            return list(entry.get("emotes") or [])
        return None

    def store(self, avatar_id: str, name: str, param_hash: str, emotes: List[Dict[str, Any]]) -> None:
        self._data[avatar_id] = {"name": name, "hash": param_hash, "emotes": emotes, "ts": time.time()}
        self._save()

    async def resolve(self, avatar_id: str, classify) -> List[Dict[str, Any]]:
        """Return the emote list for ``avatar_id``, classifying it when not cached.

        ``classify(names) -> str`` must return the model's JSON answer.
        """
        self.avatar_id = avatar_id
        dump_path = find_dump(avatar_id)
        if dump_path is None:
            logger.warning("catalog: no parameter dump for %s", avatar_id)
            return []
        params = writable_parameters(dump_path)
        param_hash = _hash(params)
        try:
            with open(dump_path, "r", encoding="utf-8-sig") as handle:
                self.avatar_name = str(json.load(handle).get("name") or "")
        except (OSError, ValueError):
            self.avatar_name = ""
        emotes = self.cached(avatar_id, param_hash)
        if emotes is not None:
            return emotes
        emotes = []
        if params:
            try:
                answer = await classify(", ".join(p["name"] for p in params))
                data = json.loads(answer[answer.find("{"): answer.rfind("}") + 1])
                known = {p["name"] for p in params}
                for item in data.get("emotes") or []:
                    name = str(item.get("name") or "").strip()
                    parameter = str(item.get("parameter") or "").strip()
                    if name and parameter in known:
                        emotes.append({"name": name, "parameter": parameter,
                                       "value": item.get("value", 1), "duration": item.get("duration", 3.0)})
            except Exception as exc:
                logger.warning("catalog: classification failed: %s", exc)
        self.store(avatar_id, self.avatar_name, param_hash, emotes)
        return emotes
