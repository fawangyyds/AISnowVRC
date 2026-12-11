import time

from aisnow import avatar

WORN = "avtr_cc110e10-142d-4cce-80a6-992c4cdefa0b"
OTHER = "avtr_ad714d2d-564d-4b17-966e-6252a1de034a"


def _log(folder, name, age, lines):
    path = folder / name
    path.write_text("".join(lines), encoding="utf-8")
    old = time.time() - age
    import os

    os.utime(path, (old, old))


def test_the_worn_avatar_is_read_from_the_newest_game_log(tmp_path, monkeypatch):
    monkeypatch.setattr(avatar, "log_root", lambda: tmp_path)
    lines = [f"Debug - Loading Avatar Data:{OTHER}\n", f"Debug - Saving Avatar Data:{OTHER}\n",
             "Debug - [Behaviour] Avatar is Ready, Initializing\n", f"Debug - Loading Avatar Data:{WORN}\n",
             f"Debug - Saving Avatar Data:{WORN}\n"]
    _log(tmp_path, "output_log_2026-12-10_10-00-00.txt", 86400, lines)
    _log(tmp_path, "output_log_2026-12-11_13-04-13.txt", 0, lines)
    assert avatar.worn_avatar_id() == WORN


def test_another_players_avatar_does_not_count_as_worn(tmp_path, monkeypatch):
    monkeypatch.setattr(avatar, "log_root", lambda: tmp_path)
    _log(tmp_path, "output_log_2026-12-11_13-04-13.txt", 0,
         [f"Debug - Saving Avatar Data:{WORN}\n", f"Debug - Loading Avatar Data:{OTHER}\n"])
    assert avatar.worn_avatar_id() == WORN


def test_without_a_usable_game_log_nothing_is_worn(tmp_path, monkeypatch):
    monkeypatch.setattr(avatar, "log_root", lambda: tmp_path)
    assert avatar.worn_avatar_id() is None
    _log(tmp_path, "output_log_2026-12-11_13-04-13.txt", 0, ["Debug - no avatar here\n"])
    assert avatar.worn_avatar_id() is None
