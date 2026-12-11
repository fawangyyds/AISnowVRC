"""Build the two redistributable archives of AISnowVRC.

    .venv\\Scripts\\python.exe make_package.py               assemble, verify, compress
    .venv\\Scripts\\python.exe make_package.py --no-7z       assemble and verify only
    .venv\\Scripts\\python.exe make_package.py --skip-check  do not start the packaged voice server

Nothing in the project or in the GPT-SoVITS install is modified. Everything is copied into
``build`` next to this script, checked there and compressed with 7-Zip into ``整合包``:

``AISnowVRC.7z``    the program, the speech models, avatar.pt and two complete Python runtimes
``GPT-SoVITS.7z``   the voice server with one voice (``--voice``, default 9) and its Python

A virtual environment cannot be copied to another computer: its python.exe stores the absolute
path of this computer's interpreter. So each package set is placed next to its own copy of the
interpreter, which can be moved anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT = Path(__file__).resolve().parent
OUT_DIR = PROJECT / "整合包"
#: Not under OUT_DIR: a speech library (nagisa) cannot open its model file under a path that
#: contains Chinese characters, so the build folder, like the unpacked program, must be plain ASCII.
BUILD_DIR = PROJECT / "build"
#: The program's config; the package gets a copy with the key masked and relative paths.
CONFIG = PROJECT / "config.yml"
DETECTOR = PROJECT / "models" / "VRChat_角色检测" / "VRChat_角色检测" / "avatar.pt"
MAIN_SITE = PROJECT / ".venv" / "Lib" / "site-packages"
ASR_SITE = PROJECT / ".venv-wlk" / "Lib" / "site-packages"
ASR_CFG = PROJECT / ".venv" / "pyvenv.cfg"
GPT_SOVITS = Path(r"D:\A雪儿\GPT-Sovits\GPT-SoVITS-v2pro-20250604-nvidia50"
                  r"\GPT-SoVITS-v2pro-20250604-nvidia50")
#: Parts of GPT-SoVITS ``tools`` that inference imports; asr / uvr5 / denoise are left out.
GS_TOOLS = ("__init__.py", "assets.py", "my_utils.py", "audio_sr.py", "i18n", "AP_BWE_main")
#: Root files of the GPT-SoVITS install that the inference code imports.
GS_ROOT_FILES = ("config.py", "LICENSE")
SECRET_KEYS = ("api_key", "token", "secret", "password")
TTS_PORT = 9881
TTS_TEST_WAV = OUT_DIR / "语音合成测试.wav"

RUN_BAT = (
    "@echo off\r\n"
    "rem Start AISnowVRC with the bundled runtime.\r\n"
    "setlocal\r\n"
    "set TMP=%~dp0.tmp\r\n"
    "set TEMP=%TMP%\r\n"
    "if not exist \"%TMP%\" mkdir \"%TMP%\"\r\n"
    "cd /d \"%~dp0\"\r\n"
    "\"runtime\\python\\python.exe\" snow.py %*\r\n"
    "endlocal\r\n"
)
TTS_BAT = (
    "@echo off\r\n"
    "rem Start the voice server of this folder on port 9881.\r\n"
    "cd /d \"%~dp0\"\r\n"
    "runtime\\python.exe -I api_neko\\entry.py\r\n"
    "pause\r\n"
)


def say(message: str) -> None:
    print(message, flush=True)


def copy_tree(source: Path, target: Path, exclude: tuple = ()) -> None:
    """robocopy: it handles the deep torch paths that shutil cannot copy or remove on Windows."""
    target.mkdir(parents=True, exist_ok=True)
    command = ["robocopy", str(source), str(target), "/E", "/MT:32", "/R:1", "/W:1", "/NFL", "/NDL", "/NJH",
               "/NJS", "/NP", "/XD", "__pycache__", *(str(target / name) for name in exclude)]
    code = subprocess.run(command, stdout=subprocess.DEVNULL).returncode
    if code >= 8:
        raise RuntimeError(f"robocopy failed with code {code}: {source} -> {target}")


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def remove_tree(path: Path) -> None:
    """rd: unlike shutil.rmtree it works on paths longer than 260 characters."""
    if path.exists():
        subprocess.run(["cmd", "/c", "rd", "/s", "/q", str(path)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    if path.exists():
        raise RuntimeError(f"could not remove {path}")


def folder_size_gb(path: Path) -> float:
    listing = subprocess.run(["robocopy", str(path), str(OUT_DIR / "_size_probe"), "/L", "/E", "/NFL", "/NDL",
                              "/NJH", "/NC", "/NS", "/NP", "/BYTES"], capture_output=True, encoding="gbk",
                             errors="replace").stdout
    match = re.search(r"(Bytes|字节)\s*:\s*(\d+)", listing)
    return int(match.group(2)) / 1024 ** 3 if match else 0.0


def interpreter_dir() -> Path:
    """The stand-alone Python that ``.venv`` was built from (``home`` in its pyvenv.cfg)."""
    for line in ASR_CFG.read_text(encoding="utf-8").splitlines():
        if line.startswith("home"):
            home = Path(line.split("=", 1)[1].strip())
            if (home / "python.exe").is_file() and (home / "python312.dll").is_file():
                return home
    raise RuntimeError(f"the Python behind {ASR_CFG} was not found")


def is_secret(key: str) -> bool:
    return key in SECRET_KEYS or key.endswith(("_key", "_token", "_secret", "_password"))


def package_config(original: Dict[str, Any]) -> Dict[str, Any]:
    """The project config with every key masked and every project path made relative."""

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {key: "xxx" if isinstance(value, str) and value and is_secret(str(key)) else walk(value)
                    for key, value in node.items()}
        if isinstance(node, list):
            return [walk(value) for value in node]
        if isinstance(node, str) and Path(node).is_absolute():
            try:
                return Path(node).relative_to(PROJECT).as_posix()
            except ValueError:
                pass
        return node

    data = walk(original)
    data["asr"]["python"] = "runtime/python-wlk/python.exe"
    return data


def write_config(package: Path) -> None:
    original = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    text = yaml.safe_dump(package_config(original), allow_unicode=True, sort_keys=False, width=120)
    key = str(original.get("llm", {}).get("api_key") or "")
    if len(key) >= 8 and key in text:
        raise RuntimeError("the model API key is still in the package config")
    (package / "config.yml").write_text(text, encoding="utf-8")


def build_snow(base: Path) -> Path:
    package = BUILD_DIR / "AISnowVRC"
    for name in ("python", "python-wlk"):
        say(f"  copying Python -> runtime\\{name}")
        copy_tree(base, package / "runtime" / name)
    say("  copying the main program's packages (about 5 GB)")
    copy_tree(MAIN_SITE, package / "runtime" / "python" / "Lib" / "site-packages")
    say("  copying the speech recognition packages (about 5.4 GB)")
    copy_tree(ASR_SITE, package / "runtime" / "python-wlk" / "Lib" / "site-packages")
    for name in ("aisnow", "tests", ".models"):
        say(f"  copying {name}")
        copy_tree(PROJECT / name, package / name)
    copy_file(PROJECT / "snow.py", package / "snow.py")
    copy_file(DETECTOR, package / DETECTOR.relative_to(PROJECT))
    (package / "run.bat").write_bytes(RUN_BAT.encode("ascii"))
    write_config(package)
    return package


def run(command: List[str], cwd: Path, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=900)


def check_snow(package: Path) -> None:
    scratch = package / ".tmp"
    scratch.mkdir(exist_ok=True)
    env = dict(os.environ, TMP=str(scratch), TEMP=str(scratch), PYTHONIOENCODING="utf-8")
    say("  checking the speech recognition runtime")
    probe = ("import sys, torch, qwen_asr, whisperlivekit, nemo; "
             "print('PREFIX', sys.prefix); print('CUDA', torch.cuda.is_available())")
    python = str(package / "runtime" / "python-wlk" / "python.exe")
    done = run([python, "-c", probe], Path(tempfile.gettempdir()), env)
    if done.returncode != 0 or "python-wlk" not in done.stdout:
        raise RuntimeError("the speech recognition runtime did not start:\n"
                           + (done.stderr or done.stdout)[-1500:])
    say(f"  {done.stdout.strip().replace(chr(10), ', ')}")
    say("  running snow.py --dry-run")
    done = run([str(package / "runtime" / "python" / "python.exe"), "snow.py", "--dry-run"], package, env)
    print("\n".join("  | " + line for line in (done.stdout + done.stderr).strip().splitlines()[-25:]))
    # The report lists what is absent on this machine (no game running, key masked); only a crash counts.
    if done.returncode == 2 or "Traceback" in done.stderr:
        raise RuntimeError(f"snow.py --dry-run failed with code {done.returncode}")


def read_voice(root: Path, voice_id: str) -> dict:
    path = root / "api_neko" / "voices" / f"{voice_id}.toml"
    if not path.is_file():
        raise RuntimeError(f"voice {voice_id} is not defined: {path}")
    voice = tomllib.loads(path.read_text(encoding="utf-8"))
    for relative in (voice["model"]["gpt_weights"], voice["model"]["sovits_weights"], voice["ref_audio"]["path"]):
        if not (root / relative).is_file():
            raise RuntimeError(f"missing file of voice {voice_id}: {relative}")
    return voice


def build_voice_server(root: Path, voice: dict, voice_id: str) -> Path:
    package = BUILD_DIR / "GPT-SoVITS"
    copies = {"runtime": (), "GPT_SoVITS": ("prepare_datasets",), "api_neko": ("voices",)}
    for name, exclude in copies.items():
        say(f"  copying {name}")
        copy_tree(root / name, package / name, exclude)
    for name in GS_TOOLS:
        source = root / "tools" / name
        if source.is_dir():
            copy_tree(source, package / "tools" / name)
        else:
            copy_file(source, package / "tools" / name)
    for name in GS_ROOT_FILES:
        copy_file(root / name, package / name)
    for relative in (voice["model"]["gpt_weights"], voice["model"]["sovits_weights"],
                     voice["ref_audio"]["path"]):
        say(f"  copying {Path(relative).name}")
        copy_file(root / relative, package / relative)
    for name in (f"{voice_id}.toml", "init.toml"):
        copy_file(root / "api_neko" / "voices" / name, package / "api_neko" / "voices" / name)
    # The install lists its own folder in this file by absolute path; a relative line works anywhere.
    (package / "runtime" / "Lib" / "site-packages" / "users.pth").write_text("..\\..\\..\n", encoding="utf-8")
    (package / "start-tts.bat").write_bytes(TTS_BAT.encode("ascii"))
    return package


def http(method: str, url: str, body: Optional[dict] = None, timeout: float = 60) -> bytes:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, method=method, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"the voice server answered HTTP {error.code} for {method} {url}") from None


def port_open() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", TTS_PORT), timeout=1):
            return True
    except OSError:
        return False


def check_voice_server(package: Path, voice_id: str) -> None:
    base = f"http://127.0.0.1:{TTS_PORT}"
    log_path = package / "server-test.log"
    log = log_path.open("wb")
    server = None
    try:
        if port_open():
            say(f"  port {TTS_PORT} is already in use, so the server that is already running is tested")
        else:
            command = [str(package / "runtime" / "python.exe"), "-I", "api_neko\\entry.py"]
            server = subprocess.Popen(command, cwd=package, stdout=log, stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        deadline = time.monotonic() + 300
        while True:
            try:
                voice = json.loads(http("GET", f"{base}/api/v3/voices/{voice_id}"))
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"the packaged voice server did not answer on port {TTS_PORT}") from None
                time.sleep(3)
        for endpoint, field in (("set_gpt_weights", "gpt_weights"), ("set_sovits_weights", "sovits_weights")):
            query = urllib.parse.urlencode({"weights_path": voice["model"][field]})
            http("GET", f"{base}/api/v2/{endpoint}?{query}")
        reference, params = voice.get("ref_audio") or {}, voice.get("params") or {}
        payload = {
            "text": "大家好，我是雪儿，今天也要开开心心的。", "ref_audio_path": reference.get("path"),
            "prompt_text": reference.get("prompt_text", ""), "prompt_lang": reference.get("prompt_lang", "zh"),
            "text_lang": params.get("text_lang", "zh"), "text_split_method": params.get("text_split_method", "cut5"),
            "streaming_mode": True, "media_type": "wav",
        }
        say("  synthesizing one sentence (the first one loads the models, which takes a while)")
        sound = http("POST", f"{base}/api/v2/tts", payload, timeout=900)
        if not sound.startswith(b"RIFF") or len(sound) < 8000:
            raise RuntimeError(f"the voice server returned no sound: {sound[:300]!r}")
        # A streamed answer carries the sizes of its first fragment; store the whole file's.
        sound = bytearray(sound)
        struct.pack_into("<I", sound, 4, len(sound) - 8)
        struct.pack_into("<I", sound, 40, len(sound) - 44)
        TTS_TEST_WAV.write_bytes(sound)
        say(f"  OK: {len(sound) / 1024:.0f} KB of sound, saved as {TTS_TEST_WAV}")
    except Exception:
        log.flush()
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"the voice server test failed. Last server output:\n{tail}") from None
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
        log.close()
    log_path.unlink(missing_ok=True)


def find_7z() -> Optional[Path]:
    import winreg

    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_64KEY, 0):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\7-Zip", 0, winreg.KEY_READ | view) as key:
                    for name in ("Path64", "Path"):
                        try:
                            path = Path(winreg.QueryValueEx(key, name)[0]) / "7z.exe"
                        except OSError:
                            continue
                        if path.is_file():
                            return path
            except OSError:
                continue
    for path in (Path(r"C:\Program Files\7-Zip\7z.exe"), Path(r"C:\Program Files (x86)\7-Zip\7z.exe")):
        if path.is_file():
            return path
    return None


def compress(seven: Path, folder: Path) -> None:
    archive = OUT_DIR / f"{folder.name}.7z"
    archive.unlink(missing_ok=True)
    say(f"  {folder.name}: {folder_size_gb(folder):.1f} GB -> {archive.name}")
    started = time.monotonic()
    done = subprocess.run([str(seven), "a", "-mx3", "-mmt=on", "-y", str(archive), folder.name], cwd=BUILD_DIR,
                          capture_output=True)
    if done.returncode != 0:
        raise RuntimeError("7-Zip failed:\n" + done.stdout.decode("gbk", "replace")[-1500:])
    say(f"  done in {(time.monotonic() - started) / 60:.1f} min, {archive.stat().st_size / 1024 ** 3:.2f} GB")


def main() -> int:
    parser = argparse.ArgumentParser(description="build the AISnowVRC and GPT-SoVITS packages")
    parser.add_argument("--gpt-sovits", default=str(GPT_SOVITS), help="GPT-SoVITS install folder")
    parser.add_argument("--voice", default="9", help="voice id to put into the GPT-SoVITS package")
    parser.add_argument("--no-7z", action="store_true", help="assemble and verify only")
    parser.add_argument("--skip-check", action="store_true", help="do not start the packaged voice server")
    args = parser.parse_args()

    for needed in (CONFIG, DETECTOR, MAIN_SITE, ASR_SITE):
        if not needed.exists():
            say(f"missing: {needed}")
            return 1
    seven = None if args.no_7z else find_7z()
    if seven is None and not args.no_7z:
        say("7-Zip was not found; install it or pass --no-7z")
        return 1
    free = shutil.disk_usage(PROJECT).free / 1024 ** 3
    if free < (60.0 if seven else 30.0):
        say(f"not enough free space on the project drive: {free:.0f} GB free")
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    say(f"clearing the build folder: {BUILD_DIR}")
    remove_tree(BUILD_DIR)
    remove_tree(OUT_DIR / "_build")  # the build folder of earlier versions of this script
    failed: List[str] = []

    say("\n[1/2] AISnowVRC package")
    try:
        package = build_snow(interpreter_dir())
        check_snow(package)
        say(f"  OK: {folder_size_gb(package):.2f} GB")
    except Exception:
        failed.append("AISnowVRC")
        traceback.print_exc()

    say("\n[2/2] GPT-SoVITS package")
    try:
        root = Path(args.gpt_sovits)
        voice = read_voice(root, args.voice)
        say(f"  voice {args.voice}: {voice['voice'].get('name', '')}")
        package = build_voice_server(root, voice, args.voice)
        if not args.skip_check:
            check_voice_server(package, args.voice)
        say(f"  OK: {folder_size_gb(package):.2f} GB")
    except Exception:
        failed.append("GPT-SoVITS")
        traceback.print_exc()

    if seven is not None and not failed:
        say("\ncompressing with 7-Zip")
        try:
            for name in ("AISnowVRC", "GPT-SoVITS"):
                compress(seven, BUILD_DIR / name)
        except Exception:
            failed.append("7-Zip")
            traceback.print_exc()

    if failed:
        say(f"\nFAILED: {', '.join(failed)}. The build folder is kept for another look: {BUILD_DIR}")
        return 1
    if seven is None:
        say(f"\nBoth packages are assembled and checked: {BUILD_DIR}")
        return 0
    remove_tree(BUILD_DIR)
    say(f"\nBoth archives are in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main())
