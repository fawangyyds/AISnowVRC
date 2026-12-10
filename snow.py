"""AISnowVRC entry point.

    python snow.py                      run (Ctrl+C to stop)
    python snow.py --dry-run            build everything, check the config, exit
    python snow.py --list-devices       list audio output devices for tts.output_device
    python snow.py --test-llm           one text round trip against the configured model
    python snow.py --test-vision        screenshot VRChat once and ask the model to describe it
    python snow.py --test-tts [text]    synthesize and play one line
    python snow.py --test-asr file.wav  transcribe a 16 kHz mono WAV file
    python snow.py --test-move         walk 2 s then turn 0.5 s in game (checks OSC input)
    python snow.py --catalog            rebuild the emote list of the current avatar
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aisnow import app as app_module  # noqa: E402
from aisnow.avatar import newest_avatar_id  # noqa: E402
from aisnow.config import ROOT, Config  # noqa: E402
from aisnow.osc import OSC, Actions  # noqa: E402
from aisnow.tts import list_output_devices  # noqa: E402
from aisnow.vision import window_exists  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="snow.py", description="AISnowVRC - VRChat AI player")
    parser.add_argument("--config", default=str(ROOT / "config.yml"), help="config file (default: config.yml)")
    parser.add_argument("--dry-run", action="store_true", help="check the setup and exit")
    parser.add_argument("--list-devices", action="store_true", help="list audio output devices")
    parser.add_argument("--test-llm", action="store_true", help="one text round trip with the model")
    parser.add_argument("--test-vision", nargs="?", const="", default=None, metavar="PICTURE",
                        help="local detector: live for 10 s, or once on PICTURE; writes data/debug/vision.jpg")
    parser.add_argument("--test-tts", nargs="?", const="大家好，我是雪儿。", help="synthesize and play a line")
    parser.add_argument("--collect-frames", nargs=2, metavar=("SECONDS", "INTERVAL"),
                        help="save full-resolution game frames for the training set, e.g. 600 2")
    parser.add_argument("--test-rss", nargs="+", metavar=("NAME", "KEY=VALUE"),
                        help="call one configured resource, e.g. --test-rss weather city=武汉")
    parser.add_argument("--test-asr", metavar="WAV", help="transcribe a 16 kHz mono WAV file")
    parser.add_argument("--test-move", action="store_true", help="walk 2 s then turn 0.5 s in game")
    parser.add_argument("--catalog", action="store_true", help="rebuild the avatar emote list")
    return parser


def dry_run(config: Config) -> int:
    print(f"config      : {config.path}")
    print(f"llm         : {config.get('llm.model')} @ {config.get('llm.base_url')}  "
          f"key={'set' if config.get('llm.api_key') else 'MISSING'}  "
          f"detector={config.get('vision.model')}")
    asr_python = config.get("asr.python") or f"{sys.executable} (current)"
    print(f"asr         : {asr_python}")
    print(f"  model     : {config.path_of('asr.model_path')}  "
          f"{'ok' if config.path_of('asr.model_path').is_dir() else 'MISSING'}")
    print(f"  diarizer  : {config.path_of('asr.sortformer_path')}  "
          f"{'ok' if config.path_of('asr.sortformer_path').is_file() else 'MISSING'}")
    print(f"tts         : {config.get('tts.base_url')} "
          f"(api {config.get('tts.api')}, voice {config.get('tts.voice_id')})")
    print(f"osc         : udp {config.get('osc.host')}:{config.get('osc.port')}")
    avatar = str(config.get("osc.avatar_id") or "") or newest_avatar_id() or "-"
    print(f"avatar      : {avatar}")
    print(f"mode        : {config.get('modes.default')}")
    print(f"panel       : http://{config.get('panel.host')}:{config.get('panel.port')}")
    if not window_exists(str(config.get("capture.window_title"))):
        print("warning     : VRChat window not found right now (needed for follow / socialize)")
    return 0


async def test_llm(config: Config) -> int:
    llm = app_module.LLM(config)
    try:
        started = time.monotonic()
        reply = await llm.converse("只回复两个字：正常", [{"role": "user", "content": "测试"}])
        print(f"ok ({time.monotonic() - started:.1f}s): {reply}")
        return 0
    except Exception as exc:
        print(f"FAILED: {exc}")
        return 1
    finally:
        await llm.close()


def _report_tracks(tracks, eyes) -> None:
    from aisnow.detector import Scene

    for track in tracks:
        if track.hits < Scene.MIN_HITS:
            continue
        view = eyes.view(track)
        print(f"  #{track.id} {track.cls} {track.conf:.2f}  名字={track.name or '?'}  "
              f"角度={view['angle']:+.0f}°  高度占比={view['height']:.2f}")


async def test_vision(config: Config, picture: str) -> int:
    """Run the local detector live (10 s) or once on a still picture; save the annotated picture."""
    from aisnow.vision import Eyes

    (ROOT / "data" / "debug").mkdir(parents=True, exist_ok=True)
    target = ROOT / "data" / "debug" / "vision.jpg"
    eyes = Eyes(config)
    if picture:
        import cv2

        from aisnow.detector import Detector, Scene

        frame = cv2.imread(picture)
        if frame is None:
            print(f"FAILED: cannot read picture {picture}")
            return 2
        detector = Detector(config.get)
        await asyncio.to_thread(detector.load)
        await asyncio.to_thread(detector.load_ocr)
        scene = Scene(detector, int(config.get("vision.lost_frames") or 8))
        # Three passes, as three consecutive video frames: tracks become confirmed and names are read.
        tracks = []
        for _ in range(Scene.MIN_HITS):
            tracks = await asyncio.to_thread(scene.analyze, frame)
        eyes.tracks = tracks
        eyes._detector, eyes.size, eyes.ready = detector, scene.size, True
        for track in tracks:
            if scene.needs_name(track):
                track.name = await asyncio.to_thread(detector.read_name, frame, track.box, scene.size)
        target.write_bytes(await asyncio.to_thread(eyes._encode_overlay, frame, tracks))
    else:
        eyes.start()
        try:
            started = time.monotonic()
            while not eyes.ready and time.monotonic() - started < 90:
                if eyes.last_error:
                    break
                await asyncio.sleep(0.5)
            print(f"检测器{'就绪' if eyes.ready else '未就绪'}（{time.monotonic() - started:.0f} 秒）  {eyes.status()}")
            for _ in range(10):
                await asyncio.sleep(1)
                print(f"{eyes.fps:.0f} 帧/秒  {eyes.status()}")
        finally:
            await eyes.stop()
        if eyes.overlay:
            target.write_bytes(eyes.overlay)
    print(f"检测到的目标：")
    _report_tracks(eyes.tracks, eyes)
    print(f"annotated picture saved to {target}")
    return 0 if eyes.ready else 1


async def collect_frames(config: Config, seconds: float, interval: float) -> int:
    """Save full-resolution VRChat frames to data/dataset/raw, one every ``interval`` seconds.

    Nothing is detected or sent anywhere; the pictures are the raw material to label for
    the dedicated avatar detector.
    """
    from aisnow.vision import capture_window

    folder = ROOT / "data" / "dataset" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    title = str(config.get("capture.window_title") or "VRChat")
    interval = max(0.2, float(interval))
    saved, missed, deadline = 0, 0, time.monotonic() + float(seconds)
    next_due = 0.0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_due:
            next_due = now + interval
            jpeg = capture_window(title, max_width=100000, quality=92)
            if jpeg is None:
                missed += 1
            else:
                stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                (folder / f"{title}_{stamp}.jpg").write_bytes(jpeg)
                saved += 1
                print(f"\r{saved} saved to {folder}", end="", flush=True)
        await asyncio.sleep(0.1)
    print(f"\n{saved} frames saved to {folder}" + (f", {missed} attempts without a game window" if missed else ""))
    return 0 if saved else 1


async def test_rss(config: Config, name: str, pairs: List[str]) -> int:
    """Call one configured resource and print what the model would be given."""
    from aisnow.rss import RSS

    rss = RSS(config)
    try:
        arguments = dict(pair.split("=", 1) for pair in pairs if "=" in pair)
        answer = await rss.call(name, arguments)
    finally:
        await rss.close()
    print(f"{name} -> {answer}")
    return 0 if "查不到" not in answer and not answer.startswith(("缺少", "没有")) else 1


async def test_tts(config: Config, text: str) -> int:
    tts = app_module.TTS(config.get)
    try:
        started = time.monotonic()
        audio = await tts.synthesize(text)
        print(f"synthesized {0 if audio is None else len(audio) / tts.RATE:.1f}s of audio "
              f"in {time.monotonic() - started:.1f}s")
        if audio is None:
            return 1
        return 0 if await tts._play(audio) else 1
    finally:
        await tts.close()


async def test_asr(config: Config, wav_path: str) -> int:
    import wave

    import numpy as np

    with wave.open(wav_path, "rb") as handle:
        assert handle.getframerate() == 16000 and handle.getnchannels() == 1 and handle.getsampwidth() == 2, \
            "need a 16 kHz mono 16-bit WAV"
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    done = asyncio.Event()
    result: dict = {}

    def on_transcript(line) -> None:
        result["line"] = line
        done.set()

    client = app_module.AsrClient(config, on_transcript, asyncio.get_running_loop())
    try:
        client.start()
        await asyncio.wait_for(client.ready.wait(), float(config.get("asr.startup_timeout") or 180))
        if client.error:
            print(f"FAILED: {client.error}")
            return 1
        started = time.monotonic()
        client.submit(pcm, 0.0, time.monotonic())
        await asyncio.wait_for(done.wait(), 120)
        line = result["line"]
        print(f"diarization={'on' if client.diarization else 'off'}")
        print(f"ok ({time.monotonic() - started:.1f}s): {line.speaker}: {line.text}  ranges={line.raw_speakers}")
        return 0
    finally:
        client.stop()


async def test_move(config: Config) -> int:
    """Walk and turn once in game, so the OSC input path can be checked without the model."""
    osc = OSC(str(config.get("osc.host")), int(config.get("osc.port")), 0)
    actions = Actions(osc, int(config.get("osc.turn_sign") or 1),
                      float(config.get("osc.turn_seconds_per_90") or 0.25))
    try:
        print("前进 2 秒…")
        await actions.walk(2.0)
        print("原地右转 0.5 秒…（如果转成了左转，把 osc.turn_sign 改成 -1）")
        await actions.turn(0.5)
        print("完成：所有轴已归零")
        return 0
    finally:
        await actions.shutdown()


async def rebuild_catalog(config: Config) -> int:
    application = app_module.App(config)
    try:
        await application.load_avatar()
        for name in application.actions.emote_names():
            print(" -", name)
        return 0
    finally:
        await application.llm.close()


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    from aisnow.vision import enable_dpi_awareness

    enable_dpi_awareness()
    if not Path(args.config).is_file():
        print(f"config not found: {args.config}\nCopy config.example.yml to config.yml and fill in llm.api_key.")
        return 2
    config = Config.load(Path(args.config))
    if args.dry_run:
        return dry_run(config)
    if args.list_devices:
        for name in list_output_devices():
            print(name)
        return 0
    if args.test_llm:
        return asyncio.run(test_llm(config))
    if args.test_vision is not None:
        return asyncio.run(test_vision(config, args.test_vision))
    if args.collect_frames:
        return asyncio.run(collect_frames(config, float(args.collect_frames[0]), float(args.collect_frames[1])))
    if args.test_rss:
        return asyncio.run(test_rss(config, args.test_rss[0], args.test_rss[1:]))
    if args.test_tts is not None:
        return asyncio.run(test_tts(config, args.test_tts))
    if args.test_asr:
        return asyncio.run(test_asr(config, args.test_asr))
    if args.test_move:
        return asyncio.run(test_move(config))
    if args.catalog:
        return asyncio.run(rebuild_catalog(config))
    return app_module.run(config)


if __name__ == "__main__":
    sys.exit(main())
