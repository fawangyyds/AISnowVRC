import io
import json

from aisnow import asr_client, asr_worker


def test_worker_lines_survive_a_gbk_pipe():
    # The worker's stdout is decoded as UTF-8 by the client whatever the Windows code page is,
    # so a line must not contain raw non-ASCII characters.
    out = io.StringIO()
    original = asr_worker._OUTPUT
    asr_worker._OUTPUT = out
    try:
        asr_worker._emit({"text": "大家好，我是雪儿！"})
    finally:
        asr_worker._OUTPUT = original
    line = out.getvalue()
    assert line.isascii()
    assert json.loads(line.encode("ascii").decode("gbk"))["text"] == "大家好，我是雪儿！"


def test_client_decodes_escaped_worker_lines():
    answer = asr_client.AsrClient._read_json(io.BytesIO(b'{"type": "ready", "text": "\\u96ea\\u513f"}\n'), None)
    assert answer["text"] == "雪儿"
    # While waiting for one type, the worker's reason for stopping is not skipped.
    fatal = b'{"type": "fatal", "error": "OSError: paging file too small"}\n'
    assert asr_client.AsrClient._read_json(io.BytesIO(fatal), "ready") == {
        "type": "fatal", "error": "OSError: paging file too small"}


def test_startup_failure_says_how_the_worker_ended():
    client = asr_client.AsrClient.__new__(asr_client.AsrClient)
    client._process, client._stderr_tail = None, []
    assert client._failure("worker did not start (no answer)") == \
        "worker did not start (no answer); worker exit code None"
    client._stderr_tail = ["UserWarning: x", "RuntimeError: CUDA out of memory"]
    assert client._failure("stopped") == \
        "stopped; worker exit code None; last output: UserWarning: x | RuntimeError: CUDA out of memory"
    # Warnings stay out of the log, traceback lines never do.
    noise = asr_client.AsrClient._is_noise
    assert noise("UserWarning: something") and noise("  warnings.warn(x)")
    assert not noise('  File "C:\\Lib\\warnings.py", line 10')
    assert not asr_client.AsrClient._is_noise("RuntimeError: boom")
