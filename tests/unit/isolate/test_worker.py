# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from physicalai.isolate import (
    ExternalInterpreter,
    ProtocolError,
    Worker,
    WorkerCancelledError,
    WorkerError,
    WorkerProtocolError,
    call,
    run_command,
    run_handler,
)
from physicalai.isolate._worker import protocol as _protocol

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX process semantics only")


def test_protocol_round_trips_nested_json_and_numpy_arrays() -> None:
    payload = {
        "op": "call",
        "id": 7,
        "kwargs": {
            "image": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
            "state": np.array([1.5, -2.25], dtype=">f4"),  # big-endian swapped to little-endian
            "mask": np.array([True, False], dtype=np.bool_),
            "scalar": np.float32(3.5),
            "nested": [{"task": "pick up cube", "none": None}],
        },
    }
    buf = io.BytesIO()
    _protocol.write_frame(buf, payload)
    buf.seek(0)

    decoded = _protocol.read_frame(buf)

    assert decoded is not None
    assert decoded["id"] == 7
    assert np.array_equal(decoded["kwargs"]["image"], payload["kwargs"]["image"])
    assert decoded["kwargs"]["state"].dtype == np.dtype("<f4")
    assert np.allclose(decoded["kwargs"]["state"], np.array([1.5, -2.25], dtype=np.float32))
    assert np.array_equal(decoded["kwargs"]["mask"], np.array([True, False]))
    assert decoded["kwargs"]["scalar"] == pytest.approx(3.5)
    assert decoded["kwargs"]["nested"] == [{"task": "pick up cube", "none": None}]
    assert _protocol.read_frame(buf) is None


@pytest.mark.parametrize(
    ("bad_message", "match"),
    [
        ({"arr": np.array(["a"], dtype=object)}, "cannot cross"),
        ({"obj": object()}, "cannot cross"),
        ({"__ndarray__": 0}, "Invalid message key"),
        ({"nan": float("nan")}, "non-JSON"),
    ],
)
def test_protocol_rejects_disallowed_values(bad_message: dict[str, Any], match: str) -> None:
    with pytest.raises(ProtocolError, match=match):
        _protocol.encode(bad_message)


def test_protocol_rejects_bad_magic_and_malformed_frames() -> None:
    with pytest.raises(ProtocolError, match="Invalid frame prefix"):
        _protocol.read_frame(io.BytesIO(b"NOPE\x00\x00\x00\x02{}"))

    bad_dtype_header = json.dumps({
        "body": {"x": {"__ndarray__": 0, "dtype": "|O", "shape": [1]}},
        "sizes": [8],
    }).encode()
    frame = struct.pack(">4sI", _protocol.MAGIC, len(bad_dtype_header)) + bad_dtype_header + b"\x00" * 8
    with pytest.raises(ProtocolError, match="Disallowed array dtype"):
        _protocol.read_frame(io.BytesIO(frame))

    with pytest.raises(ProtocolError, match="middle of a frame"):
        _protocol.read_frame(io.BytesIO(_protocol.MAGIC + b"\x00"))


def test_worker_persistent_rpc_with_numpy_and_stdio_isolation(tmp_path: Path) -> None:
    """print() and child processes cannot corrupt PAI1 frames; errors keep the worker alive."""
    script = tmp_path / "policy_worker.py"
    script.write_text(
        "import subprocess, sys\n"
        "import numpy as np\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.calls = 0\n"
        "        self.bias = 0.0\n"
        "    def load(self, bias: float):\n"
        "        print('noisy framework stdout during load', flush=True)\n"
        "        subprocess.run([sys.executable, '-c', \"print('child stdout noise')\"], check=True)\n"
        "        self.bias = bias\n"
        "        return {'loaded': True, 'bias': bias}\n"
        "    def predict(self, image, state):\n"
        "        self.calls += 1\n"
        "        if float(state[0]) < 0:\n"
        "            raise ValueError('negative state')\n"
        "        action = state.astype(np.float32) + self.bias + float(image.mean())\n"
        "        return {'action': action, 'calls': self.calls}\n"
        "    def reset(self):\n"
        "        self.calls = 0\n",
        encoding="utf-8",
    )

    with Worker(
        ExternalInterpreter(sys.executable),
        script,
        handler="Policy",
        package="numpy",
        expected_version=version("numpy"),
        capture_stderr=True,
    ) as worker:
        assert worker.identity["version"] == version("numpy")
        assert worker.call("load", bias=2.0) == {"loaded": True, "bias": 2.0}

        img = np.full((4, 4, 3), 10, dtype=np.uint8)
        out1 = worker.call("predict", image=img, state=np.array([1.0, 2.0], dtype=np.float32))
        assert np.allclose(out1["action"], np.array([13.0, 14.0], dtype=np.float32))
        assert out1["calls"] == 1

        # Handler errors surface as WorkerError without killing the worker.
        with pytest.raises(WorkerError, match="ValueError: negative state") as exc_info:
            worker.call("predict", image=img, state=np.array([-1.0], dtype=np.float32))
        assert exc_info.value.error == "ValueError"

        worker.call("reset")
        out2 = worker.call("predict", image=img, state=np.array([0.0], dtype=np.float32))
        assert out2["calls"] == 1
        assert np.allclose(out2["action"], np.array([12.0], dtype=np.float32))

    assert worker.closed


def test_worker_version_rejection_never_imports_handler(tmp_path: Path) -> None:
    marker = tmp_path / "imported"
    script = tmp_path / "worker.py"
    script.write_text(f"open({str(marker)!r}, 'w').close()\ndef work(): return 1\n", encoding="utf-8")

    with pytest.raises(WorkerProtocolError, match="outside the supported range"):
        Worker(
            ExternalInterpreter(sys.executable),
            script,
            package="numpy",
            supported_versions=lambda _: False,
        )
    assert not marker.exists()

    with pytest.raises(WorkerProtocolError, match="does not match the required version"):
        Worker(
            ExternalInterpreter(sys.executable),
            script,
            package="numpy",
            expected_version="0.0.0",
        )
    assert not marker.exists()


def test_worker_streaming_progress_and_in_process_cancellation(tmp_path: Path) -> None:
    """In-process cancellation stops cleanly before the host sends SIGTERM."""
    script = tmp_path / "train_worker.py"
    script.write_text(
        "import time\n"
        "def train(ctx, steps: int):\n"
        "    for step in range(1, steps + 1):\n"
        "        ctx.raise_if_cancelled(step - 1)\n"
        "        time.sleep(0.05)\n"
        "        ctx.progress(step, steps, {'loss': 1.0 / step, 'nan': float('nan')})\n"
        "        ctx.raise_if_cancelled(step)\n"
        "    return {'done': True}\n",
        encoding="utf-8",
    )
    events: list[tuple[str, dict[str, Any]]] = []

    with Worker(ExternalInterpreter(sys.executable), script, capture_stderr=True) as worker:
        terminated = False
        orig_terminate = worker.session.terminate

        def spy_terminate() -> None:
            nonlocal terminated
            terminated = True
            orig_terminate()

        worker.session.terminate = spy_terminate  # type: ignore[method-assign]

        with pytest.raises(WorkerCancelledError) as cancelled:
            worker.call(
                "train",
                steps=50,
                on_event=lambda name, data: events.append((name, data)),
                should_stop=lambda: len(events) >= 2,
            )

    assert not terminated
    assert cancelled.value.step is not None
    assert cancelled.value.step >= 2
    assert events[0] == ("progress", {"step": 1, "total": 50, "metrics": {"loss": 1.0}})
    assert events[1] == ("progress", {"step": 2, "total": 50, "metrics": {"loss": 0.5}})


def test_worker_run_subprocess_reports_json_progress_and_stops_on_cancel(tmp_path: Path) -> None:
    trainer = (
        "import json, sys, time\n"
        "for step in range(1, int(sys.argv[1]) + 1):\n"
        "    time.sleep(float(sys.argv[2]))\n"
        "    print(json.dumps({'step': step, 'loss': 1.0 / step}), flush=True)\n"
    )
    script = tmp_path / "sub_worker.py"
    script.write_text(
        f"TRAINER = {trainer!r}\n"
        "def train(ctx, steps: int, delay: float):\n"
        "    ctx.run_subprocess(['python', '-c', TRAINER, str(steps), str(delay)], total=steps)\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    events: list[dict[str, Any]] = []

    result = call(
        ExternalInterpreter(sys.executable),
        script,
        "train",
        kwargs={"steps": 2, "delay": 0.0},
        on_event=lambda name, data: events.append(data) if name == "progress" else None,
    )
    assert result == {"ok": True}
    assert events == [
        {"step": 1, "total": 2, "metrics": {"loss": 1.0}},
        {"step": 2, "total": 2, "metrics": {"loss": 0.5}},
    ]

    cancel_events: list[dict[str, Any]] = []
    started = time.monotonic()
    with pytest.raises(WorkerCancelledError) as cancelled:
        call(
            ExternalInterpreter(sys.executable),
            script,
            "train",
            kwargs={"steps": 100, "delay": 0.15},
            on_event=lambda name, data: cancel_events.append(data) if name == "progress" else None,
            should_stop=lambda: len(cancel_events) >= 2,
        )
    assert cancelled.value.step is not None
    assert cancelled.value.step >= 1
    assert time.monotonic() - started < 10.0


def test_worker_folder_entrypoint_from_zip_isolates_sibling_modules(tmp_path: Path) -> None:
    archive = tmp_path / "plugin.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("workers/helper.py", "FACTOR = 3\n")
        bundle.writestr("workers/handler.py", "import helper\ndef scale(x: int) -> int:\n    return x * helper.FACTOR\n")

    value = call(
        ExternalInterpreter(sys.executable),
        zipfile.Path(archive, "workers/"),
        "scale",
        handler="handler",
        kwargs={"x": 7},
    )
    assert value == 21


def test_run_handler_and_run_command_inherit_streams_and_status(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    script = tmp_path / "cli_worker.py"
    script.write_text(
        "def train(ctx, code: int):\n"
        "    print('hosted', ctx.hosted, flush=True)\n"
        "    ctx.run_subprocess(['python', '-c', f'raise SystemExit({code})'])\n",
        encoding="utf-8",
    )
    target = ExternalInterpreter(sys.executable)

    assert run_command(target, ["python", "-c", "print('native'); raise SystemExit(5)"]) == 5
    assert run_handler(target, script, "train", kwargs={"code": 4}) == 4
    assert capfd.readouterr().out == "native\nhosted False\n"


@posix_only
def test_child_subprocesses_do_not_inherit_protocol_fds(tmp_path: Path) -> None:
    """Protocol fds are O_CLOEXEC; fresh subprocesses spawned by a worker never see them."""
    script = tmp_path / "fd_worker.py"
    script.write_text(
        "import os, subprocess, sys\n"
        "def check():\n"
        "    out = subprocess.check_output(\n"
        "        [sys.executable, '-c', 'import os; print(sorted(int(x) for x in os.listdir(\"/proc/self/fd\")))'],\n"
        "        text=True,\n"
        "    )\n"
        "    return out.strip()\n",
        encoding="utf-8",
    )
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("/proc/self/fd unavailable")

    out = call(ExternalInterpreter(sys.executable), script, "check")
    assert out.startswith("[0, 1, 2")


def test_json_only_rpc_never_imports_numpy_in_worker(tmp_path: Path) -> None:
    """Workers that exchange only JSON messages stay pure stdlib with zero NumPy import."""
    script = tmp_path / "stdlib_worker.py"
    script.write_text(
        "import sys\ndef check(x: int) -> dict:\n    return {'x': x + 1, 'numpy_loaded': 'numpy' in sys.modules}\n",
        encoding="utf-8",
    )

    result = call(ExternalInterpreter(sys.executable), script, "check", kwargs={"x": 41})

    assert result == {"x": 42, "numpy_loaded": False}


def test_worker_can_import_its_own_protocol_and_host_modules_without_collision(tmp_path: Path) -> None:
    """Isolate's internal ``_worker`` modules must not shadow plugin ``protocol`` or ``host`` modules."""
    folder = tmp_path / "plugin_worker"
    folder.mkdir()
    (folder / "protocol.py").write_text("SENTINEL = 'plugin-protocol'\n", encoding="utf-8")
    (folder / "host.py").write_text("SENTINEL = 'plugin-host'\n", encoding="utf-8")
    (folder / "handler.py").write_text(
        "import host, protocol\ndef check() -> list[str]:\n    return [protocol.SENTINEL, host.SENTINEL]\n",
        encoding="utf-8",
    )

    result = call(ExternalInterpreter(sys.executable), folder, "check", handler="handler")

    assert result == ["plugin-protocol", "plugin-host"]


def test_run_subprocess_supports_custom_parse_line_and_extracts_total(tmp_path: Path) -> None:
    script = tmp_path / "parse_worker.py"
    script.write_text(
        "import re\n"
        "PAT = re.compile(r'step=(?P<step>\\d+)/(?P<total>\\d+) loss=(?P<loss>[0-9.]+)')\n"
        "def _parse(line: str):\n"
        "    m = PAT.search(line)\n"
        "    if not m:\n"
        "        return None\n"
        "    return {'step': int(m['step']), 'total': int(m['total']), 'loss': float(m['loss'])}\n"
        "def run_job(ctx):\n"
        "    ctx.run_subprocess(\n"
        "        ['python', '-c', \"print('noise'); print('step=1/4 loss=0.5'); print('step=2/4 loss=0.25')\"],\n"
        "        parse_line=_parse,\n"
        "    )\n"
        "    return 'done'\n",
        encoding="utf-8",
    )
    events: list[tuple[str, dict[str, object]]] = []

    result = call(
        ExternalInterpreter(sys.executable),
        script,
        "run_job",
        on_event=lambda name, data: events.append((name, data)),
    )

    assert result == "done"
    assert events == [
        ("progress", {"step": 1, "total": 4, "metrics": {"loss": 0.5}}),
        ("progress", {"step": 2, "total": 4, "metrics": {"loss": 0.25}}),
    ]


def test_external_interpreter_forwards_project_and_environment_worker_opens_with_extra_env(tmp_path: Path) -> None:
    from physicalai.isolate import BundledProject, Environment

    project = tmp_path / "checkout"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (project / "uv.lock").write_text('version = 1\n', encoding="utf-8")
    script = tmp_path / "env_worker.py"
    script.write_text(
        "import os\n"
        "def inspect(ctx):\n"
        "    return {'project': str(ctx.project), 'flag': os.environ.get('TEST_EXTRA_FLAG')}\n",
        encoding="utf-8",
    )
    env = Environment(source=BundledProject(project), name="demo", owner="acme")

    with env.worker(
        script,
        interpreter=sys.executable,
        project=project,
        extra_env={"TEST_EXTRA_FLAG": "enabled"},
    ) as worker:
        info = worker.call("inspect")

    assert info == {"project": str(project.resolve()), "flag": "enabled"}


def test_host_callback_error_aborts_busy_worker_without_waiting_close_timeout(tmp_path: Path) -> None:
    script = tmp_path / "busy_worker.py"
    script.write_text(
        "import time\n"
        "def slow(ctx):\n"
        "    ctx.progress(1, 10, {'loss': 1.0})\n"
        "    time.sleep(60)\n"
        "    return 'never'\n",
        encoding="utf-8",
    )

    def fail_on_event(_name: str, _data: dict[str, object]) -> None:
        raise RuntimeError("host callback boom")

    started = time.monotonic()
    with Worker(ExternalInterpreter(sys.executable), script, close_timeout=30.0) as worker:
        with pytest.raises(RuntimeError, match="host callback boom"):
            worker.call("slow", on_event=fail_on_event)
        assert worker.closed
    elapsed = time.monotonic() - started
    assert elapsed < 5.0


def test_unencodable_return_value_raises_worker_error_and_keeps_worker_usable(tmp_path: Path) -> None:
    script = tmp_path / "unencodable_worker.py"
    script.write_text(
        "from pathlib import Path\n"
        "def bad():\n"
        "    return Path('/tmp/not-encodable')\n"
        "def ok():\n"
        "    return 'alive'\n",
        encoding="utf-8",
    )

    with Worker(ExternalInterpreter(sys.executable), script) as worker:
        with pytest.raises(WorkerError, match="ProtocolError"):
            worker.call("bad")
        assert worker.call("ok") == "alive"


@posix_only
def test_run_subprocess_terminates_child_when_parse_line_raises(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "leak_worker.py"
    script.write_text(
        "import sys\n"
        "def _boom(_line: str):\n"
        "    raise RuntimeError('parse boom')\n"
        "def run_job(ctx, pid_path: str):\n"
        "    child_code = (\n"
        "        'import os, pathlib, time; '\n"
        "        f'pathlib.Path({pid_path!r}).write_text(str(os.getpid()), encoding=\"ascii\"); '\n"
        "        'print(\"tick\", flush=True); '\n"
        "        'time.sleep(60)'\n"
        "    )\n"
        "    ctx.run_subprocess(['python', '-c', child_code], parse_line=_boom)\n",
        encoding="utf-8",
    )

    with Worker(ExternalInterpreter(sys.executable), script) as worker:
        with pytest.raises(WorkerError, match="parse boom"):
            worker.call("run_job", pid_path=str(pid_file))

    pid = int(pid_file.read_text(encoding="ascii").strip())
    # Give OS a brief window to finish process teardown if needed; child must not still be alive.
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert not alive, f"Subprocess {pid} leaked after parse_line exception"


def test_invoke_passes_ctx_for_keyword_only_non_leading_and_positional_only_handlers(tmp_path: Path) -> None:
    script = tmp_path / "ctx_variants.py"
    script.write_text(
        "def kw_only(*, ctx, x: int) -> dict:\n"
        "    return {'hosted': ctx.hosted, 'x': x}\n"
        "def non_leading(x: int, ctx) -> dict:\n"
        "    return {'hosted': ctx.hosted, 'x': x}\n"
        "def pos_only(ctx, /, x: int) -> dict:\n"
        "    return {'hosted': ctx.hosted, 'x': x}\n",
        encoding="utf-8",
    )
    interp = ExternalInterpreter(sys.executable)

    assert call(interp, script, "kw_only", kwargs={"x": 1}) == {"hosted": True, "x": 1}
    assert call(interp, script, "non_leading", kwargs={"x": 2}) == {"hosted": True, "x": 2}
    assert call(interp, script, "pos_only", kwargs={"x": 3}) == {"hosted": True, "x": 3}
    assert run_handler(interp, script, "kw_only", kwargs={"x": 4}) == 0
    assert run_handler(interp, script, "non_leading", kwargs={"x": 5}) == 0
    assert run_handler(interp, script, "pos_only", kwargs={"x": 6}) == 0


def test_early_cancel_before_context_install_is_preserved_and_applied(tmp_path: Path) -> None:
    from physicalai.isolate._worker import __main__ as worker_main  # noqa: PLC0415

    # White-box: reader processes call(id=7) and cancel(id=7) before active_ctx is installed.
    raw = _protocol.encode({"op": "call", "id": 7, "method": "noop", "kwargs": {}}) + _protocol.encode(
        {"op": "cancel", "id": 7}
    )
    commands: queue.Queue[dict[str, object] | None] = queue.Queue()
    state_lock = threading.Lock()
    active_ctx: list[worker_main._RpcContext | None] = [None]
    queued_calls: set[int] = set()
    pending_cancels: set[int] = set()

    worker_main._read_commands(io.BytesIO(raw), commands, state_lock, active_ctx, queued_calls, pending_cancels)

    assert 7 in queued_calls
    assert 7 in pending_cancels

    # End-to-end: immediate should_stop triggers cooperative cancellation and leaves worker alive.
    script = tmp_path / "early_cancel.py"
    script.write_text(
        "import time\n"
        "def job(ctx):\n"
        "    for step in range(200):\n"
        "        ctx.raise_if_cancelled(step=step)\n"
        "        time.sleep(0.01)\n"
        "    return 'finished'\n"
        "def ping():\n"
        "    return 'pong'\n",
        encoding="utf-8",
    )
    with Worker(ExternalInterpreter(sys.executable), script) as worker:
        with pytest.raises(WorkerCancelledError):
            worker.call("job", should_stop=lambda: True)
        assert worker.call("ping") == "pong"


def test_protocol_preserves_zero_dimensional_scalar_ndarray_shape(tmp_path: Path) -> None:
    scalar = np.array(3.5, dtype=np.float32)
    decoded = _protocol.read_frame(io.BytesIO(_protocol.encode({"val": scalar})))
    assert decoded is not None
    assert isinstance(decoded["val"], np.ndarray)
    assert decoded["val"].shape == ()
    assert decoded["val"].dtype == np.float32
    assert float(decoded["val"]) == pytest.approx(3.5)

    script = tmp_path / "scalar_worker.py"
    script.write_text(
        "import numpy as np\n"
        "def echo(x):\n"
        "    return {'shape': list(x.shape), 'arr': x}\n",
        encoding="utf-8",
    )
    result = call(ExternalInterpreter(sys.executable), script, "echo", kwargs={"x": scalar})
    assert result["shape"] == []
    assert isinstance(result["arr"], np.ndarray)
    assert result["arr"].shape == ()
    assert float(result["arr"]) == pytest.approx(3.5)
