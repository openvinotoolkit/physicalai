# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Built-in worker runner executed inside isolated environments.

Supports three launch modes selected by ``sys.argv[1]``:

- ``--rpc <entrypoint> <handler_spec>``: persistent or one-shot framed RPC
  worker over private, non-inheritable (``O_CLOEXEC``) ``stdin``/``stdout``
  descriptors. Redirects ``fd 0`` to ``/dev/null`` and ``fd 1`` to ``fd 2``
  before importing any plugin code, so framework ``print()``/logs and child
  processes (such as ``torchrun`` ranks) never corrupt frames or inherit
  protocol descriptors.
- ``--direct <entrypoint> <handler_spec> <method> <kwargs_json>``: runs a
  handler directly with inherited terminal streams (used for interactive CLIs).
- ``--command <executable> [args...]``: runs a console script or ``python``
  inside the environment with inherited terminal streams.

Python 3.10+ standard library only (``_protocol`` imports ``numpy`` lazily).
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import queue
import subprocess  # noqa: S404  # nosec B404  # ruff: ignore[noqa-comments] - runs caller argv lists with shell disabled.
import sys
import threading
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO


# Load the sibling protocol module directly by file path without registering
# "protocol" in sys.modules and immediately strip our own _worker directory from
# sys.path so plugin/framework ``import protocol`` or ``import host`` never collides.
def _load_protocol() -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - dynamic sibling module load.
    path = Path(__file__).resolve().with_name("protocol.py")
    spec = importlib.util.spec_from_file_location("_physicalai_isolate_protocol", path)
    if spec is None or spec.loader is None:
        msg = f"Cannot load isolate worker protocol from {path}."
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_protocol = _load_protocol()
_OWN_DIR = str(Path(__file__).resolve().parent)
sys.path[:] = [entry for entry in sys.path if entry != _OWN_DIR]

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
_RPC_MIN_ARGS = 2
_DIRECT_ARGC = 5


class _WorkerCancelledError(Exception):
    """Internal signal raised when a worker stops on host cancellation."""

    def __init__(self, step: int | None = None, **data: Any) -> None:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary metadata.
        super().__init__(f"Cancelled at step {step}.")
        self.step = step
        self.data = data


class _BaseContext:
    """Execution context optionally injected into worker handlers accepting ``ctx``."""

    CancelledError = _WorkerCancelledError

    def __init__(self, *, hosted: bool) -> None:
        self.hosted = hosted
        self.cancelled = threading.Event()
        raw_project = os.environ.get(_PROJECT_ENV)
        self.project: Path | None = Path(raw_project) if raw_project else None
        self._lock = threading.Lock()
        self._processes: list[subprocess.Popen[str]] = []

    def emit(self, name: str, **data: Any) -> None:  # noqa: ANN401  # ruff: ignore[noqa-comments] - subclass hook.
        """Send one structured event to the host; a no-op outside RPC mode."""

    def progress(self, step: int, total: int | None = None, metrics: Mapping[str, Any] | None = None) -> None:
        """Report a completed step; non-finite metrics are dropped."""
        numbers = {
            name: float(value)
            for name, value in (metrics or {}).items()
            if isinstance(name, str) and type(value) in {int, float} and math.isfinite(value)
        }
        self.emit("progress", step=step, total=total, metrics=numbers)

    def raise_if_cancelled(self, step: int | None = None) -> None:
        """Raise ``CancelledError`` if the host requested cancellation.

        Raises:
            _WorkerCancelledError: If cancellation has been requested.
        """
        if self.cancelled.is_set():
            raise _WorkerCancelledError(step)

    def _cancel(self) -> None:
        self.cancelled.set()
        with self._lock:
            processes = list(self._processes)
        for process in processes:
            with contextlib.suppress(OSError):
                process.terminate()

    def run_subprocess(
        self,
        command: Sequence[str],
        *,
        total: int | None = None,
        is_progress: Callable[[dict[str, Any]], bool] | None = None,
        parse_line: Callable[[str], Mapping[str, Any] | None] | None = None,
        **popen: Any,  # noqa: ANN401  # ruff: ignore[noqa-comments] - forwarded to subprocess.
    ) -> None:
        """Run a native command, forwarding output and optional structured progress.

        ``python`` runs this environment's interpreter; bare names resolve against
        the environment's console-scripts directory first. Outside RPC mode the
        command inherits terminal streams directly.

        Raises:
            _WorkerCancelledError: If the host cancelled the run.
            subprocess.CalledProcessError: If the command exited non-zero.
        """
        argv = [_resolve_executable(command[0]), *command[1:]]
        if not self.hosted:
            returncode = subprocess.call(argv, shell=False, **popen)  # noqa: S603  # nosec B603  # ruff: ignore[noqa-comments] - fixed argv.
            if returncode:
                raise subprocess.CalledProcessError(returncode, argv)
            return
        parse = _try_json if parse_line is None else parse_line
        # A stray non-UTF-8 byte in framework output must not abort the run.
        # nosemgrep: python.lang.compatibility.python36.python36-compatibility-Popen1 - Runtime requires Python 3.11+.
        process = subprocess.Popen(  # noqa: S603  # nosec B603  # ruff: ignore[noqa-comments] - fixed argv.
            argv,
            stdout=subprocess.PIPE,
            text=True,
            errors="replace",
            shell=False,
            **popen,
        )
        with self._lock:
            self._processes.append(process)
        if self.cancelled.is_set():
            with contextlib.suppress(OSError):
                process.terminate()
        step: int | None = None
        try:
            for line in process.stdout or ():
                sys.stderr.write(line)
                sys.stderr.flush()
                record = parse(line)
                if (
                    isinstance(record, Mapping)
                    and type(record.get("step")) is int
                    and (is_progress is None or is_progress(dict(record)))
                ):
                    rec_step: int = record["step"]
                    step = rec_step
                    raw_total = record.get("total")
                    rec_total = raw_total if type(raw_total) is int else total
                    metrics = {k: v for k, v in record.items() if k not in {"step", "total"}}
                    self.progress(rec_step, rec_total, metrics)
            returncode = process.wait()
        finally:
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        process.kill()
                    with contextlib.suppress(OSError):
                        process.wait(timeout=5.0)
            if process.stdout is not None:
                with contextlib.suppress(OSError):
                    process.stdout.close()
            with self._lock:
                if process in self._processes:
                    self._processes.remove(process)
        if self.cancelled.is_set():
            raise _WorkerCancelledError(step)
        if returncode:
            raise subprocess.CalledProcessError(returncode, argv)


class _RpcContext(_BaseContext):
    """Hosted RPC context emitting framed events over the private protocol pipe."""

    def __init__(self, call_id: int, send: Callable[[dict[str, Any]], None]) -> None:
        super().__init__(hosted=True)
        self._call_id = call_id
        self._send = send

    def emit(self, name: str, **data: Any) -> None:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary event payload.
        self._send({"op": "event", "id": self._call_id, "name": name, "data": data})


def _resolve_executable(name: str) -> str:
    if name == "python":
        return sys.executable
    if os.sep not in name and (os.altsep is None or os.altsep not in name):
        scripts = Path(sys.executable).parent
        candidates = (f"{name}.exe", name) if os.name == "nt" else (name,)
        for candidate in candidates:
            local = scripts / candidate
            if local.is_file():
                return str(local)
    return name


def _try_json(line: str) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary JSON line.
    try:
        return json.loads(line)
    except ValueError:
        return None


def _isolate_stdio() -> tuple[BinaryIO, BinaryIO]:
    """Claim private O_CLOEXEC protocol streams and redirect fd 0/1 safely.

    Returns:
        Binary ``(proto_in, proto_out)`` streams for the protocol channel.
    """
    proto_in_fd = os.dup(0)
    proto_out_fd = os.dup(1)
    if sys.platform == "win32":  # pragma: no cover - Windows binary mode for pipes.
        import msvcrt  # noqa: PLC0415

        msvcrt.setmode(proto_in_fd, os.O_BINARY)  # type: ignore[attr-defined]
        msvcrt.setmode(proto_out_fd, os.O_BINARY)  # type: ignore[attr-defined]
    devnull = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(devnull, 0)
    finally:
        os.close(devnull)
    os.dup2(2, 1)
    sys.stdin = open(0, encoding="utf-8", closefd=False)  # noqa: SIM115
    sys.stdout = open(1, "w", encoding="utf-8", closefd=False)  # noqa: SIM115
    return os.fdopen(proto_in_fd, "rb"), os.fdopen(proto_out_fd, "wb")


def _load_target(entrypoint: Path, handler_spec: str) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - plugin module/object.
    """Load the plugin's worker module or object without leaking unrelated folders.

    Returns:
        Loaded module, handler instance, or callable target.

    Raises:
        ValueError: If a folder entrypoint is missing a handler module name.
        ImportError: If a file entrypoint cannot be loaded.
    """
    # Ensure our own internal _worker directory stays off sys.path before loading plugin code.
    sys.path[:] = [entry for entry in sys.path if entry != _OWN_DIR]

    module_name, _, attr_name = handler_spec.partition(":")
    if entrypoint.is_dir():
        folder = str(entrypoint.resolve())
        if folder not in sys.path:
            sys.path.insert(0, folder)
        if not module_name or not all(part.isidentifier() for part in module_name.split(".")):
            msg = f"Folder worker entrypoint {entrypoint} requires a valid handler module name, got {module_name!r}."
            raise ValueError(msg)
        # Handler module comes from the trusted host caller for a staged plugin folder.
        # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import - trusted plugin handler.
        module = importlib.import_module(module_name)
    else:
        spec = importlib.util.spec_from_file_location("_physicalai_plugin_worker", entrypoint.resolve())
        if spec is None or spec.loader is None:
            msg = f"Cannot load worker module from {entrypoint}."
            raise ImportError(msg)
        module = importlib.util.module_from_spec(spec)
        sys.modules["_physicalai_plugin_worker"] = module
        spec.loader.exec_module(module)
        if module_name and not attr_name:
            # Allow passing handler="ClassName" or handler="func_name" for a single-file entrypoint.
            attr_name = module_name

    if not attr_name:
        return module
    target = getattr(module, attr_name)
    if inspect.isclass(target):
        return target()
    return target


def _resolve_callable(target: Any, method: str) -> Callable[..., Any]:  # noqa: ANN401  # ruff: ignore[noqa-comments] - dynamic plugin dispatch.
    if method == "__call__" and callable(target):
        return target
    fn = getattr(target, method, None)
    if callable(fn):
        return fn
    if callable(target) and getattr(target, "__name__", None) == method:
        return target
    msg = f"Worker handler does not define callable {method!r}."
    raise AttributeError(msg)


def _ctx_parameter(fn: Callable[..., Any]) -> inspect.Parameter | None:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    return signature.parameters.get("ctx")


def _invoke(target: Any, method: str, kwargs: Mapping[str, Any], ctx: _BaseContext) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary handler return value.
    fn = _resolve_callable(target, method)
    ctx_param = _ctx_parameter(fn)
    if ctx_param is None:
        return fn(**kwargs)
    if ctx_param.kind is inspect.Parameter.POSITIONAL_ONLY:
        return fn(ctx, **kwargs)
    return fn(**{**kwargs, "ctx": ctx})


def _handle_hello(message: Mapping[str, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "op": "hello_ok",
        "protocol": _protocol.PROTOCOL_VERSION,
        "python": platform.python_version(),
    }
    package = message.get("package")
    if package is not None:
        if not isinstance(package, str) or not package:
            msg = f"Invalid package name {package!r}."
            raise ValueError(msg)
        identity["package"] = package
        identity["version"] = importlib.metadata.version(package)
    return identity


def _extract_call_args(frame: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    method = frame.get("method")
    kwargs = frame.get("kwargs", {})
    if not isinstance(method, str) or not isinstance(kwargs, dict):
        msg = "Call frame requires string 'method' and dict 'kwargs'."
        raise TypeError(msg)
    return method, kwargs


def _dispatch_rpc_call(
    frame: Mapping[str, Any],
    call_id: int,
    ctx: _RpcContext,
    get_target: Callable[[], Any],
    send: Callable[[Mapping[str, Any]], None],
) -> None:
    try:
        target = get_target()
        method, kwargs = _extract_call_args(frame)
        value = _invoke(target, method, kwargs, ctx)
        send({"op": "ok", "id": call_id, "value": value})
    except _WorkerCancelledError as exc:
        send({"op": "cancelled", "id": call_id, "step": exc.step, "data": exc.data})
    except SystemExit as exc:
        if exc.code in {0, None}:
            send({"op": "ok", "id": call_id, "value": None})
        else:
            send({"op": "error", "id": call_id, "error": "SystemExit", "message": str(exc.code)})
    except Exception as exc:  # noqa: BLE001  # ruff: ignore[noqa-comments] - keep worker alive after handler errors.
        if ctx.cancelled.is_set():
            send({"op": "cancelled", "id": call_id, "step": None, "data": {}})
        else:
            traceback.print_exc(file=sys.stderr)
            send({"op": "error", "id": call_id, "error": type(exc).__name__, "message": str(exc)})


def _reply_hello(frame: Mapping[str, Any], call_id: int, send: Callable[[Mapping[str, Any]], None]) -> None:
    try:
        send(_handle_hello(frame))
    except Exception as exc:  # noqa: BLE001  # ruff: ignore[noqa-comments] - surface startup errors cleanly.
        traceback.print_exc(file=sys.stderr)
        send({"op": "error", "id": call_id, "error": type(exc).__name__, "message": str(exc)})


def _read_commands(
    proto_in: BinaryIO,
    commands: queue.Queue[dict[str, Any] | None],
    state_lock: threading.Lock,
    active_ctx: list[_RpcContext | None],
    queued_calls: set[int],
    pending_cancels: set[int],
) -> None:
    try:
        while True:
            frame = _protocol.read_frame(proto_in)
            if frame is None:
                commands.put(None)
                return
            op = frame.get("op")
            frame_id = frame.get("id")
            if op == "cancel":
                target_ctx: _RpcContext | None = None
                with state_lock:
                    current = active_ctx[0]
                    if current is not None and (frame_id is None or current._call_id == frame_id):  # noqa: SLF001
                        target_ctx = current
                    elif isinstance(frame_id, int) and not isinstance(frame_id, bool) and frame_id in queued_calls:
                        pending_cancels.add(frame_id)
                if target_ctx is not None:
                    target_ctx._cancel()  # noqa: SLF001
                continue
            if op == "call" and isinstance(frame_id, int) and not isinstance(frame_id, bool):
                with state_lock:
                    queued_calls.add(frame_id)
            commands.put(frame)
            if op == "close":
                return
    except Exception:  # noqa: BLE001  # ruff: ignore[noqa-comments] - reader exits cleanly on broken pipe.
        commands.put(None)


def _serve_rpc(entrypoint: Path, handler_spec: str) -> int:
    proto_in, proto_out = _isolate_stdio()
    write_lock = threading.Lock()
    state_lock = threading.Lock()
    active_ctx: list[_RpcContext | None] = [None]
    queued_calls: set[int] = set()
    pending_cancels: set[int] = set()
    commands: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def send(message: Mapping[str, Any]) -> None:
        with write_lock:
            _protocol.write_frame(proto_out, message)

    threading.Thread(
        target=_read_commands,
        args=(proto_in, commands, state_lock, active_ctx, queued_calls, pending_cancels),
        name="physicalai-worker-reader",
        daemon=True,
    ).start()
    loaded: list[Any] = []

    def get_target() -> Any:  # noqa: ANN401
        if not loaded:
            loaded.append(_load_target(entrypoint, handler_spec))
        return loaded[0]

    try:
        while True:
            frame = commands.get()
            if frame is None or frame.get("op") == "close":
                return 0
            op = frame.get("op")
            call_id = frame.get("id", 0)
            if op == "hello":
                _reply_hello(frame, call_id, send)
            elif op == "call":
                ctx = _RpcContext(call_id, send)
                with state_lock:
                    queued_calls.discard(call_id)
                    active_ctx[0] = ctx
                    already_cancelled = call_id in pending_cancels
                    pending_cancels.discard(call_id)
                if already_cancelled:
                    ctx._cancel()  # noqa: SLF001
                try:
                    _dispatch_rpc_call(frame, call_id, ctx, get_target, send)
                finally:
                    with state_lock:
                        active_ctx[0] = None
                        pending_cancels.discard(call_id)
            else:
                send({"op": "error", "id": call_id, "error": "ValueError", "message": f"Unknown op {op!r}."})
    finally:
        for stream in (proto_in, proto_out):
            with contextlib.suppress(OSError):
                stream.close()


def _run_direct(entrypoint: Path, handler_spec: str, method: str, kwargs_json: str) -> int:
    ctx = _BaseContext(hosted=False)
    target = _load_target(entrypoint, handler_spec)
    kwargs = json.loads(kwargs_json)
    if not isinstance(kwargs, dict):
        msg = "Direct handler kwargs must be a JSON object."
        raise TypeError(msg)
    try:
        result = _invoke(target, method, kwargs, ctx)
    except _WorkerCancelledError:
        return 130
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except SystemExit as exc:
        if exc.code in {0, None}:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        sys.stderr.write(f"{exc.code}\n")
        return 1
    return result if isinstance(result, int) and not isinstance(result, bool) else 0


def _run_command(command: Sequence[str]) -> int:
    if not command:
        sys.stderr.write("usage: --command EXECUTABLE [ARGS...]\n")
        return 2
    argv = [_resolve_executable(command[0]), *command[1:]]
    return subprocess.call(argv, shell=False)  # noqa: S603  # nosec B603  # ruff: ignore[noqa-comments] - fixed argv.


def main(argv: Sequence[str]) -> int:
    """Dispatch worker launch mode.

    Returns:
        Worker process exit code.
    """
    code = 2
    if not argv:
        sys.stderr.write("Missing worker mode.\n")
    elif argv[0] == "--rpc":
        if len(argv) < _RPC_MIN_ARGS:
            sys.stderr.write("usage: --rpc ENTRYPOINT [HANDLER]\n")
        else:
            handler_spec = argv[2] if len(argv) > _RPC_MIN_ARGS else ""
            code = _serve_rpc(Path(argv[1]), handler_spec)
    elif argv[0] == "--direct":
        if len(argv) != _DIRECT_ARGC:
            sys.stderr.write("usage: --direct ENTRYPOINT HANDLER METHOD KWARGS_JSON\n")
        else:
            code = _run_direct(Path(argv[1]), argv[2], argv[3], argv[4])
    elif argv[0] == "--command":
        code = _run_command(argv[1:])
    else:
        sys.stderr.write(f"Unknown worker mode {argv[0]!r}.\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
