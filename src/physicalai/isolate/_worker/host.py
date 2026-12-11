# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host side of unified isolated workers: persistent RPC, streaming jobs, and direct CLI runs."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import subprocess  # noqa: S404  # nosec B404  # ruff: ignore[noqa-comments] - PIPE constants and TimeoutExpired only; isolate launches workers.
import tempfile
import threading
import time
import weakref
from collections import deque
from contextlib import ExitStack, contextmanager

# nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Self, cast

from physicalai.isolate._environment import PreparedEnvironment, locked_version  # noqa: PLC2701
from physicalai.isolate._runner import ExternalInterpreter, Session, run, start  # noqa: PLC2701
from physicalai.isolate._sources import _copy_tree  # noqa: PLC2701

from . import protocol as _protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
    from importlib.resources.abc import Traversable
    from types import TracebackType

logger = logging.getLogger(__name__)
_WORKER_ENTRYPOINT = resources.files("physicalai.isolate") / "_worker"
_PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
_STARTUP_TIMEOUT_SECONDS = 60.0
_CLOSE_TIMEOUT_SECONDS = 30.0
_CANCEL_GRACE_SECONDS = 5.0
_TERMINATE_GRACE_SECONDS = 5.0
_STDERR_TAIL_LINES = 30
_POLL_INTERVAL_SECONDS = 0.05
_SYNC_WAIT_SECONDS = 0.5


class WorkerProtocolError(RuntimeError):
    """Raised when a worker violates the host/worker protocol, fails handshake, or exits unexpectedly."""


class WorkerError(RuntimeError):
    """Raised when a worker handler raises an exception; the worker stays alive for further calls.

    Attributes:
        error: Name of the exception type raised in the worker.
        detail: Exception message reported by the worker.
    """

    def __init__(self, error: str, message: str) -> None:
        """Record the worker exception type and message."""
        super().__init__(f"Worker raised {error}: {message}")
        self.error = error
        self.detail = message


class WorkerCancelledError(RuntimeError):
    """Raised when a worker call is cancelled by the host.

    Attributes:
        step: Optional last completed step reported by the worker.
        data: Optional extra metadata attached to the cancellation.
    """

    def __init__(self, step: int | None = None, data: Mapping[str, Any] | None = None) -> None:
        """Record the cancelled step and optional metadata."""
        detail = f" after step {step}" if step is not None else ""
        super().__init__(f"Worker call cancelled{detail}.")
        self.step = step
        self.data = dict(data or {})


class _StreamEOF:
    pass


_STREAM_EOF = _StreamEOF()
_QueueItem = dict[str, Any] | BaseException | _StreamEOF


class Worker:
    """One isolated worker process supporting persistent RPC and cancel-aware streaming calls.

    The worker runs through :func:`physicalai.isolate.start` using private ``O_CLOEXEC``
    ``stdin``/``stdout`` pipes; framework output is redirected to ``stderr``, so neither
    ``print()`` nor child processes (such as ``torchrun`` ranks) can corrupt protocol frames
    or inherit protocol descriptors.

    The constructor performs a version handshake before any plugin handler code is imported.
    Calls are serialized; a handler exception raises :class:`WorkerError` while keeping the
    worker alive, whereas a broken stream or worker exit closes the session.
    """

    def __init__(
        self,
        target: PreparedEnvironment | ExternalInterpreter,
        entrypoint: str | os.PathLike[str] | Traversable,
        handler: str | None = None,
        *,
        package: str | None = None,
        expected_version: str | None = None,
        supported_versions: Callable[[str], bool] | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        capture_stderr: bool = False,
        log_label: str | None = None,
        startup_timeout: float = _STARTUP_TIMEOUT_SECONDS,
        close_timeout: float = _CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        """Start the worker and complete its version handshake.

        Args:
            target: Prepared environment or external interpreter running the worker.
            entrypoint: Single ``.py`` file or folder resource containing the worker module(s).
            handler: Optional ``module:attr``, ``module``, or ``attr`` target inside *entrypoint*.
            package: Optional distribution name checked during the startup handshake.
            expected_version: Exact version of *package* required; for a :class:`PreparedEnvironment`
                with *package* set, defaults to :func:`locked_version`.
            supported_versions: Optional predicate receiving the reported package version string
                and returning whether it is acceptable.
            env: Base environment variables for the worker; defaults to the host environment.
            cwd: Optional working directory for the worker.
            capture_stderr: Pipe worker stderr into Python logging and retain a diagnostic tail.
            log_label: Optional log prefix when *capture_stderr* is enabled.
            startup_timeout: Maximum seconds to wait for the startup handshake.
            close_timeout: Seconds :meth:`close` waits for clean exit before stopping the worker.
        """
        if expected_version is None and package is not None and isinstance(target, PreparedEnvironment):
            expected_version = locked_version(target.project, package)

        variables = _worker_variables(target, env)

        self._lock = threading.Lock()
        self._call_id = 0
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._stderr_thread: threading.Thread | None = None
        self._frames: queue.Queue[_QueueItem] = queue.Queue()
        self._resources = ExitStack()
        try:
            staged_entrypoint = self._resources.enter_context(_stage_worker_entrypoint(entrypoint))
            self.session = start(
                target,
                _WORKER_ENTRYPOINT,
                args=("--rpc", str(staged_entrypoint), handler or ""),
                cwd=cwd,
                env=variables,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if capture_stderr else None,
            )
            _, stdout = self._streams()
        except BaseException:
            if hasattr(self, "session"):
                self.session.close(timeout=0.5)
            self._resources.close()
            raise

        label = log_label or "isolate worker"
        if capture_stderr and self.session.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=_drain_stderr,
                args=(self.session.stderr, label, self._stderr_tail),
                name=f"{label}-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

        self._reader_thread = threading.Thread(
            target=_read_frames,
            args=(stdout, self._frames),
            name=f"{label}-reader",
            daemon=True,
        )
        self._reader_thread.start()

        self._finalizer = weakref.finalize(
            self,
            _stop_worker,
            self.session,
            self._resources,
            self._reader_thread,
            self._stderr_thread,
            close_timeout,
        )

        try:
            self.identity = self._handshake(
                package=package,
                expected_version=expected_version,
                supported_versions=supported_versions,
                timeout=startup_timeout,
            )
        except BaseException:
            self.close(force=True)
            raise

    @property
    def closed(self) -> bool:
        """Whether the worker has been closed."""
        return not self._finalizer.alive

    def call(
        self,
        method: str,
        /,
        *,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        cancel_grace: float = _CANCEL_GRACE_SECONDS,
        terminate_grace: float = _TERMINATE_GRACE_SECONDS,
        **kwargs: Any,  # noqa: ANN401  # ruff: ignore[noqa-comments] - JSON + ndarray RPC arguments.
    ) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary JSON + ndarray return value.
        """Invoke *method* on the worker handler and return its result.

        Args:
            method: Callable attribute name on the worker module or handler object.
            on_event: Optional callback ``(name, data)`` receiving streaming events emitted
                by the worker while the call runs (for example, ``"progress"``).
            should_stop: Optional polling predicate; when it returns ``True`` the host sends
                a cancellation frame and escalates to ``terminate`` / ``kill`` after grace periods.
            cancel_grace: Seconds to wait for cooperative cancellation before sending ``SIGTERM``.
            terminate_grace: Seconds to wait after ``SIGTERM`` before sending ``SIGKILL``.
            **kwargs: Structured arguments forwarded to the worker callable.

        Returns:
            The value returned by the worker callable.

        Raises:
            WorkerProtocolError: If the worker exited unexpectedly or sent a malformed frame.
            RuntimeError: If the worker is already closed.
        """
        with self._lock:
            if self.closed:
                msg = "The isolated worker is closed."
                raise RuntimeError(msg)
            self._call_id += 1
            call_id = self._call_id
            stdin, _ = self._streams()
            try:
                _protocol.write_frame(stdin, {"op": "call", "id": call_id, "method": method, "kwargs": kwargs})
            except (OSError, _protocol.ProtocolError) as exc:
                self.close(force=True)
                msg = f"Failed to send worker request {method!r}: {exc}{self._tail_suffix()}"
                raise WorkerProtocolError(msg) from exc

            return self._await_reply(
                stdin,
                call_id,
                on_event=on_event,
                should_stop=should_stop,
                cancel_grace=cancel_grace,
                terminate_grace=terminate_grace,
            )

    def close(self, *, force: bool = False) -> None:
        """Stop the worker and release resources.

        Args:
            force: When ``True``, skip the graceful ``close`` request and wait period,
                closing stdin and immediately stopping the worker process group.
        """
        if not force:
            self._finalizer()
            return
        if self._finalizer.detach() is not None:
            _stop_worker(
                self.session,
                self._resources,
                self._reader_thread,
                self._stderr_thread,
                timeout=0.0,
                force=True,
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def _streams(self) -> tuple[BinaryIO, BinaryIO]:
        if self.session.stdin is None or self.session.stdout is None:
            msg = "Worker protocol streams are not available."
            raise WorkerProtocolError(msg)
        return cast("BinaryIO", self.session.stdin), cast("BinaryIO", self.session.stdout)

    def _handshake(
        self,
        *,
        package: str | None,
        expected_version: str | None,
        supported_versions: Callable[[str], bool] | None,
        timeout: float,
    ) -> dict[str, Any]:
        stdin, _ = self._streams()
        try:
            _protocol.write_frame(stdin, {"op": "hello", "id": 0, "package": package})
        except (OSError, _protocol.ProtocolError) as exc:
            msg = f"Worker failed before completing its handshake: {exc}{self._tail_suffix()}"
            raise WorkerProtocolError(msg) from exc

        try:
            item = self._frames.get(timeout=timeout)
        except queue.Empty:
            msg = f"Worker did not complete its handshake within {timeout:.1f}s.{self._tail_suffix()}"
            raise TimeoutError(msg) from None

        if isinstance(item, _StreamEOF):
            self._wait_for_stderr_drain()
            msg = (
                f"Worker exited with status {self.session.poll()} before completing its handshake.{self._tail_suffix()}"
            )
            raise WorkerProtocolError(msg)
        if isinstance(item, BaseException):
            msg = f"Invalid worker handshake frame: {item}{self._tail_suffix()}"
            raise WorkerProtocolError(msg) from item
        return self._validate_handshake(item, package, expected_version, supported_versions)

    def _validate_handshake(
        self,
        frame: dict[str, Any],
        package: str | None,
        expected_version: str | None,
        supported_versions: Callable[[str], bool] | None,
    ) -> dict[str, Any]:
        if frame.get("op") == "error":
            msg = f"Worker handshake failed ({frame.get('error')}): {frame.get('message')}{self._tail_suffix()}"
            raise WorkerProtocolError(msg)
        if frame.get("op") != "hello_ok":
            msg = f"Expected hello_ok handshake, got {frame.get('op')!r}."
            raise WorkerProtocolError(msg)
        if frame.get("protocol") != _protocol.PROTOCOL_VERSION:
            msg = f"Unsupported worker protocol {frame.get('protocol')!r}."
            raise WorkerProtocolError(msg)
        if package is not None:
            reported_pkg = frame.get("package")
            reported_ver = frame.get("version")
            if not isinstance(reported_pkg, str) or _norm_name(reported_pkg) != _norm_name(package):
                msg = f"Worker reported unexpected package {reported_pkg!r}, expected {package!r}."
                raise WorkerProtocolError(msg)
            if not isinstance(reported_ver, str):
                msg = f"Worker handshake is missing a version for {package!r}."
                raise WorkerProtocolError(msg)
            if supported_versions is not None and not supported_versions(reported_ver):
                msg = f"Worker {package} version {reported_ver} is outside the supported range."
                raise WorkerProtocolError(msg)
            if expected_version is not None and reported_ver != expected_version:
                msg = f"Worker {package} version {reported_ver} does not match the required version {expected_version}."
                raise WorkerProtocolError(msg)
        return frame

    def _await_reply(
        self,
        stdin: BinaryIO,
        call_id: int,
        *,
        on_event: Callable[[str, dict[str, Any]], None] | None,
        should_stop: Callable[[], bool] | None,
        cancel_grace: float,
        terminate_grace: float,
    ) -> Any:  # noqa: ANN401
        cancelled_at: float | None = None
        terminated_at: float | None = None
        last_step: int | None = None
        poll_timeout = _POLL_INTERVAL_SECONDS if should_stop is not None else _SYNC_WAIT_SECONDS

        try:
            while True:
                item = _poll_queue(self._frames, poll_timeout)
                if item is not None:
                    done, value, last_step = self._consume_item(
                        item,
                        call_id=call_id,
                        on_event=on_event,
                        cancelled_at=cancelled_at,
                        last_step=last_step,
                    )
                    if done:
                        return value
                if should_stop is not None:
                    cancelled_at, terminated_at = self._check_cancel_escalation(
                        stdin,
                        call_id=call_id,
                        should_stop=should_stop,
                        cancelled_at=cancelled_at,
                        terminated_at=terminated_at,
                        cancel_grace=cancel_grace,
                        terminate_grace=terminate_grace,
                    )
        except (WorkerError, WorkerCancelledError, WorkerProtocolError):
            raise
        except BaseException:
            # Host callback error or interrupt while the worker is still mid-call: abort immediately.
            self.close(force=True)
            raise

    def _consume_item(
        self,
        item: _QueueItem,
        *,
        call_id: int,
        on_event: Callable[[str, dict[str, Any]], None] | None,
        cancelled_at: float | None,
        last_step: int | None,
    ) -> tuple[bool, Any, int | None]:
        if isinstance(item, _StreamEOF):
            status = self.session.poll()
            self.close(force=True)
            if cancelled_at is not None:
                raise WorkerCancelledError(last_step)
            msg = f"Isolated worker exited unexpectedly with status {status}.{self._tail_suffix()}"
            raise WorkerProtocolError(msg)
        if isinstance(item, BaseException):
            self.close(force=True)
            if cancelled_at is not None:
                raise WorkerCancelledError(last_step) from item
            msg = f"Isolated worker exchange failed: {item}{self._tail_suffix()}"
            raise WorkerProtocolError(msg) from item
        step = _progress_step(item)
        if step is not None:
            last_step = step
        done, value = self._dispatch_reply(item, call_id, on_event)
        return done, value, last_step

    def _check_cancel_escalation(
        self,
        stdin: BinaryIO,
        *,
        call_id: int,
        should_stop: Callable[[], bool],
        cancelled_at: float | None,
        terminated_at: float | None,
        cancel_grace: float,
        terminate_grace: float,
    ) -> tuple[float | None, float | None]:
        now = time.monotonic()
        if cancelled_at is None and should_stop():
            with contextlib.suppress(OSError, _protocol.ProtocolError):
                _protocol.write_frame(stdin, {"op": "cancel", "id": call_id})
            return now, terminated_at
        if cancelled_at is not None and self.session.poll() is None:
            if terminated_at is None and now - cancelled_at >= cancel_grace:
                logger.warning("Stopping unresponsive worker after %.1fs cancellation grace period.", cancel_grace)
                self.session.terminate()
                return cancelled_at, now
            if terminated_at is not None and now - terminated_at >= terminate_grace:
                self.session.kill()
                return cancelled_at, float("inf")
        return cancelled_at, terminated_at

    def _dispatch_reply(
        self,
        frame: dict[str, Any],
        call_id: int,
        on_event: Callable[[str, dict[str, Any]], None] | None,
    ) -> tuple[bool, Any]:
        op = frame.get("op")
        if op == "event":
            if on_event is not None:
                name = frame.get("name")
                data = frame.get("data")
                if not isinstance(name, str) or not isinstance(data, dict):
                    self.close(force=True)
                    msg = f"Malformed worker event frame: {frame!r}."
                    raise WorkerProtocolError(msg)
                on_event(name, data)
            return False, None
        if frame.get("id") not in {call_id, None}:
            self.close(force=True)
            msg = f"Worker reply id {frame.get('id')!r} did not match call {call_id}."
            raise WorkerProtocolError(msg)
        if op == "ok":
            return True, frame.get("value")
        if op == "error":
            raise WorkerError(str(frame.get("error")), str(frame.get("message")))
        if op == "cancelled":
            step = frame.get("step")
            step_int = step if isinstance(step, int) and not isinstance(step, bool) else None
            data = frame.get("data")
            raise WorkerCancelledError(step_int, data if isinstance(data, dict) else None)
        self.close(force=True)
        msg = f"Unknown worker reply op {op!r}."
        raise WorkerProtocolError(msg)

    def _wait_for_stderr_drain(self) -> None:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)

    def _tail_suffix(self) -> str:
        if not self._stderr_tail:
            return ""
        return "\nLast worker output:\n" + "\n".join(self._stderr_tail)


def call(
    target: PreparedEnvironment | ExternalInterpreter,
    entrypoint: str | os.PathLike[str] | Traversable,
    method: str,
    /,
    *,
    handler: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    package: str | None = None,
    expected_version: str | None = None,
    supported_versions: Callable[[str], bool] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    capture_stderr: bool = True,
    log_label: str | None = None,
) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary handler return value.
    """Start a worker for one RPC call, return its result, and close it cleanly.

    Returns:
        The value returned by *method* on the worker handler.
    """
    with Worker(
        target,
        entrypoint,
        handler=handler,
        package=package,
        expected_version=expected_version,
        supported_versions=supported_versions,
        env=env,
        cwd=cwd,
        capture_stderr=capture_stderr,
        log_label=log_label,
    ) as worker:
        return worker.call(method, on_event=on_event, should_stop=should_stop, **dict(kwargs or {}))


def run_handler(
    target: PreparedEnvironment | ExternalInterpreter,
    entrypoint: str | os.PathLike[str] | Traversable,
    method: str,
    /,
    *,
    handler: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> int:
    """Run a worker handler directly with inherited terminal streams and return its exit code.

    Uses :func:`physicalai.isolate.run`, so an interactive terminal is handed to the worker
    (prompts and Ctrl+C work naturally) and the handler receives a non-hosted context.

    Returns:
        Process exit status.
    """
    variables = _worker_variables(target, env)
    with _stage_worker_entrypoint(entrypoint) as staged:
        completed = run(
            target,
            _WORKER_ENTRYPOINT,
            args=("--direct", str(staged), handler or "", method, json.dumps(dict(kwargs or {}))),
            check=False,
            cwd=cwd,
            env=variables,
        )
    return completed.returncode


def run_command(
    target: PreparedEnvironment | ExternalInterpreter,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> int:
    """Run a console script or ``python`` inside *target* with inherited terminal streams.

    ``python`` as ``command[0]`` selects *target*'s interpreter; bare executable names are
    resolved against *target*'s scripts directory first. Uses :func:`physicalai.isolate.run`
    for terminal foreground hand-over and process-group cleanup.

    Returns:
        The command's exit status.

    Raises:
        ValueError: If *command* is empty.
    """
    if not command:
        msg = "A command must not be empty."
        raise ValueError(msg)
    variables = _worker_variables(target, env)
    completed = run(
        target,
        _WORKER_ENTRYPOINT,
        args=("--command", *command),
        check=False,
        cwd=cwd,
        env=variables,
    )
    return completed.returncode


@contextmanager
def _stage_worker_entrypoint(
    entrypoint: str | os.PathLike[str] | Traversable,
) -> Generator[Path, None, None]:
    if isinstance(entrypoint, (str, os.PathLike)):
        path = Path(entrypoint).expanduser().resolve()
        if not (path.is_file() or path.is_dir()):
            msg = f"Worker entrypoint must be an existing file or folder: {path}."
            raise FileNotFoundError(msg)
        yield path
        return
    if entrypoint.is_dir():
        with tempfile.TemporaryDirectory(prefix="physicalai-isolate-worker-") as temporary:
            path = Path(temporary).resolve() / "worker"
            _copy_tree(entrypoint, path, label="Worker entrypoint")
            yield path
        return
    with resources.as_file(entrypoint) as resource_path:
        path = Path(resource_path).resolve()
        if not path.is_file():
            msg = f"Worker entrypoint not found: {path}."
            raise FileNotFoundError(msg)
        yield path


def _read_frames(stdout: BinaryIO, frames: queue.Queue[_QueueItem]) -> None:
    try:
        while True:
            frame = _protocol.read_frame(stdout)
            if frame is None:
                frames.put(_STREAM_EOF)
                return
            frames.put(frame)
    except BaseException as exc:  # noqa: BLE001
        frames.put(exc)


def _poll_queue(frames: queue.Queue[_QueueItem], timeout: float) -> _QueueItem | None:
    try:
        return frames.get(timeout=timeout)
    except queue.Empty:
        return None


def _progress_step(frame: Mapping[str, Any]) -> int | None:
    if frame.get("op") != "event" or frame.get("name") != "progress":
        return None
    data = frame.get("data")
    if isinstance(data, dict):
        step = data.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            return step
    return None


def _drain_stderr(stream: BinaryIO, label: str, tail: deque[str]) -> None:
    for raw in iter(stream.readline, b""):
        text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if text:
            logger.info("%s: %s", label, text)
            tail.append(text)


def _stop_worker(
    session: Session,
    resources_stack: ExitStack,
    reader_thread: threading.Thread,
    stderr_thread: threading.Thread | None,
    timeout: float,
    *,
    force: bool = False,
) -> None:
    try:
        if session.poll() is None and session.stdin is not None:
            if not force:
                with contextlib.suppress(OSError, ValueError, _protocol.ProtocolError):
                    _protocol.write_frame(cast("BinaryIO", session.stdin), {"op": "close"})
            with contextlib.suppress(OSError):
                session.stdin.close()
        if force:
            if session.poll() is None:
                session.terminate()
        else:
            with contextlib.suppress(subprocess.TimeoutExpired):
                session.wait(timeout=timeout)
    finally:
        session.close(timeout=0.5 if force else 5.0)
        reader_thread.join(timeout=1.0)
        if stderr_thread is not None:
            stderr_thread.join(timeout=1.0)
        resources_stack.close()


def _worker_variables(
    target: PreparedEnvironment | ExternalInterpreter,
    env: Mapping[str, str] | None,
) -> dict[str, str]:
    variables = dict(os.environ if env is None else env)
    if _PROJECT_ENV not in variables and target.project is not None:
        variables[_PROJECT_ENV] = str(target.project)
    return variables


def _norm_name(name: str) -> str:
    return name.replace("_", "-").replace(".", "-").lower()


__all__ = [
    "Worker",
    "WorkerCancelledError",
    "WorkerError",
    "WorkerProtocolError",
    "call",
    "run_command",
    "run_handler",
]
