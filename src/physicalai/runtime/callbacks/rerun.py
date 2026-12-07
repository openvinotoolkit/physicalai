# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""In-process Rerun visualization callback."""

from __future__ import annotations

import colorsys
import ipaddress
import logging
import socket
import time
import types
from collections import deque
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from physicalai.config import export_config
from physicalai.runtime.callbacks.system_monitor import LocalSystemMonitor

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from physicalai.capture.frame import Frame
    from physicalai.runtime.callbacks.gpu_stats import GpuStatsSample
    from physicalai.runtime.callbacks.system_monitor import SystemMonitor
    from physicalai.runtime.events import InferenceEvent, LifecycleEvent, MetricsEvent, TickEvent

logger = logging.getLogger(__name__)

_DEFAULT_RERUN_PORT = 9876
_CONNECT_PREFLIGHT_S = 0.5


def _connect_port(addr: str) -> int:
    """Extract the port from a Rerun address.

    Accepts ``"host:port"`` and ``rerun(+http|+https)://host:port/proxy``.

    Returns:
        Port parsed from ``addr``.

    Raises:
        ValueError: If ``addr`` has no usable port.
    """
    msg = f"invalid connect_addr {addr!r}: expected 'host:port' or 'rerun(+http|+https)://host:port/proxy'"
    try:
        port = urlsplit(addr if "://" in addr else f"//{addr}").port
    except ValueError as exc:
        raise ValueError(msg) from exc
    if port is None:
        raise ValueError(msg)
    return port


class _MetricsHook:
    """``on_metrics``: skipped on an instance without a viewer; on the class, main's static ``on_metrics(event)``."""

    def __get__(self, obj: object, objtype: type | None = None) -> Any:  # noqa: ANN401
        if obj is None:
            return objtype._log_metrics  # type: ignore[union-attr]  # noqa: SLF001
        return types.MethodType(type(obj)._on_metrics_checked, obj)  # type: ignore[attr-defined]  # noqa: SLF001


@export_config(class_path="physicalai.runtime.RerunCallback")
class RerunCallback:
    """In-process Rerun logging for runtime visualization.

    Requires ``physicalai[observer-rerun]``.  Logs scalars and chunks every
    tick / inference event, and camera frames (from ``TickEvent.camera_frames``
    — the same values the action source saw that tick, no independent camera
    read) every ``image_decimation``-th source-updated tick (interpolated ticks
    carry no frames and are not counted). Camera names for the blueprint
    layout are discovered lazily from the first tick's ``camera_frames`` keys,
    so this callback never holds a ``Camera`` reference of its own.
    Host CPU/RAM and process CPU/resident memory are sampled at most once per
    second and shown alongside inference latency in one Monitoring sidebar. Both CPU
    percentages are normalized across all host logical cores, so 100% means the
    entire host CPU capacity. GPU utilization, memory, and temperature are queried
    in the background using ``nvidia-smi`` / ``xpu-smi`` when available. Missing
    tools, permissions, and unsupported counters do not prevent runtime use.
    Pass ``system_monitor`` to replace collection with a custom nonblocking
    :class:`~physicalai.runtime.callbacks.system_monitor.SystemMonitor`. The
    callback resets it on session start and owns its cleanup via ``close()``.

    Do NOT wrap with :class:`AsyncCallback` — Rerun's SDK already batches I/O
    asynchronously.  The ``AsyncCallback`` guard (rejects inners with action
    hooks) is not triggered because this class defines none, but wrapping would
    double the buffering with no benefit.

    ``mode`` selects where data goes:

    - ``"spawn"`` — launch a local viewer and stream to it. The port comes from
      ``connect_addr`` (default ``127.0.0.1:9876``); the host is ignored, since
      the viewer is always local. If a viewer is already listening on that
      port, the spawned process exits and the SDK attaches to the existing one.
    - ``"connect"`` — stream to an already-running viewer/gRPC server at
      ``connect_addr`` (``"host:port"`` or a full ``rerun(+http|+https)://host:port/proxy``
      URL). Use this for remote viewers or when you don't want the SDK to
      launch one. A numeric or ``localhost`` address is probed first (0.5 s
      in total, no DNS), since ``rr.connect_grpc`` waits 5 s on a closed port
      and ``rr.log`` then blocks once the SDK's send queue is full. If nothing
      answers, the callback logs nothing that session and probes again at the
      next start. The probe runs before the first initialization only; once
      connected, later starts do not probe. Named hosts and URLs without a
      valid port are not probed.
    - ``"save"`` — write to ``save_path``; ``connect_addr`` is unused.
    """

    def __init__(  # noqa: D107
        self,
        *,
        image_decimation: int = 3,
        log_images: bool = True,
        image_jpeg_quality: int | None = None,
        image_max_dim: int | None = None,
        mode: Literal["spawn", "save", "connect"] = "spawn",
        save_path: str | None = None,
        connect_addr: str | None = None,
        application_id: str = "physicalai-runtime",
        system_monitor: SystemMonitor | None = None,
    ) -> None:
        if mode == "save" and save_path is None:
            msg = "mode='save' requires save_path"
            raise ValueError(msg)
        if mode == "spawn" and connect_addr is not None:
            # Fail fast on a bad address rather than at the first tick.
            _connect_port(connect_addr)

        # Fail fast if rerun-sdk is not installed.
        import rerun as rr  # noqa: PLC0415, F401

        self._image_decimation = image_decimation
        self._log_images = log_images
        self._image_jpeg_quality = image_jpeg_quality
        self._image_max_dim = image_max_dim
        self._mode = mode
        self._save_path = save_path
        self._connect_addr = connect_addr
        self._application_id = application_id

        self._last_step: int = 0
        self._source_ticks: int = 0
        self._fps: float = 30.0
        self._multiplier: int = 1
        self._pred_horizon: int = 0
        self._initialized = False
        self._blueprint_updated = False
        self._camera_names: list[str] | None = None
        self._latencies: deque[float] = deque(maxlen=200)
        self._system_monitor = system_monitor if system_monitor is not None else LocalSystemMonitor()
        self._system_stats_rows = ""
        self._latency_stats_rows = ""
        self._gpu_stats_rows = ""
        self._viewer_missing = False

    def on_lifecycle(self, event: LifecycleEvent) -> None:  # noqa: D102
        if event.event == "start":
            self._source_ticks = 0
            self._system_monitor.reset()
            self._system_stats_rows = ""
            self._latency_stats_rows = ""
            self._gpu_stats_rows = ""
            self._latencies.clear()
            if not self._initialized:
                self._init_rerun(event.session_id, event.metadata)
        if not self._viewer_missing:
            self._log_lifecycle_marker(event)

    def on_tick(self, event: TickEvent) -> None:  # noqa: D102
        import rerun as rr  # noqa: PLC0415

        if self._viewer_missing:
            return
        self._last_step = event.step
        rr.set_time("step", sequence=event.step)
        rr.set_time("wall", timestamp=event.timestamp)

        rr.log("robot/joints", rr.Scalars([float(v) for v in event.robot_state.joint_positions]))

        if event.action_sent is not None:
            rr.log("robot/actions", rr.Scalars([float(v) for v in event.action_sent]))

        rr.log("queue/inference", rr.Scalars(0.0))
        rr.log("runtime/loop_duration_s", rr.Scalars(event.loop_duration_s))
        rr.log("runtime/sleep_time_s", rr.Scalars(event.sleep_time_s))
        rr.log("runtime/stale_obs", rr.Scalars(float(event.stale_obs)))
        self._log_system_stats()

        if self._camera_names is None:
            # Discover camera names from the first tick's already-read frames —
            # no independent camera reference needed. Resend the blueprint once
            # real names are known (same pattern as the horizon refinement in
            # on_inference below).
            self._camera_names = list(event.camera_frames.keys()) if self._log_images else []
            if self._camera_names:
                self._send_default_blueprint()

        if event.source_updated:
            if self._log_images and self._source_ticks % self._image_decimation == 0:
                self._log_camera_frames(event.camera_frames)
            self._source_ticks += 1

    @staticmethod
    def _log_metrics(event: MetricsEvent) -> None:
        """Log source-owned live values (currently just queue depth).

        Not every action source emits this (e.g. ``TeleopSource`` never does)
        — the queue panel is simply empty for those sessions.
        """
        import rerun as rr  # noqa: PLC0415

        queue_remaining = event.values.get("queue_remaining")
        if queue_remaining is None:
            return
        rr.set_time("step", sequence=event.step)
        rr.set_time("wall", timestamp=event.timestamp)
        rr.log("queue/remaining", rr.Scalars(float(queue_remaining)))

    def _on_metrics_checked(self, event: MetricsEvent) -> None:
        if not self._viewer_missing:
            self._log_metrics(event)

    on_metrics = _MetricsHook()

    def on_inference(self, event: InferenceEvent) -> None:  # noqa: D102
        import numpy as np  # noqa: PLC0415
        import rerun as rr  # noqa: PLC0415

        if self._viewer_missing:
            return
        horizon = event.chunk.shape[0]
        n_joints = event.chunk.shape[1]
        start_step = self._last_step + 1

        # Clear previous predictions so stale trajectories don't linger.
        if self._pred_horizon > 0:
            rr.set_time("step", sequence=self._last_step)
            rr.log("robot/predicted", rr.Clear(recursive=False))

        self._pred_horizon = horizon

        # Batch-log all prediction steps in one efficient send_columns call.
        # send_columns bypasses the thread-local time context, so the viewer's
        # "latest" cursor is not pushed to the last prediction step.
        # The step timeline runs at control rate (fps * multiplier); each predicted
        # action is reached on the last interpolated substep of its cycle.
        m = self._multiplier
        steps = start_step + (m - 1) + np.arange(horizon, dtype=np.int64) * m
        wall_times = event.timestamp + np.arange(horizon, dtype=np.float64) / self._fps

        # Scalars expects one float per row when logging a single series,
        # but for N joints we need N values per row → use partitioned columns.
        flat_scalars = event.chunk.astype(np.float64).ravel()
        rr.send_columns(
            "robot/predicted",
            indexes=[
                rr.TimeColumn("step", sequence=steps),
                rr.TimeColumn("wall", timestamp=wall_times),
            ],
            columns=rr.Scalars.columns(scalars=flat_scalars).partition(lengths=[n_joints] * horizon),
        )

        # Mark the inference event on the queue timeline (shows as a spike/refill).
        rr.set_time("step", sequence=self._last_step)
        rr.set_time("wall", timestamp=event.timestamp)
        rr.log("queue/inference", rr.Scalars(float(horizon)))
        rr.log("inference/latency_ms", rr.Scalars(event.latency_s * 1000.0))

        # Update the inference section without resampling system counters.
        self._latencies.append(event.latency_s)
        self._log_latency_table()

        # Re-send blueprint with correct horizon on first inference.
        if not self._blueprint_updated:
            self._blueprint_updated = True
            self._send_default_blueprint()

    def _init_rerun(self, session_id: str, metadata: dict[str, Any]) -> None:
        import rerun as rr  # noqa: PLC0415

        url = self._connect_url()
        self._viewer_missing = self._mode == "connect" and not _viewer_answers(url)
        if self._viewer_missing:
            logger.warning("No Rerun viewer at %s; Rerun logging is off until the next session", url)
            return
        rr.init(application_id=self._application_id, recording_id=session_id)
        if self._mode == "spawn":
            # The SDK hardcodes 127.0.0.1:9876 when spawning; pass the configured
            # port so spawn honors connect_addr too.
            rr.spawn(port=self._spawn_port())
        elif self._mode == "save" and self._save_path is not None:
            rr.save(self._save_path)
        elif self._mode == "connect":
            rr.connect_grpc(url=url)

        self._fps = metadata.get("fps", 30)
        self._multiplier = int(metadata.get("interpolation_multiplier", 1))
        self._joint_names: list[str] = metadata.get("joint_names", [])
        self._initialized = True

        self._send_series_styles()
        self._send_default_blueprint()

    def _spawn_port(self) -> int:
        """Port to spawn the local viewer on, derived from ``connect_addr``.

        Returns:
            The configured port, or Rerun's default when ``connect_addr`` is unset.
        """
        return _DEFAULT_RERUN_PORT if self._connect_addr is None else _connect_port(self._connect_addr)

    def _connect_url(self) -> str:
        """Rerun 0.22+ uses gRPC; a bare ``host:port`` becomes ``rerun+http://host:port/proxy``.

        Returns:
            The gRPC URL to connect to.
        """
        addr = self._connect_addr or f"127.0.0.1:{_DEFAULT_RERUN_PORT}"
        return (
            addr if addr.startswith(("rerun://", "rerun+http://", "rerun+https://")) else f"rerun+http://{addr}/proxy"
        )

    @staticmethod
    def _generate_joint_colors(n: int) -> list[list[int]]:
        """Generate N perceptually distinct colors via evenly-spaced hues.

        Returns:
            List of RGBA colors with values in [0, 255].
        """
        colors = []
        for i in range(n):
            hue = i / n
            r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.85)
            colors.append([int(r * 255), int(g * 255), int(b * 255), 255])
        return colors

    def _send_series_styles(self) -> None:
        """Set static visual style for series: solid lines for actions, dots for predicted."""
        import rerun as rr  # noqa: PLC0415

        names = self._joint_names or None
        n_joints = len(self._joint_names) if self._joint_names else 0
        joint_colors = self._generate_joint_colors(n_joints) if n_joints else None

        # Actions: distinct color per joint so you can identify each line
        action_names = [f"{n} (action)" for n in self._joint_names] if self._joint_names else None
        rr.log("robot/actions", rr.SeriesLines(widths=2.0, colors=joint_colors, names=action_names), static=True)
        # Predicted: same joint colors at lower alpha + cross markers to distinguish from action lines
        pred_names = [f"{n} (pred)" for n in self._joint_names] if self._joint_names else None
        pred_colors = [[r, g, b, 100] for r, g, b, _a in joint_colors] if joint_colors else None
        rr.log(
            "robot/predicted",
            rr.SeriesPoints(marker_sizes=4.0, colors=pred_colors, markers="cross", names=pred_names),
            static=True,
        )
        # Joints: same distinct colors as actions for consistency
        rr.log("robot/joints", rr.SeriesLines(widths=1.5, colors=joint_colors, names=names), static=True)
        # Queue: green line; inference: thin red vertical spikes
        rr.log("queue/remaining", rr.SeriesLines(widths=3.0, colors=[80, 200, 120, 255], names="queue"), static=True)
        rr.log("queue/inference", rr.SeriesLines(widths=1.5, colors=[220, 50, 50, 255], names="inference"), static=True)
        rr.log("runtime/utilization/cpu/host", rr.SeriesLines(names="Host CPU (%)"), static=True)
        rr.log("runtime/utilization/cpu/process", rr.SeriesLines(names="Process CPU (%)"), static=True)

    def _send_default_blueprint(self) -> None:
        """Send a default blueprint with robot plots, cameras, and live stats."""
        try:
            import rerun as rr  # noqa: PLC0415
            import rerun.blueprint as rrb  # noqa: PLC0415
        except ImportError:
            logger.debug("rerun.blueprint not available; skipping default blueprint")
            return

        camera_names = self._camera_names or []
        fps = int(self._fps)
        horizon = self._pred_horizon or int(fps * 1.5)  # best-guess until first inference

        # The viewer's cursor tracks the latest logged "step" value.
        # With send_columns, predictions are at [current+1 … current+horizon],
        # so the cursor sits roughly `horizon` steps ahead of the actual tick.
        # We size the visible window so actions and predictions get equal space:
        # lookback = 2*horizon → horizon steps of history + horizon steps of predictions.
        lookback = horizon * self._multiplier * 2
        actions_range = rrb.VisibleTimeRange(
            timeline="step",
            start=rrb.TimeRangeBoundary.cursor_relative(seq=-lookback),
            end=rrb.TimeRangeBoundary.cursor_relative(seq=0),
        )

        monitoring_view = rrb.Tabs(
            rrb.TextDocumentView(origin="/runtime/monitoring", name="Monitoring"),
            rrb.TimeSeriesView(origin="/runtime/utilization/cpu", name="CPU %"),
            rrb.TimeSeriesView(origin="/runtime/utilization/gpu", name="GPU %"),
            active_tab="Monitoring",
        )
        views: list[Any] = []
        if camera_names:
            views.append(rrb.Grid(contents=[rrb.Spatial2DView(origin=f"/camera/{n}", name=n) for n in camera_names]))
        views.extend([
            rrb.Tabs(
                rrb.TimeSeriesView(
                    origin="/robot",
                    contents=["/robot/actions", "/robot/predicted"],
                    name="Actions vs Predicted",
                    time_ranges=actions_range,
                ),
                rrb.TimeSeriesView(
                    origin="/robot/joints",
                    name="Joint State",
                    time_ranges=actions_range,
                ),
                active_tab="Actions vs Predicted",
            ),
            rrb.TimeSeriesView(
                origin="/queue",
                name="Action Queue",
                time_ranges=actions_range,
            ),
        ])

        blueprint = rrb.Blueprint(
            rrb.Horizontal(rrb.Vertical(*views), monitoring_view, column_shares=[3, 1]),
            rrb.SelectionPanel(state="collapsed"),
            rrb.TimePanel(state="expanded"),
        )
        try:
            rr.send_blueprint(blueprint, make_active=True, make_default=True)
        except Exception:
            logger.debug("Failed to send Rerun blueprint", exc_info=True)

    def _log_camera_frames(self, camera_frames: Mapping[str, Frame]) -> None:
        """Log camera images from the same frames the action source saw this tick.

        No independent camera read — ``camera_frames`` is exactly
        ``TickEvent.camera_frames``, already read once by the runtime.
        """
        import rerun as rr  # noqa: PLC0415

        for name, frame in camera_frames.items():
            data = frame.data
            if self._image_max_dim is not None:
                data = _downsample_to_max_dim(data, self._image_max_dim)

            if data.dtype.name == "uint16" and (data.ndim == 2 or (data.ndim == 3 and data.shape[2] == 1)):  # noqa: PLR2004
                # A depth map in millimetres; JPEG cannot carry 16 bits, so it is logged uncompressed.
                rr.log(f"camera/{name}", rr.DepthImage(data.reshape(data.shape[:2]), meter=1000.0))
                continue
            img = rr.Image(data)
            if self._image_jpeg_quality is not None:
                img = img.compress(jpeg_quality=self._image_jpeg_quality)
            rr.log(f"camera/{name}", img)

    def _log_lifecycle_marker(self, event: LifecycleEvent) -> None:
        import rerun as rr  # noqa: PLC0415

        rr.set_time("step", sequence=self._last_step)
        rr.set_time("wall", timestamp=event.timestamp)
        rr.log(
            f"runtime/lifecycle/{event.event}",
            rr.TextLog(f"{event.event}: {event.metadata}"),
        )

    def _log_system_stats(self) -> None:
        import rerun as rr  # noqa: PLC0415

        sample = self._system_monitor.poll()
        if sample is None:
            return
        if sample.system is not None:
            system = sample.system
            rr.log("runtime/utilization/cpu/host", rr.Scalars(system.host_cpu_percent))
            rr.log("runtime/utilization/cpu/process", rr.Scalars(system.process_cpu_percent))
            self._system_stats_rows = (
                f"| **Host CPU** | {system.host_cpu_percent:.1f}% |\n"
                f"| **Host RAM** | {system.host_memory_percent:.1f}% "
                f"({system.host_memory_used_bytes / 2**30:.2f} / {system.host_memory_total_bytes / 2**30:.2f} GiB) |\n"
                f"| **Process CPU** | {system.process_cpu_percent:.1f}% |\n"
                f"| **Process RAM (RSS)** | {system.process_rss_bytes / 2**20:.1f} MiB |"
            )
        if sample.gpu is not None:
            self._gpu_stats_rows = _format_gpu_stats(sample.gpu)
            for device in sample.gpu.devices:
                if device.utilization is not None:
                    rr.log(f"runtime/utilization/gpu/{device.device_id}", rr.Scalars(device.utilization))
        if sample.system is not None or sample.gpu is not None:
            self._log_monitoring()

    def close(self) -> None:
        """Close the owned system monitor without waiting for in-flight queries."""
        self._system_monitor.close()

    def _log_latency_table(self) -> None:
        import numpy as np  # noqa: PLC0415

        arr = np.array(self._latencies)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        last = float(arr[-1])
        n = len(arr)
        # Headroom = time the queue can sustain minus inference latency.
        # Positive = safe; negative = queue starved before next chunk arrives.
        queue_time = self._pred_horizon / self._fps if self._pred_horizon else 0
        headroom = queue_time - p99

        self._latency_stats_rows = (
            f"| **Last (round-trip)** | {last * 1000:.1f} ms |\n"
            f"| **p50** | {p50 * 1000:.1f} ms |\n"
            f"| **p95** | {p95 * 1000:.1f} ms |\n"
            f"| **p99** | {p99 * 1000:.1f} ms |\n"
            f"| **Queue headroom** | {headroom * 1000:.0f} ms |\n"
            f"| Samples | {n} |"
        )
        self._log_monitoring()

    def _log_monitoring(self) -> None:
        import rerun as rr  # noqa: PLC0415

        system = self._system_stats_rows or "| Status | Waiting for system sample |"
        inference = self._latency_stats_rows or "| Status | Waiting for inference |"
        gpu = self._gpu_stats_rows or "| Status | Waiting for GPU sample |"
        header = "| Metric | Value |\n|--------|-------|\n"
        md = (
            f"### Inference Latency\n\n{header}{inference}\n\n"
            f"### System\n\n{header}{system}\n\n"
            f"### GPU\n\n{header}{gpu}"
        )
        rr.log("runtime/monitoring", rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN))


def _viewer_answers(url: str) -> bool:
    """Probe a numeric or ``localhost`` viewer address within 0.5 s in total, without DNS.

    Each address gets an equal share of what is left of the budget, so a stalled
    127.0.0.1 still leaves ::1 at least half of it.

    Returns:
        False if every address refused or timed out. True if one answered, or if the URL is
        not probed: no port, an invalid port, or a host name other than ``localhost`` (the
        SDK then connects, or reports the bad address, as before).
    """
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return True
    if port is None or host is None:
        return True
    if host == "localhost":
        hosts = ["127.0.0.1", "::1"]
    else:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return True
        hosts = [host]
    addrs = []
    for candidate in hosts:
        try:
            addrs += socket.getaddrinfo(candidate, port, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)
        except OSError:
            continue
    deadline = time.monotonic() + _CONNECT_PREFLIGHT_S
    for i, (family, kind, proto, _, addr) in enumerate(addrs):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            with socket.socket(family, kind, proto) as sock:
                sock.settimeout(remaining / (len(addrs) - i))
                if sock.connect_ex(addr) == 0:
                    return True
        except OSError:
            continue
    return False


def _format_gpu_stats(sample: GpuStatsSample) -> str:
    rows = []
    for device in sample.devices:
        memory = _format_metric(device.memory_used_mib, " MiB")
        if device.memory_total_mib is not None or device.vendor == "NVIDIA":
            memory += f" / {_format_metric(device.memory_total_mib, ' MiB')}"
        rows.extend([
            f"| **{device.vendor} GPU {device.index}** | |",
            f"| Utilization | {_format_metric(device.utilization, '%')} |",
            f"| Memory | {memory} |",
            f"| Temperature | {_format_metric(device.temperature_c, ' °C')} |",
        ])
    rows.extend(f"| {vendor} | {message} |" for vendor, message in sample.unavailable.items())
    return "\n".join(rows)


def _format_metric(value: float | None, unit: str) -> str:
    return f"{value:g}{unit}" if value is not None else "N/A"


def _downsample_to_max_dim(data: np.ndarray, max_dim: int) -> np.ndarray:
    """Subsample image so the longer side is <= ``max_dim``. No-op if already smaller.

    Returns:
        Subsampled image. Does not modify input.
    """
    h, w = data.shape[:2]
    longer = max(h, w)
    if longer <= max_dim:
        return data
    stride = (longer + max_dim - 1) // max_dim  # ceil-divide
    return data[::stride, ::stride]
