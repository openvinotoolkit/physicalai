# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import pynokhwa as omni_camera  # rename omni_camera references
from loguru import logger

from physicalai.capture.camera import Camera, ColorMode
from physicalai.capture.cameras.uvc._camera_setting import CameraSetting  # noqa: PLC2701
from physicalai.capture.errors import CaptureError, CaptureTimeoutError, NotConnectedError
from physicalai.capture.frame import Frame

if TYPE_CHECKING:
    from physicalai.capture.discovery import DeviceInfo


_MISSING_DEP_PKG = "omni_camera"
_MISSING_DEP_EXTRA = "capture"

_SYSFS_V4L2 = Path("/sys/class/video4linux")


class _UsbIdentity(NamedTuple):
    """USB identity of the device owning a V4L2 node."""

    devpath: str
    """USB device path, e.g. ``3-6.1``. Unique per physical port."""

    model_key: tuple[str, str, str]
    """``(idVendor, idProduct, serial)``.

    An unreported serial is empty, which is itself a collision key: udev omits
    it from the by-id name, so every unit of such a model claims one path.
    """


def _usb_identity(index: int) -> _UsbIdentity | None:
    """Return USB identity for the device behind ``/dev/video<index>``.

    On Linux, walk from ``/sys/class/video4linux/video<index>/device`` to the
    owning USB node and read ``idVendor``, ``idProduct``, and ``serial``.

    Returns:
        The owning device's identity, or None on non-Linux platforms and when
        sysfs does not expose the required attributes.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        path = (_SYSFS_V4L2 / f"video{index}" / "device").resolve(strict=True)
        while not (path / "idVendor").exists():
            if path.parent == path:
                return None
            path = path.parent
        attrs = tuple(
            (path / name).read_text().strip() if (path / name).exists() else ""
            for name in ("idVendor", "idProduct", "serial")
        )
    except OSError:
        return None
    return _UsbIdentity(devpath=path.name, model_key=cast("tuple[str, str, str]", attrs))


def _device_key(info: omni_camera.CameraInfo, usb: dict[int, _UsbIdentity | None]) -> str:
    """Key an entry by the camera behind it: its USB device path, or its own index.

    Returns:
        A key two entries share only when they are the same camera.
    """
    identity = usb.get(info.index)
    return identity.devpath if identity else str(info.index)


# Punctuation nokhwa keeps in a reported serial, see _reported_serial.
_NOKHWA_SERIAL_CHARS = frozenset("#+-.:=@")


def _reported_serial(sysfs_serial: str) -> str:
    """Spell a USB device's sysfs serial the way pynokhwa reports it.

    Mirrors ``encode_component`` in nokhwa's ``linux_port_name.rs`` (the
    fork pinned by pynokhwa 0.1.4): runs of characters outside
    ``[A-Za-z0-9#+-.:=@]`` become one ``_``, and trailing ``_`` are dropped.

    Returns:
        The serial as ``device_meta_json`` reports it.
    """
    out: list[str] = []
    for ch in sysfs_serial.strip():
        if (ch.isascii() and ch.isalnum()) or ch in _NOKHWA_SERIAL_CHARS:
            out.append(ch)
        elif not out or out[-1] != "_":
            out.append("_")
    return "".join(out).rstrip("_")


class _UsbStream(NamedTuple):
    """What sysfs says about a V4L2 node of a USB camera."""

    devpath: str
    """The USB device, e.g. ``2-1.1``: one per physical camera."""
    serial: str
    """The device's sysfs serial, raw."""
    interface: str
    """The USB configuration and interface the node belongs to, e.g. ``1.4``."""
    stream: int
    """The node's number within that interface (sysfs ``index``; 0 is the capture node)."""
    bus: str
    """The V4L2 ``bus_info`` of this USB device, ``usb-<controller>-<port path>``, or ``""`` if not derivable."""


def _usb_bus_info(usb_device: Path) -> str:
    """Spell a USB device's sysfs path the way V4L2 reports it as ``bus_info`` (and nokhwa as ``bus``).

    ``.../0000:00:0d.0/usb2/2-1/2-1.1`` is ``usb-0000:00:0d.0-1.1``: the host
    controller above the ``usbN`` root hub, then the port path.

    Returns:
        The bus, or ``""`` if the path has no ``usbN`` root hub.
    """
    parts = usb_device.parts
    roots = [i for i, part in enumerate(parts) if re.fullmatch(r"usb\d+", part)]
    _, sep, port = usb_device.name.partition("-")
    if not roots or roots[-1] == 0 or not sep:
        return ""
    return f"usb-{parts[roots[-1] - 1]}-{port}"


class _Usb(NamedTuple):
    """A node classified as a USB camera stream whose nokhwa and sysfs identities agree."""

    devpath: str
    serial: str
    bus: str
    interface: str
    stream: int


_CLEARED = "cleared"  # a node known not to be a USB camera (an IPU or platform capture node, a virtual device)
_UNKNOWN = "unknown"  # anything not positively one of the above


def _read_usb_stream(node: Path) -> _UsbStream | None:
    """Read the USB facts of the V4L2 class entry *node* (``/sys/class/video4linux/videoN``).

    Returns:
        The node's USB stream, or None if its device is not a USB interface.

    Raises:
        OSError: A link or attribute needed to tell cannot be read.
    """
    real = node.resolve(strict=True)
    device = real.parent.parent  # <device>/video4linux/videoN
    if (node / "device").resolve(strict=True) != device:
        msg = "device link does not match the node's sysfs path"
        raise OSError(msg)
    if (device / "subsystem").resolve(strict=True).name != "usb":
        return None
    (device / "bInterfaceNumber").read_text()
    stream = (real / "index").read_text().strip()
    _, sep, interface = device.name.partition(":")
    if not sep or not interface or not stream.isdecimal():
        msg = f"unexpected USB interface {device.name!r} or index {stream!r}"
        raise OSError(msg)
    serial = (device.parent / "serial").read_text().strip()
    return _UsbStream(device.parent.name, serial, interface, int(stream), _usb_bus_info(device.parent))


def _read_node(node: Path) -> tuple[Path, _UsbStream | None] | None:
    """Resolve the class entry *node* and read its USB facts; a virtual device has none.

    Returns:
        The node's sysfs path and its USB stream (None if not USB), or None
        if a link or attribute needed to tell cannot be read.
    """
    try:
        real = node.resolve(strict=True)
        if real.is_relative_to(_SYSFS_V4L2.parent.parent / "devices" / "virtual"):
            return real, None
        return real, _read_usb_stream(node)
    except OSError:
        return None


def _classify(index: int, meta: dict) -> _Usb | str:
    """Classify a node by what nokhwa reports and what sysfs says, both required to agree.

    Returns:
        ``_Usb`` for a USB camera stream (sysfs interface, ``bInterfaceNumber``,
        ``index`` and device serial readable; nokhwa's serial non-empty and
        equal to sysfs's in nokhwa's spelling; nokhwa's bus ``usb-...`` and
        equal to the bus sysfs gives for that device);
        ``_CLEARED`` for a node known not to be one (not under a ``usbN``
        bus, a readable non-USB subsystem or a virtual device, and a
        non-empty non-USB nokhwa bus); ``_UNKNOWN`` for anything else.
    """
    serial, bus = meta.get("serial") or "", meta.get("bus") or ""
    non_usb_bus = bool(bus) and not bus.startswith("usb-")
    read = _read_node(_SYSFS_V4L2 / f"video{index}")
    if read is None:
        return _UNKNOWN
    real, usb = read
    if usb is None:
        under_usb = any(re.fullmatch(r"usb\d+", part) for part in real.parts)
        return _CLEARED if non_usb_bus and not under_usb else _UNKNOWN
    if serial and bus.startswith("usb-") and bus == usb.bus and _reported_serial(usb.serial) == serial:
        return _Usb(usb.devpath, serial, bus, usb.interface, usb.stream)
    return _UNKNOWN


class _Snapshot(NamedTuple):
    """Both node queries and every node's classification, taken together."""

    infos: dict[int, omni_camera.CameraInfo]
    usable: frozenset[int]
    classes: dict[int, _Usb | str]
    consistent: bool
    """The two queries and sysfs list the same nodes, with the same metadata."""
    stable: bool
    """sysfs and the all-node query list the same nodes and metadata again after classifying."""


def _sysfs_nodes() -> set[int] | None:
    """Return the ``videoN`` numbers listed in sysfs, or None if it cannot be listed."""
    try:
        return {int(p.name[5:]) for p in _SYSFS_V4L2.iterdir() if re.fullmatch(r"video\d+", p.name)}
    except OSError:
        return None


def _take_snapshot() -> _Snapshot:
    infos = omni_camera.query(only_usable=False)
    usable = omni_camera.query(only_usable=True)
    by_index = {c.index: c for c in infos}
    consistent = (
        len(by_index) == len(infos)
        and _sysfs_nodes() == set(by_index)
        and all(c.index in by_index and by_index[c.index].device_meta_json == c.device_meta_json for c in usable)
    )
    classes = {i: _classify(i, dict(c.device_meta_json or {})) for i, c in by_index.items()}
    # A camera plugged in or out while the nodes were being classified is not
    # in that classification: list and query once more, both must still match.
    after = omni_camera.query(only_usable=False)
    stable = _sysfs_nodes() == set(by_index) and {c.index: c.device_meta_json for c in after} == {
        i: c.device_meta_json for i, c in by_index.items()
    }
    return _Snapshot(by_index, frozenset(c.index for c in usable), classes, consistent, stable)


def _decide(snapshot: _Snapshot, identity: dict) -> int | str:  # noqa: PLR0911 - one refusal per rule
    """Decide which node a camera moved off its saved port is, from one snapshot.

    Returns:
        The node's index, or why it cannot be opened. It opens only if every
        node is classified, nokhwa's bus and the sysfs USB device match one
        to one, no node is on the saved bus, the saved serial is on exactly
        one USB device, and exactly one node of it has the saved interface
        and stream and is usable.
    """
    if not snapshot.consistent:
        return "the camera queries and sysfs do not list the same video nodes"
    if not snapshot.stable:
        return "the cameras changed while it was being opened"
    if unknown := [i for i, c in snapshot.classes.items() if c == _UNKNOWN]:
        return f"{', '.join(f'/dev/video{i}' for i in sorted(unknown))} cannot be classified"
    usb = {i: c for i, c in snapshot.classes.items() if isinstance(c, _Usb)}
    pairs = {(c.bus, c.devpath) for c in usb.values()}
    if not len(pairs) == len({bus for bus, _ in pairs}) == len({dev for _, dev in pairs}):
        return "the reported buses and the USB devices do not match one to one"
    if any((c.device_meta_json or {}).get("bus") == identity["bus"] for c in snapshot.infos.values()):
        return f"a camera is on its saved port {identity['bus']!r}"
    if any(identity.get(k) is None or not str(identity.get(k)) for k in ("serial", "interface", "stream")):
        return "it does not name a serial, interface and stream to find the camera by"
    # Known limit: distinct raw serials with the same nokhwa spelling ("A 1", "A/1") cannot be told apart here.
    devices = {c.devpath for c in usb.values() if c.serial == identity["serial"]}
    if len(devices) != 1:
        return f"{len(devices)} cameras report serial {identity['serial']!r}"
    nodes = [
        i
        for i, c in usb.items()
        if c.devpath in devices and c.interface == identity["interface"] and c.stream == identity["stream"]
    ]
    if len(nodes) != 1:
        return (
            f"{len(nodes)} of its video nodes have interface {identity['interface']!r}, stream {identity['stream']!r}"
        )
    if nodes[0] not in snapshot.usable:
        return f"/dev/video{nodes[0]} cannot be opened"
    return nodes[0]


def _resolve_moved_camera(identity: dict, refusal: str) -> omni_camera.CameraInfo:
    """Open a camera moved off its saved, now empty, port, or raise the backend's *refusal*.

    Only asked when pynokhwa's lenient resolver refuses *identity*
    (*refusal* is that error), on Linux, for an identity with a saved bus
    and serial. ``_decide`` runs on two fresh snapshots and both must name
    the same node; every other outcome is the backend's refusal.

    Returns:
        The moved camera's node.

    Raises:
        CaptureError: *refusal*, with the reason it is not opened as a moved camera.
    """
    if not sys.platform.startswith("linux") or not identity.get("bus") or not identity.get("serial"):
        raise CaptureError(refusal)
    first = _decide(_take_snapshot(), identity)
    second = _take_snapshot()
    again = _decide(second, identity)
    if isinstance(first, int) and first == again:
        logger.info(f"Camera identity {identity!r} moved off its saved port: opening /dev/video{first}")
        return second.infos[first]
    reason = first if isinstance(first, str) else f"the cameras changed while it was being opened ({again})"
    msg = f"{refusal.removesuffix('.')}. Not opened as a camera moved to another port: {reason}."
    raise CaptureError(msg)


def _with_stream_identity(info: omni_camera.CameraInfo) -> dict:
    """Return *info*'s ``device_meta_json`` plus the USB ``interface`` and ``stream`` of its node.

    Added only if sysfs has them and the node is still the camera discovery
    reported: its sysfs serial (in nokhwa's spelling) and USB device (as a
    ``bus``) must equal the reported ones, otherwise the index may already
    belong to another camera.
    """
    meta = info.device_meta_json
    usb = _reported_usb_stream(info) if sys.platform.startswith("linux") else None
    return meta if usb is None else {**(meta or {}), "interface": usb.interface, "stream": usb.stream}


def _reported_usb_stream(info: omni_camera.CameraInfo) -> _UsbStream | None:
    """Return the USB stream sysfs shows at *info*'s index, if it is the camera *info* reports.

    Returns:
        The stream, or None if unreadable, not USB, or another camera's.
    """
    read = _read_node(_SYSFS_V4L2 / f"video{info.index}")
    usb = read[1] if read else None
    reported = info.device_meta_json or {}
    if usb is None or _reported_serial(usb.serial) != reported.get("serial") or usb.bus != reported.get("bus"):
        return None
    return usb


def _resolve_identity(identity: dict, *, resolve_strict: bool) -> omni_camera.CameraInfo:
    """Resolve a ``device_meta_json`` identity dict with pynokhwa's resolver.

    Its result and errors are kept, except that a lenient lookup it refuses
    goes on to ``_resolve_moved_camera``.

    Returns:
        The matching camera node.

    Raises:
        CaptureError: The identity is shared by more than one connected
            device or matches none.
    """
    matches = omni_camera.resolve_camera_for_device_meta_json(identity)
    if len(matches) > 1:
        msg = (
            f"Camera identity {identity!r} is shared by more than one connected device "
            "(duplicate or absent identity), so it cannot select a specific camera. "
            "Open the camera by video index (e.g. device=0 or device='/dev/video0') instead."
        )
    elif len(matches) == 1 and (not resolve_strict or matches[0].device_meta_json == identity):
        return matches[0]
    else:
        msg = f"No camera found matching {identity!r}"
    if resolve_strict:
        raise CaptureError(msg)
    return _resolve_moved_camera(identity, msg)


class OmniCamera(Camera):
    _POLL_INTERVAL_S = 0.001

    def __init__(
        self,
        *,
        device_id: int | str | dict = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        color_mode: ColorMode = ColorMode.RGB,
    ) -> None:
        super().__init__(color_mode=color_mode)
        self._device_id_raw = device_id
        self._width = width
        self._height = height
        self._fps = fps
        self._color_mode = color_mode
        self._connected = False
        self._sequence = 0
        self._cam: omni_camera.Camera | None = None
        self._last_frame: np.ndarray | None = None
        self._latest_frame: Frame | None = None
        self._last_timestamp = 0.0

    @staticmethod
    def _physical_cameras(infos: list[omni_camera.CameraInfo]) -> list[omni_camera.CameraInfo]:
        """Reduce a query list to one entry per physical camera.

        V4L2 lists a camera several times, once per ``/dev/videoN`` it exposes
        (capture, metadata, ...). Grouping those by USB device rather than by
        by-id path is what keeps twins that share a by-id name from collapsing
        into one camera.

        Args:
            infos: Raw query list.

        Returns:
            The lowest-indexed entry of each camera, which is its capture device.
        """
        usb = {info.index: _usb_identity(info.index) for info in infos}
        by_device: dict[str, omni_camera.CameraInfo] = {}
        for info in infos:
            device = _device_key(info, usb)
            if device not in by_device or info.index < by_device[device].index:
                by_device[device] = info
        return list(by_device.values())

    @staticmethod
    def _best_matches(infos: list[omni_camera.CameraInfo], device_id: str) -> list[omni_camera.CameraInfo]:
        """Score each camera's match against an opaque identity string.

        ``device_meta_json`` carries whatever fields a device happens to
        report -- a serial, a sensor port, a bus path, or something else
        entirely -- with no field guaranteed present, so *device_id* is
        matched against the reported name and against every value in that
        dict rather than a fixed set of keys.

        Args:
            infos: Raw query list.
            device_id: The identity string to match.

        Returns:
            The cameras with the highest match score, empty if none match at
            all. More than one entry means the identity does not single out
            a camera.
        """
        scored: list[tuple[int, omni_camera.CameraInfo]] = []
        for c in infos:
            meta_values = {str(v) for v in (c.device_meta_json or {}).values() if v is not None and str(v)}
            score = (device_id == c.name) + (device_id in meta_values)
            if score > 0:
                scored.append((score, c))

        if not scored:
            return []
        best = max(score for score, _ in scored)
        return [c for score, c in scored if score == best]

    @staticmethod
    def _resolve_open_target(
        infos: list[omni_camera.CameraInfo], device_id: int | str | dict, *, resolve_strict: bool = False
    ) -> omni_camera.CameraInfo | int:
        """Resolve *device_id* to something safe to hand to ``omni_camera.Camera``.

        Args:
            infos: Raw query list.
            device_id: Video index, ``/dev/videoN`` path, ``index:N``, an
                opaque identity string (matched against the reported name and
                ``device_meta_json`` values), or a ``device_meta_json``
                identity dict.
            resolve_strict: If device id is a dict, whether to match strict or to find the best match.

        Returns:
            A bare index when *device_id* names a video index -- opening it
            directly is what keeps a colliding camera's identity from
            resolving to the wrong twin. The matching ``CameraInfo`` when
            *device_id* names the camera's reported identity instead, so the
            backend can re-resolve it after the video indices have shifted.

        Raises:
            CaptureError: The requested index does not exist, or the
                requested identity is shared by more than one connected
                device or matches none (unless it names a camera moved off
                its now empty saved port, see ``_resolve_moved_camera``).
            ValueError: *device_id* is a device path string this platform
                does not support.
        """
        if isinstance(device_id, dict):
            return _resolve_identity(device_id, resolve_strict=resolve_strict)

        if isinstance(device_id, int):
            if not any(candidate.index == device_id for candidate in infos):
                msg = f"No camera found at index {device_id}"
                raise CaptureError(msg)
            return device_id

        # ``index:N`` is the backend's own spelling of a video index; it is
        # what a persisted device_id falls back to for a camera that reports
        # no identity of its own, so it can reach us again here.
        stripped = device_id.removeprefix("index:")
        if stripped.isdecimal():
            index = int(stripped)
        elif device_id.startswith("/dev/video"):
            suffix = device_id.removeprefix("/dev/video")
            if not suffix.isdecimal():
                msg = f"Invalid device path: {device_id}"
                raise ValueError(msg)
            index = int(suffix)
        else:
            matches = OmniCamera._best_matches(infos, device_id)
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                msg = (
                    f"Camera identity {device_id!r} is shared by more than one connected device "
                    "(duplicate or absent identity), so it cannot select a specific camera. "
                    "Open the camera by video index (e.g. device=0 or device='/dev/video0') instead."
                )
                raise CaptureError(msg)
            msg = (
                "OmniCamera backend does not support device path strings on this platform. "
                "Use an integer camera index or a matching camera identity instead."
            )
            raise CaptureError(msg)

        if not any(candidate.index == index for candidate in infos):
            msg = f"No camera found at index {index}"
            raise CaptureError(msg)
        return index

    def _resolve_format(self) -> omni_camera.CameraFormat:
        if self._cam is None:
            msg = "Camera cannot be opened"
            raise CaptureError(msg)

        fmts = self._cam.get_format_options()
        if not fmts:
            msg = (
                "Camera reports no supported formats. This typically means the device "
                "only outputs formats unsupported by the nokhwa backend (e.g. BGRA from "
                "a virtual camera like OBS Virtual Camera)."
            )
            raise CaptureError(msg)

        for f in fmts:
            if f.width == self._width and f.height == self._height and round(f.frame_rate) == round(self._fps):
                return f

        available = sorted({(f.width, f.height, int(f.frame_rate)) for f in fmts})
        available_str = ", ".join(f"{w}x{h}@{fps}" for w, h, fps in available)
        msg = (
            f"No camera format matching {self._width}x{self._height}@{self._fps}fps. Available formats: {available_str}"
        )
        raise CaptureError(msg)

    def connect(self, timeout: float = 5.0) -> None:
        # On macOS, nokhwa_initialize() fires an async AVFoundation permission
        # request at module import. If we query before that callback resolves,
        # the camera list may be empty. Retry briefly to give the TCC
        # callback time to deliver.
        # We use only_usable=False so that hardware indices match those
        # returned by discover(). Unsupported devices (e.g. BGRA-only
        # virtual cameras) are caught later in _resolve_format().
        query_deadline = time.monotonic() + 2.0
        infos_all = omni_camera.query(only_usable=False)
        infos_usable = omni_camera.query(only_usable=True)
        while not infos_all and time.monotonic() < query_deadline:
            time.sleep(0.1)
            infos_all = omni_camera.query(only_usable=False)
            infos_usable = omni_camera.query(only_usable=True)

        # Try to find target in usable devices first
        try:
            target = self._resolve_open_target(infos_usable, self._device_id_raw, resolve_strict=True)
        except CaptureError:
            target = self._resolve_open_target(infos_all, self._device_id_raw, resolve_strict=False)

        try:
            self._cam = omni_camera.Camera(target)
            fmt = self._resolve_format()

            self._cam.open(fmt)
        except RuntimeError as exc:
            if "FourCharCode" in str(exc):
                msg = (
                    f"Camera at index {self._device_id_raw} uses an unsupported pixel "
                    "format. This typically indicates a virtual or utility camera "
                    "(e.g. Nikon Webcam Utility, OBS Virtual Camera) that is not "
                    "compatible with the nokhwa backend."
                )
                raise CaptureError(msg) from exc
            raise

        frame_data = None
        seq = self._sequence
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # result could be None if camera is no connected yet
            result = None
            with contextlib.suppress(Exception):
                result = self._cam.poll_frame_np_with_seq()
            if result is not None:
                frame_data, seq = result
                break
            time.sleep(1.0 / self._fps)

        if frame_data is None:
            self._do_disconnect()
            msg = f"Timed out waiting for first frame after {timeout}s"
            raise CaptureTimeoutError(msg)

        self._last_frame = frame_data
        self._latest_frame = None
        self._last_timestamp = time.monotonic()
        self._connected = True
        self._sequence = seq

    def _do_disconnect(self) -> None:
        if self._cam is not None:
            self._cam.close()
        self._cam = None
        self._connected = False
        self._last_frame = None
        self._latest_frame = None
        self._last_timestamp = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def device_id(self) -> str:
        return str(self._device_id_raw)

    def _cache_frame(self, frame_data: np.ndarray, sequence: int) -> Frame:
        if self._latest_frame is None or sequence != self._sequence:
            converted = self._convert_color(frame_data)
            if sequence != self._sequence or self._last_frame is None:
                self._last_timestamp = time.monotonic()
            self._sequence = sequence
            self._last_frame = None
            self._latest_frame = Frame(data=converted, timestamp=self._last_timestamp, sequence=sequence)
        return self._latest_frame

    def read(self, timeout: float = 2.0) -> Frame:
        if not self._connected or self._cam is None:
            err = NotConnectedError()
            raise err

        deadline = time.monotonic() + timeout
        while True:
            try:
                result = self._cam.poll_frame_np_with_seq()
                if result is not None:
                    frame_data, seq = result
                    if frame_data is not None and seq != self._sequence:
                        return self._cache_frame(frame_data, seq)
                last_error = None
            except Exception as exc:  # noqa: BLE001
                last_error = exc

            if time.monotonic() >= deadline:
                if last_error is not None:
                    self._do_disconnect()
                    msg = f"Failed to read frame from device {self.device_id} within {timeout}s: {last_error}"
                    raise CaptureError(msg) from last_error
                msg = f"Timed out waiting for frame after {timeout}s"
                raise CaptureTimeoutError(msg)

            time.sleep(self._POLL_INTERVAL_S)

    def read_latest(self) -> Frame:
        if not self._connected or self._cam is None:
            err = NotConnectedError()
            raise err

        try:
            result = self._cam.poll_frame_np_with_seq()
            if result is not None:
                frame_data, seq = result
                if frame_data is not None:
                    return self._cache_frame(frame_data, seq)
        except Exception as exc:
            self._do_disconnect()
            msg = f"Failed to read frame from device: {self.device_id}"
            raise CaptureError(msg) from exc

        if self._latest_frame is not None:
            return self._latest_frame
        if self._last_frame is not None:
            return self._cache_frame(self._last_frame, self._sequence)

        msg = "No frame available"
        raise CaptureError(msg)

    def _convert_color(self, frame: np.ndarray) -> np.ndarray:
        if self._color_mode == ColorMode.RGB:
            return frame
        if self._color_mode == ColorMode.BGR:
            return frame[:, :, ::-1]
        if self._color_mode == ColorMode.GRAY:
            return np.dot(frame[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        return frame

    @classmethod
    def discover(cls, *, only_usable: bool = True) -> list[DeviceInfo]:
        from physicalai.capture.discovery import DeviceInfo  # noqa: PLC0415

        infos = omni_camera.query(only_usable=only_usable)

        return [
            DeviceInfo(
                device_id=str((info.device_meta_json or {}).get("serial") or f"index:{info.index}"),
                index=info.index,
                name=info.name,
                driver="uvc",
                hardware_payload=_with_stream_identity(info),
                manufacturer="",
                model=info.name,
                metadata={
                    "description": info.description,
                    "backend": "omnicamera",
                },
            )
            for info in cls._physical_cameras(infos)
        ]

    @classmethod
    def query_formats(cls, device_id: str | int | dict) -> list[tuple[int, int, int]]:
        """Query supported formats for a device without opening a stream.

        Args:
            device_id: Device index or unique_id string.

        Returns:
            Sorted list of ``(width, height, fps)`` tuples.
        """
        infos = omni_camera.query(only_usable=False)
        if isinstance(device_id, dict):
            cam = omni_camera.Camera(cls._resolve_open_target(infos, device_id))
        else:
            resolved_id: int | str = int(device_id) if str(device_id).isdecimal() else device_id
            cam = omni_camera.Camera(cls._resolve_open_target(infos, resolved_id))
        fmts = cam.get_format_options()
        return sorted({(f.width, f.height, int(f.frame_rate)) for f in fmts})

    def get_settings(self) -> list[CameraSetting]:
        if not self._connected or self._cam is None:
            raise NotConnectedError

        get_controls = getattr(self._cam, "get_controls", None)
        if not callable(get_controls):
            msg = "get_settings is not available for this OmniCamera build."
            raise NotImplementedError(msg)

        raw_controls = get_controls()
        if not isinstance(raw_controls, dict):
            raw_controls = dict(cast("Any", raw_controls))

        controls: list[CameraSetting] = []
        for name, ctrl in raw_controls.items():
            vr = ctrl.value_range
            has_range = len(vr) > 0

            controls.append(
                CameraSetting(
                    id=name,
                    name=name,
                    setting_type="integer",
                    min=vr.start if has_range else None,
                    max=vr[-1] if has_range else None,
                    step=vr.step if has_range else None,
                    default=None,
                    value=None,
                    inactive=not ctrl.is_active,
                    read_only=False,
                )
            )
        return controls

    def apply_settings(self, settings: CameraSetting | list[CameraSetting]) -> None:
        """Apply one or more camera settings.

        Read-only, inactive, and valueless settings are silently skipped.
        """
        raise NotImplementedError
