# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""UVC camera facade.

This module exposes :class:`~physicalai_uvc_plugin.UVCCamera` as the
user-facing entry point for "standard USB video cameras" (UVC devices).

The default backend is :class:`~physicalai_uvc_plugin._omnicamera.OmniCamera`
on every platform. Linux callers can explicitly select ``backend="v4l2"`` to use
:class:`~physicalai_uvc_plugin.v4l2.V4L2Camera`.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Literal, cast

from physicalai.capture.camera import Camera, ColorMode
from physicalai.config import export_config
from physicalai_uvc_plugin._camera_setting import CameraSetting
from physicalai_uvc_plugin.frame_interval import fix_zero_frame_intervals

if TYPE_CHECKING:
    from physicalai.capture.frame import Frame
    from physicalai_uvc_plugin.v4l2 import V4L2Camera
    from physicalai_uvc_plugin.v4l2._controls import V4L2CameraControls

    from ._omnicamera import OmniCamera


def _static_v4l2_path(device: int | str | dict[str, str | int]) -> str | None:
    """Return the device path a selector names without looking cameras up.

    Returns:
        ``/dev/videoN`` for a video index (``2``, ``"2"``, ``"index:2"`` or a
        dict whose only key is ``index``), the string itself for a path, or
        ``None`` when only discovery can tell which device the selector means.
        A dict with other identity keys such as a discovered
        ``hardware_payload`` is looked up, since its ``index`` goes stale
        when the camera is replugged.
    """
    if isinstance(device, int):
        return f"/dev/video{device}"
    if isinstance(device, dict):
        index = device.get("index")
        return f"/dev/video{index}" if index is not None and set(device) == {"index"} else None
    index_str = device.removeprefix("index:")
    if index_str.isdecimal():
        return f"/dev/video{index_str}"
    if device.startswith("/"):
        return device
    return None


@export_config(class_path="physicalai.capture.UVCCamera")
class UVCCamera(Camera):
    """Camera facade for UVC devices (USB Video Class).

    Args:
        device: Unified device selector.
            - On Linux (V4L2): ``0`` maps to ``/dev/video0``.
            - On macOS/Windows (OmniCamera): ``0`` maps to OmniCamera index ``0``.
            - An identity dict (e.g. ``{"uuid": ...}``, ``{"serial": ...}``) picks
              a camera by its reported metadata. Values are ``str`` or ``int`` and
              are kept as given, so ``"0x21230000c456366"`` stays a string.
            - An identity string such as the ``device_id`` that :meth:`discover`
              returns picks the camera that reports it.
            With ``backend="v4l2"`` an identity is looked up through V4L2
            discovery on every connect. A dict whose only key is ``index``
            opens ``/dev/video<index>`` directly; with other keys its ``index``
            is only the fallback when no single camera matches. Camera settings
            always go to the device that capture uses.
        width: Requested frame width in pixels.
        height: Requested frame height in pixels.
        fps: Requested frames per second.
        color_mode: Pixel format for returned frames.
        backend: ``"omnicamera"`` (default on every platform), or ``"v4l2"`` on Linux.
        backend_options: Backend-specific overrides forwarded to the selected
            backend constructor. A ``device_path`` (V4L2) or ``device_id``
            (OmniCamera) given here takes precedence over ``device``.
    """

    def __init__(
        self,
        *,
        device: int | str | dict[str, str | int] = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        color_mode: ColorMode = ColorMode.RGB,
        backend: Literal["v4l2", "omnicamera"] = "omnicamera",
        backend_options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(color_mode=color_mode)

        self._device = device
        self._backend = backend
        opts = dict(backend_options or {})

        self._inner: V4L2Camera | OmniCamera
        # Set when the V4L2 backend must look the device up by its identity.
        self._v4l2_identity: str | dict[str, str | int] | None = None

        if backend == "v4l2":
            from .v4l2 import V4L2Camera  # noqa: PLC0415

            # Forward V4L2-specific overrides (e.g. num_buffers, pixel_format).
            # The facade's ``device`` maps to V4L2's ``device_path`` unless
            # the options already name one.
            if "device_path" not in opts:
                device_path = _static_v4l2_path(device)
                if device_path is None and not isinstance(device, int):
                    # Looked up on connect, so it follows the camera across replugs.
                    self._v4l2_identity = device
                    # Until then show the last known node when the identity carries one.
                    index = device.get("index") if isinstance(device, dict) else None
                    device_path = str(device) if index is None else f"/dev/video{index}"
                opts["device_path"] = device_path
            self._inner = V4L2Camera(
                width=width,
                height=height,
                fps=fps,
                color_mode=color_mode,
                **opts,
            )
        elif backend == "omnicamera":
            from ._omnicamera import OmniCamera  # noqa: PLC0415

            # Forward OmniCamera-specific overrides while mapping facade
            # ``device`` to OmniCamera.device_id.
            opts.setdefault("device_id", device)
            self._inner = OmniCamera(
                width=width,
                height=height,
                fps=fps,
                color_mode=color_mode,
                **opts,
            )
        elif backend == "opencv":
            msg = "The 'opencv' backend has been removed. Use backend='omnicamera' or backend='v4l2' on Linux."
            raise ValueError(msg)
        else:
            msg = f"Unknown backend {backend!r}. Use 'omnicamera', or 'v4l2' on Linux."
            raise ValueError(msg)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self, timeout: float = 5.0) -> None:
        # A replugged UVC camera may report a 1/0 frame interval on Linux, which fails the open.
        fix_zero_frame_intervals()
        if self._v4l2_identity is not None and not self._inner.is_connected:
            cast("V4L2Camera", self._inner).device_path = self._linux_device_path()
        self._inner.connect(timeout=timeout)

    def _do_disconnect(self) -> None:
        self._inner.disconnect()

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def read(self, timeout: float = 2.0) -> Frame:
        return self._inner.read(timeout=timeout)

    def read_latest(self) -> Frame:
        return self._inner.read_latest()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._inner.is_connected

    @property
    def device_id(self) -> str:
        return self._inner.device_id

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    @classmethod
    def discover(cls, *, only_usable: bool = True) -> list[Any]:  # pragma: no cover - wrapper uses typed DeviceInfo
        from ._discover import discover_uvc  # noqa: PLC0415

        return discover_uvc(only_usable=only_usable)

    @classmethod
    def is_online(cls, device_id: int | str | dict) -> bool:
        """Return whether *device_id* currently resolves to an attached camera."""
        from ._omnicamera import OmniCamera  # noqa: PLC0415

        return OmniCamera.is_online(device_id)

    @classmethod
    def query_formats(cls, device_id: str) -> list[tuple[int, int, int]]:
        """Query supported formats without opening a stream.

        Args:
            device_id: Device index or unique_id string.

        Returns:
            Sorted list of ``(width, height, fps)`` tuples.
        """
        from ._omnicamera import OmniCamera  # noqa: PLC0415

        return OmniCamera.query_formats(device_id)

    # ------------------------------------------------------------------
    # Camera Settings
    # ------------------------------------------------------------------

    def _linux_device_path(self) -> str:
        """Return the ``/dev/videoN`` node of the camera that capture uses.

        The path comes from the backend's own device selection, so it also
        honours ``backend_options``. While connected it is the device that is
        open; otherwise the selector is resolved again. An identity dict that
        matches no single camera falls back to its stored ``index``.

        Raises:
            CaptureError: If the identity matches no single camera and has no
                ``index`` to fall back to.
        """
        if self._backend == "v4l2":
            inner = cast("V4L2Camera", self._inner)
            if self._v4l2_identity is None or inner.is_connected:
                return inner.device_path

            from physicalai.capture.errors import CaptureError  # noqa: PLC0415

            from .v4l2 import find_v4l2_device  # noqa: PLC0415

            try:
                return find_v4l2_device(self._v4l2_identity)
            except CaptureError:
                # Fall back to the last known node when the identity carries one.
                index = self._v4l2_identity.get("index") if isinstance(self._v4l2_identity, dict) else None
                if index is None:
                    raise
                return f"/dev/video{index}"

        return f"/dev/video{cast('OmniCamera', self._inner).video_index()}"

    def _get_v4l2_controls(self) -> V4L2CameraControls | None:
        """Return standalone V4L2 controls for the capture device on Linux, None otherwise.

        Each call on the returned instance opens and closes its own fd, so it
        also works before the camera is connected.
        """
        if not sys.platform.startswith("linux"):
            return None

        from .v4l2 import V4L2CameraControls  # noqa: PLC0415

        return V4L2CameraControls(self._linux_device_path())

    def get_settings(self) -> list[CameraSetting]:
        """List all available camera settings.

        Returns:
            The available settings reported by the active backend.
        """
        if self._backend == "v4l2" and self._inner.is_connected:
            # Reuse the controls bound to the open capture fd.
            return self._inner.get_settings()
        if (v4l2 := self._get_v4l2_controls()) is not None:
            return v4l2.list_controls()
        return self._inner.get_settings()

    def apply_settings(self, settings: CameraSetting | list[CameraSetting]) -> None:
        """Apply one or more camera settings.

        Read-only, inactive, and valueless settings are silently skipped.
        """
        if self._backend == "v4l2" and self._inner.is_connected:
            # Reuse the controls bound to the open capture fd.
            self._inner.apply_settings(settings)
            return
        items = [settings] if isinstance(settings, CameraSetting) else settings
        if (v4l2 := self._get_v4l2_controls()) is not None:
            for s in items:
                if s.value is None or s.read_only or s.inactive:
                    continue
                v4l2.set_control(int(s.id), s.value)
            return
        self._inner.apply_settings(settings)


__all__ = ["UVCCamera"]
