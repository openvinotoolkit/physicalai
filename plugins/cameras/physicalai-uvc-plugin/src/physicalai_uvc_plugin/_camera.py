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
from typing import TYPE_CHECKING, Any, Literal

from physicalai.capture.camera import Camera, ColorMode
from physicalai.config import export_config
from physicalai_uvc_plugin._camera_setting import CameraSetting
from physicalai_uvc_plugin.frame_interval import fix_zero_frame_intervals

if TYPE_CHECKING:
    from physicalai.capture.frame import Frame
    from physicalai_uvc_plugin.v4l2 import V4L2Camera
    from physicalai_uvc_plugin.v4l2._controls import V4L2CameraControls


def _current_index(device: dict[str, str | int]) -> str | int:
    """Return the video index the identity *device* resolves to now.

    The ``index`` stored in an identity goes stale when the camera is replugged,
    so it is only the fallback when the identity matches no single camera.
    """
    if not sys.platform.startswith("linux"):  # the path only drives V4L2, which is Linux-only
        return device.get("index", "0")

    from physicalai.capture.errors import CaptureError  # noqa: PLC0415

    from ._omnicamera import OmniCamera, omni_camera  # noqa: PLC0415

    try:
        target = OmniCamera._resolve_open_target(  # noqa: SLF001
            omni_camera.query(only_usable=False),
            device,
            require_usable=False,
        )
    except CaptureError:
        return device.get("index", "0")
    return target if isinstance(target, int) else target.index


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
        width: Requested frame width in pixels.
        height: Requested frame height in pixels.
        fps: Requested frames per second.
        color_mode: Pixel format for returned frames.
        backend: ``"omnicamera"`` (default on every platform), or ``"v4l2"`` on Linux.
        backend_options: Backend-specific overrides forwarded to the selected
            backend constructor.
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
        self._device_path: str | None = None

        self._inner: V4L2Camera | OmniCamera

        if backend == "v4l2":
            from .v4l2 import V4L2Camera  # noqa: PLC0415

            self._device_path = self._resolve_device_path()

            # Forward V4L2-specific overrides (e.g. num_buffers, pixel_format).
            # The facade's ``device`` maps to V4L2's ``device_path``.
            opts.setdefault("device_path", self._device_path)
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
        if sys.platform.startswith("linux") and self._backend == "omnicamera":
            self._device_path = self._resolve_device_path()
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

    def _resolve_device_path(self) -> str:
        """Return the Linux V4L2 device node path for ``self._device``."""
        device = self._device
        if isinstance(device, int) or (isinstance(device, str) and device.isdecimal()):
            return f"/dev/video{device}"
        if isinstance(device, str):
            return device
        if isinstance(device, dict):
            return f"/dev/video{_current_index(device)}"
        return f"/dev/video{device}"

    def _get_v4l2_controls(self) -> V4L2CameraControls | None:
        """Return a V4L2CameraControls instance on Linux, None otherwise.

        If the inner backend is V4L2Camera, reuses its shared-fd controls.
        If the inner backend is OmniCamera on Linux, returns a standalone
        controls instance that opens/closes a fd per call.
        """
        if not sys.platform.startswith("linux"):
            return None

        from .v4l2 import V4L2CameraControls  # noqa: PLC0415

        if self._device_path is None:
            self._device_path = self._resolve_device_path()
        return V4L2CameraControls(self._device_path)

    def get_settings(self) -> list[CameraSetting]:
        """List all available camera settings.

        Returns:
            The available settings reported by the active backend.
        """
        if (v4l2 := self._get_v4l2_controls()) is not None:
            return v4l2.list_controls()
        return self._inner.get_settings()

    def apply_settings(self, settings: CameraSetting | list[CameraSetting]) -> None:
        """Apply one or more camera settings.

        Read-only, inactive, and valueless settings are silently skipped.
        """
        items = [settings] if isinstance(settings, CameraSetting) else settings
        if (v4l2 := self._get_v4l2_controls()) is not None:
            for s in items:
                if s.value is None or s.read_only or s.inactive:
                    continue
                v4l2.set_control(int(s.id), s.value)
            return
        self._inner.apply_settings(settings)


__all__ = ["UVCCamera"]
