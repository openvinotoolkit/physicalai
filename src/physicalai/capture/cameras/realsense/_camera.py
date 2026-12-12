# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyrealsense2 as rs
from loguru import logger

from physicalai.capture.camera import Camera, ColorMode
from physicalai.capture.errors import CaptureError, CaptureTimeoutError, NotConnectedError
from physicalai.capture.frame import Frame
from physicalai.capture.mixins.depth import DepthMixin
from physicalai.config import export_config

from ._align import ScaledDepthAligner

if TYPE_CHECKING:
    from physicalai.capture.discovery import DeviceInfo


@export_config(class_path="physicalai.capture.RealSenseCamera")
class RealSenseCamera(DepthMixin, Camera):
    """RealSense color camera with opt-in aligned depth capture."""

    def __init__(
        self,
        *,
        serial_number: str,
        fps: int = 30,
        width: int = 640,
        height: int = 480,
        color_mode: ColorMode = ColorMode.RGB,
        enable_depth: bool = False,
        depth_width: int | None = None,
        depth_height: int | None = None,
        aligned_depth_width: int | None = None,
        aligned_depth_height: int | None = None,
    ) -> None:
        """Configure color capture and optional depth streaming.

        Args:
            serial_number: Serial number of the camera to open.
            fps: Requested frame rate for enabled streams.
            width: Color stream width in pixels.
            height: Color stream height in pixels.
            color_mode: Output color format.
            enable_depth: Stream depth and align it to color when True. Leave
                False for color-only capture to avoid unused USB transfers.
            depth_width: Depth stream width; defaults to the color width.
                Only used when enable_depth is True.
            depth_height: Depth stream height; defaults to the color height.
                Only used when enable_depth is True.
            aligned_depth_width: Output width of the aligned depth frame;
                defaults to the color width. Only used when enable_depth is True.
            aligned_depth_height: Output height of the aligned depth frame;
                defaults to the color height. Only used when enable_depth is True.

        Raises:
            ValueError: If ``aligned_depth_width`` or ``aligned_depth_height`` is
                provided and not positive.
        """
        if aligned_depth_width is not None and aligned_depth_width <= 0:
            msg = f"aligned_depth_width must be positive, got {aligned_depth_width}"
            raise ValueError(msg)
        if aligned_depth_height is not None and aligned_depth_height <= 0:
            msg = f"aligned_depth_height must be positive, got {aligned_depth_height}"
            raise ValueError(msg)

        super().__init__(color_mode=color_mode)
        self._serial_number = serial_number
        self._fps = fps
        self._width = width
        self._height = height
        self._color_mode = color_mode
        self._enable_depth = enable_depth
        self._depth_width = width if depth_width is None else depth_width
        self._depth_height = height if depth_height is None else depth_height
        self._aligned_depth_width = width if aligned_depth_width is None else aligned_depth_width
        self._aligned_depth_height = height if aligned_depth_height is None else aligned_depth_height
        self._connected = False
        self._sequence = 0
        self._depth_sequence = 0
        self._last_timestamp: float = 0.0
        self._pipeline: Any | None = None
        self._config: Any | None = None
        self._align: Any | None = None
        self._scaled_aligner: ScaledDepthAligner | None = None
        self._last_frameset: Any | None = None
        self._latest_color_frame: Frame | None = None

    def connect(self, timeout: float = 5.0) -> None:
        """Open the RealSense pipeline and confirm first frame.

        Raises:
            CaptureError: If the pipeline fails to start.
            CaptureTimeoutError: If no first frame arrives in time.
        """
        rs_any = cast("Any", rs)  # cast to Any to avoid false positive "missing-attribute"
        pipeline_factory = rs_any.pipeline
        config_factory = rs_any.config
        stream = rs_any.stream
        frame_format = rs_any.format

        self._pipeline = pipeline_factory()
        self._config = config_factory()
        self._config.enable_device(self._serial_number)
        self._config.enable_stream(stream.color, self._width, self._height, frame_format.rgb8, self._fps)
        if self._enable_depth:
            self._config.enable_stream(
                stream.depth,
                self._depth_width,
                self._depth_height,
                frame_format.z16,
                self._fps,
            )

        try:
            profile = self._pipeline.start(self._config)
        except RuntimeError as err:
            self._pipeline = None
            self._config = None
            msg = "Failed to start RealSense pipeline"
            raise CaptureError(msg) from err

        self._align = None
        self._scaled_aligner = None
        if self._enable_depth:
            if (self._aligned_depth_width, self._aligned_depth_height) == (self._width, self._height):
                self._align = rs_any.align(stream.color)
            else:
                try:
                    self._scaled_aligner = ScaledDepthAligner.from_pipeline_profile(
                        rs_any,
                        profile,
                        width=self._aligned_depth_width,
                        height=self._aligned_depth_height,
                        fps=self._fps,
                    )
                except Exception as err:
                    self._do_disconnect()
                    msg = "Failed to initialize scaled RealSense depth aligner"
                    raise CaptureError(msg) from err
        timeout_ms = int(timeout * 1000)
        try:
            first_frameset = self._pipeline.wait_for_frames(timeout_ms)
        except RuntimeError as err:
            self._do_disconnect()
            msg = f"Timed out waiting for first frame after {timeout}s"
            raise CaptureTimeoutError(msg) from err

        self._last_frameset = self._align.process(first_frameset) if self._align is not None else first_frameset
        self._latest_color_frame = None
        self._connected = True
        self._sequence = 0
        self._depth_sequence = 0
        logger.info(f"RealSense camera {self._serial_number} connected ({self._width}x{self._height} @ {self._fps}fps)")

    def _do_disconnect(self) -> None:
        if self._scaled_aligner is not None:
            self._scaled_aligner.close()
        self._scaled_aligner = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:  # noqa: BLE001
                logger.debug(f"Error stopping RealSense pipeline {self._serial_number}")
        self._pipeline = None
        self._config = None
        self._align = None
        self._last_frameset = None
        self._latest_color_frame = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def depth_enabled(self) -> bool:
        """Whether the aligned depth stream was requested (``enable_depth=True``)."""
        return self._enable_depth

    @property
    def device_id(self) -> str:
        """Backend-specific identifier for this camera.

        Returns:
            Stable ``realsense:<serial>`` device identifier.
        """
        return f"realsense:{self._serial_number}"

    def read(self, timeout: float = 2.0) -> Frame:
        """Read the next color frame.

        Returns:
            Captured color frame.

        Raises:
            NotConnectedError: If camera is not connected.
            CaptureTimeoutError: If no frame arrives before timeout.
            CaptureError: If color frame extraction fails.
        """
        if not self._connected or self._pipeline is None:
            raise NotConnectedError

        timeout_ms = int(timeout * 1000)
        try:
            frameset = self._pipeline.wait_for_frames(timeout_ms)
        except RuntimeError as err:
            msg = f"Timed out waiting for frame after {timeout_ms}ms"
            raise CaptureTimeoutError(msg) from err

        if self._align is not None:
            frameset = self._align.process(frameset)
        color_frame = frameset.get_color_frame()
        if not color_frame:
            msg = "No color frame available"
            raise CaptureError(msg)

        color_data = np.asanyarray(color_frame.get_data())
        converted = self._convert_color(color_data)
        self._last_frameset = frameset
        self._sequence += 1
        self._last_timestamp = time.monotonic()
        self._latest_color_frame = Frame(data=converted, timestamp=self._last_timestamp, sequence=self._sequence)
        return self._latest_color_frame

    def read_latest(self) -> Frame:
        """Read the freshest color frame without blocking.

        Returns:
            Newest available color frame.

        Raises:
            NotConnectedError: If camera is not connected.
            CaptureError: If no frame data is available.
        """
        if not self._connected or self._pipeline is None:
            raise NotConnectedError

        latest_frameset = None
        while True:
            frameset = self._pipeline.poll_for_frames()
            if not frameset:
                break
            latest_frameset = frameset

        if latest_frameset is not None:
            if self._align is not None:
                latest_frameset = self._align.process(latest_frameset)
            color_frame = latest_frameset.get_color_frame()
            if not color_frame:
                msg = "No color frame available"
                raise CaptureError(msg)
            color_data = np.asanyarray(color_frame.get_data())
            converted = self._convert_color(color_data)
            self._last_frameset = latest_frameset
            self._sequence += 1
            self._last_timestamp = time.monotonic()
            self._latest_color_frame = Frame(data=converted, timestamp=self._last_timestamp, sequence=self._sequence)
            return self._latest_color_frame

        if self._last_frameset is None:
            msg = "No frame available"
            raise CaptureError(msg)
        if self._latest_color_frame is not None:
            return self._latest_color_frame

        color_frame = self._last_frameset.get_color_frame()
        if not color_frame:
            msg = "No color frame available"
            raise CaptureError(msg)
        color_data = np.asanyarray(color_frame.get_data())
        converted = self._convert_color(color_data)
        self._latest_color_frame = Frame(data=converted, timestamp=self._last_timestamp, sequence=self._sequence)
        return self._latest_color_frame

    def read_depth(self) -> Frame:
        """Read the next aligned depth frame.

        Returns:
            Captured depth frame.

        Raises:
            NotConnectedError: If camera is not connected.
            CaptureTimeoutError: If no frame arrives before timeout.
            CaptureError: If depth capture is disabled or frame extraction fails.
        """
        if not self._connected or self._pipeline is None:
            raise NotConnectedError
        if self._align is None and self._scaled_aligner is None:
            msg = "Depth capture is disabled; construct RealSenseCamera with enable_depth=True."
            raise CaptureError(msg)

        try:
            frameset = self._pipeline.wait_for_frames(5000)
        except RuntimeError as err:
            msg = "Timed out waiting for depth frame"
            raise CaptureTimeoutError(msg) from err

        if self._scaled_aligner is not None:
            depth_frame = frameset.get_depth_frame()
            if not depth_frame:
                msg = "No depth frame available"
                raise CaptureError(msg)
            depth_data = self._scaled_aligner.align(np.asanyarray(depth_frame.get_data()))
        elif self._align is not None:
            frameset = self._align.process(frameset)
            depth_frame = frameset.get_depth_frame()
            if not depth_frame:
                msg = "No depth frame available"
                raise CaptureError(msg)
            depth_data = np.asanyarray(depth_frame.get_data())
        else:
            msg = "Depth capture is disabled; construct RealSenseCamera with enable_depth=True."
            raise CaptureError(msg)

        self._last_frameset = frameset
        self._latest_color_frame = None
        self._depth_sequence += 1
        self._last_timestamp = time.monotonic()
        return Frame(data=depth_data, timestamp=self._last_timestamp, sequence=self._depth_sequence)

    def read_rgbd(self, timeout: float = 5.0) -> tuple[Frame, Frame]:
        """Read aligned RGB and depth frames from one capture.

        Waits for a capture, then skips any older captures still queued, so a
        slow reader gets the newest capture instead of falling behind.

        Args:
            timeout: Maximum seconds to wait for a capture.

        Returns:
            Tuple of ``(color_frame, depth_frame)``.

        Raises:
            NotConnectedError: If camera is not connected.
            CaptureTimeoutError: If no frame arrives before timeout.
            CaptureError: If depth capture is disabled or frame extraction fails.
        """
        if not self._connected or self._pipeline is None:
            raise NotConnectedError
        if self._align is None and self._scaled_aligner is None:
            msg = "Depth capture is disabled; construct RealSenseCamera with enable_depth=True."
            raise CaptureError(msg)

        timeout_ms = int(timeout * 1000)
        try:
            frameset = self._pipeline.wait_for_frames(timeout_ms)
        except RuntimeError as err:
            msg = f"Timed out waiting for RGBD frame after {timeout_ms}ms"
            raise CaptureTimeoutError(msg) from err
        while newer := self._pipeline.poll_for_frames():
            frameset = newer

        if self._scaled_aligner is not None:
            color_frame = frameset.get_color_frame()
            depth_frame = frameset.get_depth_frame()
            if not color_frame:
                msg = "No color frame available"
                raise CaptureError(msg)
            if not depth_frame:
                msg = "No depth frame available"
                raise CaptureError(msg)
            color_data = np.asanyarray(color_frame.get_data())
            depth_data = self._scaled_aligner.align(np.asanyarray(depth_frame.get_data()))
        elif self._align is not None:
            frameset = self._align.process(frameset)
            color_frame = frameset.get_color_frame()
            depth_frame = frameset.get_depth_frame()
            if not color_frame:
                msg = "No color frame available"
                raise CaptureError(msg)
            if not depth_frame:
                msg = "No depth frame available"
                raise CaptureError(msg)
            color_data = np.asanyarray(color_frame.get_data())
            depth_data = np.asanyarray(depth_frame.get_data())
        else:
            msg = "Depth capture is disabled; construct RealSenseCamera with enable_depth=True."
            raise CaptureError(msg)

        color_converted = self._convert_color(color_data)
        self._sequence += 1
        self._depth_sequence += 1
        self._last_frameset = frameset
        timestamp = time.monotonic()
        self._latest_color_frame = Frame(data=color_converted, timestamp=timestamp, sequence=self._sequence)
        return (
            self._latest_color_frame,
            Frame(data=depth_data, timestamp=timestamp, sequence=self._depth_sequence),
        )

    def _convert_color(self, frame: np.ndarray) -> np.ndarray:
        if self._color_mode == ColorMode.RGB:
            return frame
        if self._color_mode == ColorMode.BGR:
            return frame[:, :, ::-1]
        if self._color_mode == ColorMode.GRAY:
            return np.dot(frame[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        return frame

    @classmethod
    def discover(cls) -> list[DeviceInfo]:
        """Discover available RealSense devices.

        Returns:
            List of discovered RealSense devices.
        """
        from ._discover import discover_realsense  # noqa: PLC0415

        return discover_realsense()

    @classmethod
    def query_formats(cls, device_id: str | dict) -> list[tuple[int, int, int]]:
        """Query supported color stream formats for a RealSense device.

        Args:
            device_id: Serial number of the device.

        Returns:
            Sorted list of ``(width, height, fps)`` tuples.

        Raises:
            ValueError: If the device_id dict does not include a "serial" key.
        """
        rs_any = cast("Any", rs)
        ctx = rs_any.context()

        if isinstance(device_id, dict):
            serial_value = device_id.get("serial")
            if not serial_value:
                msg = 'device_id dict must include a non-empty "serial" key'
                raise ValueError(msg)
            serial_number = str(serial_value)
        else:
            serial_number = str(device_id)

        target_dev = None
        for dev in ctx.query_devices():
            serial = dev.get_info(rs_any.camera_info.serial_number)
            if serial == str(serial_number):
                target_dev = dev
                break

        if target_dev is None:
            return []

        formats: set[tuple[int, int, int]] = set()
        for sensor in target_dev.query_sensors():
            for profile in sensor.get_stream_profiles():
                if profile.stream_type() != rs_any.stream.color:
                    continue
                vp = profile.as_video_stream_profile()
                formats.add((vp.width(), vp.height(), vp.fps()))

        return sorted(formats)
