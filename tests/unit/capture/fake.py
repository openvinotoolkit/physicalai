# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FakeCamera implementation for testing.

Provides a concrete :class:`~physicalai.capture.camera.Camera` subclass that
returns synthetic frames without touching any hardware.  Used by all capture
unit tests.
"""

from __future__ import annotations

import time

import numpy as np

from physicalai.capture.camera import Camera, ColorMode
from physicalai.capture.errors import NotConnectedError
from physicalai.capture.frame import Frame
from physicalai.capture.mixins.depth import DepthMixin
from physicalai.config import export_config


@export_config
class FakeCamera(Camera):
    """In-memory camera that produces synthetic frames.

    Args:
        width: Frame width in pixels.
        height: Frame height in pixels.
        color_mode: Pixel format for image reads.
        device_name: Identifier returned by :attr:`device_id`.
    """

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        color_mode: ColorMode = ColorMode.RGB,
        device_name: str = "fake-0",
    ) -> None:
        super().__init__(color_mode=color_mode)
        self._width = width
        self._height = height
        self.fps = fps
        self._device_name = device_name
        self._connected = False
        self._sequence = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self, timeout: float = 5.0) -> None:  # noqa: ARG002
        """Mark the camera as connected."""
        self._connected = True
        self._sequence = 0

    def _do_disconnect(self) -> None:
        """Mark the camera as disconnected."""
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Whether the fake camera is connected."""
        return self._connected

    @property
    def device_id(self) -> str:
        """Return the configured device name."""
        return self._device_name

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def _make_frame(self) -> Frame:
        """Build a synthetic frame with the current sequence number."""
        shape: tuple[int, ...]
        if self._color_mode == ColorMode.GRAY:
            shape = (self._height, self._width)
        else:
            shape = (self._height, self._width, 3)
        data = np.zeros(shape, dtype=np.uint8)
        frame = Frame(data=data, timestamp=time.monotonic(), sequence=self._sequence)
        self._sequence += 1
        return frame

    def read(self, timeout: float | None = None) -> Frame:  # noqa: ARG002
        """Return the next synthetic frame.

        Raises:
            NotConnectedError: If not connected.
        """
        if not self._connected:
            msg = "Cannot read: camera is not connected. Call connect() first."
            raise NotConnectedError(msg)
        return self._make_frame()

    def read_latest(self) -> Frame:
        """Return the latest synthetic frame (same as read for fake).

        Raises:
            NotConnectedError: If not connected.
        """
        if not self._connected:
            msg = "Cannot read: camera is not connected. Call connect() first."
            raise NotConnectedError(msg)
        return self._make_frame()


@export_config
class FakeDepthCamera(DepthMixin, FakeCamera):
    """Fake camera that also streams depth.

    Each depth pixel holds the sequence number of the color frame it was read
    with, so tests can check that color and depth stay paired.

    Args:
        enable_depth: Stream depth when True.
        **kwargs: Passed to :class:`FakeCamera`.
    """

    def __init__(self, *, enable_depth: bool = True, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._enable_depth = enable_depth

    @property
    def depth_enabled(self) -> bool:
        """Whether depth is streamed."""
        return self._enable_depth

    def read_depth(self) -> Frame:
        """Return the depth frame of the next color frame."""
        return self.read_rgbd()[1]

    def read_rgbd(self) -> tuple[Frame, Frame]:
        """Return the next color frame and a depth frame with its sequence.

        Raises:
            NotConnectedError: If not connected.
        """
        color = self.read()
        depth = np.full((self._height, self._width), color.sequence, dtype=np.uint16)
        return color, Frame(data=depth, timestamp=color.timestamp, sequence=color.sequence)
