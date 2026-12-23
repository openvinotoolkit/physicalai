# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Aligned depth rescaling via librealsense's native ``rs.align``."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from physicalai.capture.errors import CaptureError

_PAIR_WAIT_MS = 1000
_PAIR_WAITS = 8
"""How long to wait for a pushed pair, and how many leftover framesets to drop before giving up."""


def scale_intrinsics(rs_mod: Any, intrinsics: Any, width: int, height: int) -> Any:  # noqa: ANN401
    """Scale pinhole intrinsics to a target pixel grid.

    Distortion model and coefficients are preserved unchanged because
    librealsense applies distortion in normalized image coordinates.

    Returns:
        A new ``rs.intrinsics`` instance scaled to ``(width, height)``.
    """
    sx = width / intrinsics.width
    sy = height / intrinsics.height
    scaled = rs_mod.intrinsics()
    scaled.width = width
    scaled.height = height
    scaled.fx = intrinsics.fx * sx
    scaled.fy = intrinsics.fy * sy
    scaled.ppx = intrinsics.ppx * sx
    scaled.ppy = intrinsics.ppy * sy
    scaled.model = intrinsics.model
    scaled.coeffs = list(intrinsics.coeffs)
    return scaled


class ScaledDepthAligner:
    """Align raw RealSense depth directly to a scaled colour grid using ``rs.align``.

    Rather than aligning to full colour resolution (for example 1280x720) and
    downsampling afterwards, this sets up an in-memory ``rs.software_device``
    whose colour stream carries the real colour intrinsics scaled to
    ``(width, height)`` and the real depth-to-colour extrinsics. Running
    librealsense's own ``rs.align`` against a lightweight 1-bpp target keeps
    exact distortion handling, pixel-footprint splatting, and Z-buffering
    without touching full-resolution depth buffers.
    """

    def __init__(
        self,
        rs_mod: Any,  # noqa: ANN401
        *,
        depth_intrinsics: Any,  # noqa: ANN401
        color_intrinsics: Any,  # noqa: ANN401
        extrinsics: Any,  # noqa: ANN401
        depth_scale: float,
        width: int,
        height: int,
        fps: int = 30,
    ) -> None:
        self._rs = rs_mod
        self._width = width
        self._height = height
        self._depth_width = int(depth_intrinsics.width)
        self._depth_height = int(depth_intrinsics.height)
        self._frame_interval_ms = 1000.0 / max(1, fps)
        self._frame_number = 0
        self._closed = False

        self._device = rs_mod.software_device()
        self._sensor = self._device.add_sensor("ScaledAlign")

        depth_stream = rs_mod.video_stream()
        depth_stream.type = rs_mod.stream.depth
        depth_stream.index = 0
        depth_stream.uid = 0
        depth_stream.fmt = rs_mod.format.z16
        depth_stream.width = self._depth_width
        depth_stream.height = self._depth_height
        depth_stream.fps = fps
        depth_stream.bpp = 2
        depth_stream.intrinsics = depth_intrinsics
        self._depth_profile = self._sensor.add_video_stream(depth_stream).as_video_stream_profile()
        self._sensor.add_read_only_option(rs_mod.option.depth_units, depth_scale)

        color_stream = rs_mod.video_stream()
        color_stream.type = rs_mod.stream.color
        color_stream.index = 0
        color_stream.uid = 1
        color_stream.fmt = rs_mod.format.y8
        color_stream.width = width
        color_stream.height = height
        color_stream.fps = fps
        color_stream.bpp = 1
        color_stream.intrinsics = scale_intrinsics(rs_mod, color_intrinsics, width, height)
        self._color_profile = self._sensor.add_video_stream(color_stream).as_video_stream_profile()

        self._depth_profile.register_extrinsics_to(self._color_profile, extrinsics)
        self._device.create_matcher(rs_mod.matchers.default)

        self._syncer = rs_mod.syncer()
        self._sensor.open([self._depth_profile, self._color_profile])
        self._sensor.start(self._syncer)
        self._align = rs_mod.align(rs_mod.stream.color)
        self._dummy_color = np.zeros((height, width), dtype=np.uint8)

        # Prime the syncer once so every subsequent align() returns a synced depth+color pair immediately.
        self._push_pair(np.zeros((self._depth_height, self._depth_width), dtype=np.uint16))
        self._syncer.wait_for_frames(1000)

    @classmethod
    def from_pipeline_profile(
        cls,
        rs_mod: Any,  # noqa: ANN401
        profile: Any,  # noqa: ANN401
        *,
        width: int,
        height: int,
        fps: int = 30,
    ) -> ScaledDepthAligner:
        """Build a scaled aligner from an active RealSense pipeline profile.

        Returns:
            Initialized :class:`ScaledDepthAligner` targeting ``(width, height)``.
        """
        depth_profile = profile.get_stream(rs_mod.stream.depth).as_video_stream_profile()
        color_profile = profile.get_stream(rs_mod.stream.color).as_video_stream_profile()
        depth_intr = depth_profile.get_intrinsics()
        color_intr = color_profile.get_intrinsics()
        extrinsics = depth_profile.get_extrinsics_to(color_profile)
        depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        return cls(
            rs_mod,
            depth_intrinsics=depth_intr,
            color_intrinsics=color_intr,
            extrinsics=extrinsics,
            depth_scale=depth_scale,
            width=width,
            height=height,
            fps=fps,
        )

    def _push_pair(self, depth_u16: np.ndarray) -> None:
        self._frame_number += 1
        timestamp = self._frame_number * self._frame_interval_ms

        depth_frame = self._rs.software_video_frame()
        depth_frame.pixels = depth_u16
        depth_frame.bpp = 2
        depth_frame.stride = self._depth_width * 2
        depth_frame.timestamp = timestamp
        depth_frame.domain = self._rs.timestamp_domain.hardware_clock
        depth_frame.frame_number = self._frame_number
        depth_frame.profile = self._depth_profile
        self._sensor.on_video_frame(depth_frame)

        color_frame = self._rs.software_video_frame()
        color_frame.pixels = self._dummy_color
        color_frame.bpp = 1
        color_frame.stride = self._width
        color_frame.timestamp = timestamp
        color_frame.domain = self._rs.timestamp_domain.hardware_clock
        color_frame.frame_number = self._frame_number
        color_frame.profile = self._color_profile
        self._sensor.on_video_frame(color_frame)

    def align(self, depth_data: np.ndarray) -> np.ndarray:
        """Align a raw ``(depth_height, depth_width)`` uint16 depth frame to ``(height, width)``.

        Returns:
            A contiguous ``(height, width)`` uint16 aligned depth array.

        Raises:
            CaptureError: If the depth array shape does not match the configured
                depth stream or librealsense fails to return an aligned depth frame.
        """
        depth_u16 = np.ascontiguousarray(depth_data, dtype=np.uint16)
        expected_shape = (self._depth_height, self._depth_width)
        if depth_u16.shape != expected_shape:
            msg = f"Expected depth shape {expected_shape}, got {depth_u16.shape}"
            raise CaptureError(msg)

        self._push_pair(depth_u16)
        frameset = self._wait_for_pair(self._frame_number)
        aligned = self._align.process(frameset)
        aligned_depth = aligned.get_depth_frame()
        if not aligned_depth:
            msg = "Scaled depth alignment produced no depth frame"
            raise CaptureError(msg)
        return np.asanyarray(aligned_depth.get_data()).copy()

    def _wait_for_pair(self, frame_number: int) -> Any:  # noqa: ANN401
        """The synced depth + target pair pushed as ``frame_number``.

        The syncer hands out framesets in order, so a pair left over from an earlier push (one whose
        wait timed out) would otherwise be aligned in place of this frame's depth; a frameset without
        the target frame would pass through ``rs.align`` unaligned. Both are dropped.

        Returns:
            The frameset holding the depth and target frames pushed as ``frame_number``.

        Raises:
            CaptureError: If the pair does not arrive.
        """
        for _ in range(_PAIR_WAITS):
            try:
                frameset = self._syncer.wait_for_frames(_PAIR_WAIT_MS)
            except RuntimeError as err:
                msg = "Scaled depth alignment timed out waiting for its frame pair"
                raise CaptureError(msg) from err
            depth, target = frameset.get_depth_frame(), frameset.first_or_default(self._rs.stream.color)
            if depth and target and depth.get_frame_number() == target.get_frame_number() == frame_number:
                return frameset
        msg = f"Scaled depth alignment did not get frame pair {frame_number}"
        raise CaptureError(msg)

    def close(self) -> None:
        """Stop and close the in-memory software sensor."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._sensor.stop()
        with contextlib.suppress(Exception):
            self._sensor.close()
