# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004

"""Tests for RealSenseCamera."""

from __future__ import annotations

import ast
import builtins
import importlib
import json
import re
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from physicalai.capture.camera import ColorMode
from physicalai.capture.discovery import DeviceInfo
from physicalai.capture.errors import CaptureError, CaptureTimeoutError, NotConnectedError
from physicalai.capture.frame import Frame


def _make_falsy_sentinel() -> mock.MagicMock:
    sentinel = mock.MagicMock()
    sentinel.__bool__ = mock.Mock(return_value=False)
    return sentinel


@pytest.fixture
def realsense_cls():  # noqa: ANN201
    """Inject mocked pyrealsense2 and reload RealSenseCamera.

    Yields:
        tuple[type, mock.MagicMock]: RealSenseCamera class and mocked pyrealsense2 module.
    """
    mock_rs = mock.MagicMock()

    mock_pipeline = mock.MagicMock()
    mock_config = mock.MagicMock()
    mock_align = mock.MagicMock()
    mock_context = mock.MagicMock()

    mock_rs.pipeline.return_value = mock_pipeline
    mock_rs.config.return_value = mock_config
    mock_rs.align.return_value = mock_align
    mock_rs.context.return_value = mock_context

    mock_rs.stream.color = "color-stream"
    mock_rs.stream.depth = "depth-stream"
    mock_rs.format.rgb8 = "rgb8"
    mock_rs.format.z16 = "z16"
    mock_rs.camera_info.serial_number = "serial-number"
    mock_rs.camera_info.name = "name"

    color_frame = mock.MagicMock()
    color_frame.get_data.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    depth_frame = mock.MagicMock()
    depth_frame.get_data.return_value = np.zeros((480, 640), dtype=np.uint16)

    frameset = mock.MagicMock()
    frameset.get_color_frame.return_value = color_frame
    frameset.get_depth_frame.return_value = depth_frame

    mock_pipeline.wait_for_frames.return_value = frameset
    mock_pipeline.poll_for_frames.side_effect = [frameset, _make_falsy_sentinel()]
    mock_align.process.side_effect = lambda f: f

    mock_device = mock.MagicMock()

    def _get_info(key: object) -> str:
        if key == mock_rs.camera_info.serial_number:
            return "test-serial"
        if key == mock_rs.camera_info.name:
            return "Test RealSense"
        return ""

    mock_device.get_info.side_effect = _get_info
    mock_context.query_devices.return_value = [mock_device]

    sys.modules["pyrealsense2"] = mock_rs
    sys.modules.pop("physicalai.capture.cameras.realsense._camera", None)
    sys.modules.pop("physicalai.capture.cameras.realsense._discover", None)

    module = importlib.import_module("physicalai.capture.cameras.realsense._camera")
    camera_cls = module.RealSenseCamera

    yield camera_cls, mock_rs

    sys.modules.pop("pyrealsense2", None)
    sys.modules.pop("physicalai.capture.cameras.realsense._camera", None)
    sys.modules.pop("physicalai.capture.cameras.realsense._discover", None)


@pytest.fixture(autouse=True)
def _reset_realsense_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset cached RealSense context between tests for isolation."""
    pkg = sys.modules.get("physicalai.capture.cameras.realsense")
    if pkg is not None and hasattr(pkg, "_discover"):
        monkeypatch.setattr(pkg._discover, "_context", None)


def test_connect_starts_pipeline(realsense_cls: tuple) -> None:
    """connect() starts pipeline with config object."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()
    mock_rs.pipeline.return_value.start.assert_called_once_with(mock_rs.config.return_value)


@pytest.mark.parametrize("example", ["README.md", "examples/capture/realsense.ipynb"])
def test_documented_depth_examples_can_capture_depth(realsense_cls: tuple, example: str) -> None:
    """Exercise documented constructor settings and depth reads without hardware."""
    camera_cls, _ = realsense_cls
    path = Path(__file__).resolve().parents[3] / example
    document = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        sources = ["".join(cell["source"]) for cell in json.loads(document)["cells"] if cell["cell_type"] == "code"]
    else:
        sources = [block for block in re.findall(r"```python\n(.*?)```", document, re.DOTALL) if ".read_rgbd(" in block]
    assert sources
    calls = [node for node in ast.walk(ast.parse("\n".join(sources))) if isinstance(node, ast.Call)]
    constructors = [node for node in calls if isinstance(node.func, ast.Name) and node.func.id == "RealSenseCamera"]
    assert len(constructors) == 1
    # Discovery supplies the notebook serial at runtime; all other settings are literals.
    kwargs = {
        kw.arg: ast.literal_eval(kw.value)
        for kw in constructors[0].keywords
        if kw.arg is not None and kw.arg != "serial_number"
    }
    readers = [
        node.func.attr
        for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"read_depth", "read_rgbd"}
    ]
    assert readers
    with camera_cls(serial_number="test-serial", **kwargs) as camera:
        for method in readers:
            result = getattr(camera, method)()
            depth = result[1] if method == "read_rgbd" else result
            assert isinstance(depth, Frame)
            assert depth.data.shape == (480, 640)
            assert depth.data.dtype == np.uint16


def test_connect_enables_device_with_serial(realsense_cls: tuple) -> None:
    """connect() enables the requested serial-number device."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="test-serial")
    camera.connect()
    mock_rs.config.return_value.enable_device.assert_called_once_with("test-serial")


def test_connect_only_enables_color_by_default(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()

    native.config.return_value.enable_stream.assert_called_once_with(
        native.stream.color, 640, 480, native.format.rgb8, 30
    )
    native.align.assert_not_called()
    native.align.return_value.process.assert_not_called()


def test_depth_dimensions_do_not_implicitly_enable_streaming(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", depth_width=848, depth_height=480)
    camera.connect()
    assert native.config.return_value.enable_stream.call_count == 1
    native.align.assert_not_called()


def test_connect_enables_color_and_depth_streams(realsense_cls: tuple) -> None:
    """connect() enables both color and depth streams."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=True)
    camera.connect()
    assert mock_rs.config.return_value.enable_stream.call_count == 2
    mock_rs.config.return_value.enable_stream.assert_any_call(
        mock_rs.stream.color,
        640,
        480,
        mock_rs.format.rgb8,
        30,
    )
    mock_rs.config.return_value.enable_stream.assert_any_call(
        mock_rs.stream.depth,
        640,
        480,
        mock_rs.format.z16,
        30,
    )
    mock_rs.align.assert_called_once_with(mock_rs.stream.color)
    mock_rs.align.return_value.process.assert_called_once_with(
        mock_rs.pipeline.return_value.wait_for_frames.return_value
    )


def test_connect_uses_requested_depth_dimensions(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", fps=15, enable_depth=True, depth_width=848, depth_height=480)
    camera.connect()
    native.config.return_value.enable_stream.assert_any_call(native.stream.depth, 848, 480, native.format.z16, 15)


def test_connect_timeout_raises(realsense_cls: tuple) -> None:
    """connect() converts wait timeout RuntimeError to CaptureTimeoutError."""
    camera_cls, mock_rs = realsense_cls
    mock_rs.pipeline.return_value.wait_for_frames.side_effect = RuntimeError("timeout")
    camera = camera_cls(serial_number="123")
    with pytest.raises(CaptureTimeoutError):
        camera.connect()


def test_disconnect_stops_pipeline(realsense_cls: tuple) -> None:
    """disconnect() stops pipeline and clears connection state."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()
    camera.disconnect()
    mock_rs.pipeline.return_value.stop.assert_called_once()
    assert not camera.is_connected


@pytest.mark.parametrize("enable_depth", [False, True])
def test_read_returns_frame_with_correct_shape_and_dtype(realsense_cls: tuple, enable_depth: bool) -> None:
    """read() returns uint8 RGB frame with expected shape."""
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=enable_depth)
    camera.connect()
    frame = camera.read()
    assert isinstance(frame, Frame)
    assert frame.data.shape == (480, 640, 3)
    assert frame.data.dtype == np.uint8
    assert native.align.return_value.process.call_count == (2 if enable_depth else 0)


def test_read_increments_sequence(realsense_cls: tuple) -> None:
    """read() increments frame sequence numbers from 1."""
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()
    f1 = camera.read()
    f2 = camera.read()
    f3 = camera.read()
    assert f1.sequence == 1
    assert f2.sequence == 2
    assert f3.sequence == 3


def test_read_timeout_raises_capture_timeout(realsense_cls: tuple) -> None:
    """read() raises CaptureTimeoutError on wait failure."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()
    mock_rs.pipeline.return_value.wait_for_frames.side_effect = RuntimeError("timeout")
    with pytest.raises(CaptureTimeoutError):
        camera.read()


@pytest.mark.parametrize("enable_depth", [False, True])
def test_read_latest_returns_new_frame_when_available(realsense_cls: tuple, enable_depth: bool) -> None:
    """read_latest() returns a new frame when poll has data."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=enable_depth)
    camera.connect()
    latest_frameset = mock.MagicMock()
    latest_frameset.get_color_frame.return_value = (
        mock_rs.pipeline.return_value.wait_for_frames.return_value.get_color_frame.return_value
    )
    latest_frameset.get_depth_frame.return_value = (
        mock_rs.pipeline.return_value.wait_for_frames.return_value.get_depth_frame.return_value
    )
    mock_rs.pipeline.return_value.poll_for_frames.side_effect = [latest_frameset, _make_falsy_sentinel()]
    frame = camera.read_latest()
    assert isinstance(frame, Frame)
    assert frame.sequence == 1
    assert mock_rs.align.return_value.process.call_count == (2 if enable_depth else 0)


def test_read_latest_returns_cached_on_no_new_frame(realsense_cls: tuple) -> None:
    """read_latest() returns cached frame when poll is empty."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()
    first = camera.read()
    mock_rs.pipeline.return_value.poll_for_frames.side_effect = [_make_falsy_sentinel()]
    latest = camera.read_latest()
    assert latest.sequence == first.sequence


@pytest.mark.parametrize("method", ["read", "read_latest", "read_rgbd", "connect"])
def test_cached_latest_reuses_color_conversion(realsense_cls: tuple, method: str) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", color_mode=ColorMode.GRAY, enable_depth=method == "read_rgbd")
    camera.connect()
    pipeline = native.pipeline.return_value
    with mock.patch.object(camera, "_convert_color", wraps=camera._convert_color) as convert:
        if method == "read_rgbd":
            first, _ = camera.read_rgbd()
        elif method == "connect":
            pipeline.poll_for_frames.side_effect = None
            pipeline.poll_for_frames.return_value = None
            first = camera.read_latest()
        else:
            first = getattr(camera, method)()
        pipeline.poll_for_frames.side_effect = None
        pipeline.poll_for_frames.return_value = None
        assert camera.read_latest() is first
        assert camera.read_latest() is first
        convert.assert_called_once()
        pipeline.wait_for_frames.return_value.get_color_frame.return_value.get_data.return_value = np.full(
            (2, 2, 3), 84, dtype=np.uint8
        )
        newest = camera.read()
        assert convert.call_count == 2
        assert newest.sequence > first.sequence
        assert not np.array_equal(newest.data, first.data)


def test_depth_acquisition_invalidates_cached_color(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", color_mode=ColorMode.GRAY, enable_depth=True)
    camera.connect()
    first = camera.read()
    native.pipeline.return_value.wait_for_frames.return_value.get_color_frame.return_value.get_data.return_value = (
        np.full((2, 2, 3), 84, dtype=np.uint8)
    )
    depth = camera.read_depth()
    native.pipeline.return_value.poll_for_frames.side_effect = None
    native.pipeline.return_value.poll_for_frames.return_value = None
    with mock.patch.object(camera, "_convert_color", wraps=camera._convert_color) as convert:
        newest = camera.read_latest()
        assert not np.array_equal(newest.data, first.data)
        assert newest.timestamp == depth.timestamp
        assert camera.read_latest() is newest
        convert.assert_called_once()


@pytest.mark.parametrize("enable_depth", [False, True])
def test_reconnect_discards_converted_cache(realsense_cls: tuple, enable_depth: bool) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", color_mode=ColorMode.GRAY, enable_depth=enable_depth)
    camera.connect()
    first = camera.read()
    camera.disconnect()
    native.pipeline.return_value.wait_for_frames.return_value.get_color_frame.return_value.get_data.return_value = (
        np.full((2, 2, 3), 84, dtype=np.uint8)
    )
    camera.connect()
    native.pipeline.return_value.poll_for_frames.side_effect = None
    native.pipeline.return_value.poll_for_frames.return_value = None
    newest = camera.read_latest()
    assert newest is not first
    assert newest.data[0, 0] != first.data[0, 0]
    assert native.config.return_value.enable_stream.call_count == (4 if enable_depth else 2)
    assert native.align.call_count == (2 if enable_depth else 0)


def test_read_depth_returns_uint16(realsense_cls: tuple) -> None:
    """read_depth() returns uint16 depth frame with expected shape."""
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=True)
    camera.connect()
    frame = camera.read_depth()
    assert isinstance(frame, Frame)
    assert frame.data.shape == (480, 640)
    assert frame.data.dtype == np.uint16


def test_read_rgbd_single_pipeline_read(realsense_cls: tuple) -> None:
    """read_rgbd() performs exactly one pipeline wait call."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=True)
    camera.connect()
    mock_rs.pipeline.return_value.wait_for_frames.reset_mock()
    camera.read_rgbd()
    mock_rs.pipeline.return_value.wait_for_frames.assert_called_once_with(5000)


def test_read_rgbd_passes_timeout_and_skips_queued_captures(realsense_cls: tuple) -> None:
    """read_rgbd() waits up to ``timeout`` and returns the newest queued capture."""
    camera_cls, mock_rs = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=True)
    camera.connect()
    pipeline = mock_rs.pipeline.return_value
    newest = mock.MagicMock()
    newest.get_color_frame.return_value.get_data.return_value = np.full((480, 640, 3), 7, dtype=np.uint8)
    newest.get_depth_frame.return_value.get_data.return_value = np.full((480, 640), 9, dtype=np.uint16)
    pipeline.wait_for_frames.reset_mock()
    pipeline.poll_for_frames.side_effect = [mock.MagicMock(), newest, _make_falsy_sentinel()]

    color, depth = camera.read_rgbd(timeout=1.0)

    pipeline.wait_for_frames.assert_called_once_with(1000)
    assert int(color.data[0, 0, 0]) == 7
    assert int(depth.data[0, 0]) == 9


def test_read_rgbd_returns_aligned_pair(realsense_cls: tuple) -> None:
    """read_rgbd() returns aligned color/depth Frame tuple."""
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=True)
    camera.connect()
    color, depth = camera.read_rgbd()
    assert isinstance(color, Frame)
    assert isinstance(depth, Frame)
    assert color.data.shape == (480, 640, 3)
    assert color.data.dtype == np.uint8
    assert depth.data.shape == (480, 640)
    assert depth.data.dtype == np.uint16


@pytest.mark.parametrize("method", ["read_depth", "read_rgbd"])
def test_depth_reads_require_explicit_opt_in(realsense_cls: tuple, method: str) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123")
    camera.connect()
    native.pipeline.return_value.wait_for_frames.reset_mock()

    with pytest.raises(CaptureError, match="enable_depth=True"):
        getattr(camera, method)()

    native.pipeline.return_value.wait_for_frames.assert_not_called()
    native.align.assert_not_called()
    assert camera.is_connected
    assert camera.read().data.shape == (480, 640, 3)


@pytest.mark.parametrize("method", ["read_depth", "read_rgbd"])
def test_depth_reads_before_connect_raise_not_connected(realsense_cls: tuple, method: str) -> None:
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="123", enable_depth=True)
    with pytest.raises(NotConnectedError):
        getattr(camera, method)()


def test_discover_returns_device_info_list(realsense_cls: tuple) -> None:
    """discover() returns DeviceInfo metadata for mocked device."""
    camera_cls, _ = realsense_cls
    devices = camera_cls.discover()
    assert len(devices) == 1
    assert isinstance(devices[0], DeviceInfo)
    assert devices[0].device_id == "test-serial"
    assert devices[0].driver == "realsense"
    assert devices[0].manufacturer == "RealSense"


def test_discover_returns_empty_when_no_sdk() -> None:
    """discover_realsense() returns empty list when SDK import fails."""
    sys.modules.pop("pyrealsense2", None)
    sys.modules.pop("physicalai.capture.cameras.realsense._discover", None)
    real_import = builtins.__import__

    def _import(  # noqa: ANN202
        name: str,
        globalns: dict[str, object] | None = None,
        localns: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ):
        if name == "pyrealsense2":
            msg = "missing"
            raise ImportError(msg)
        return real_import(name, globalns, localns, fromlist, level)

    with mock.patch("builtins.__import__", side_effect=_import):
        module = importlib.import_module("physicalai.capture.cameras.realsense._discover")
        assert module.discover_realsense() == []


def test_discover_reuses_context_across_calls(realsense_cls: tuple) -> None:
    """discover_realsense() constructs rs.context once and queries devices on each call."""
    _, mock_rs = realsense_cls
    from physicalai.capture.cameras.realsense._discover import discover_realsense

    dev1 = mock.MagicMock()
    dev1.get_info.side_effect = lambda k: "serial-1" if k == mock_rs.camera_info.serial_number else "Camera 1"
    dev2 = mock.MagicMock()
    dev2.get_info.side_effect = lambda k: "serial-2" if k == mock_rs.camera_info.serial_number else "Camera 2"

    mock_rs.context.return_value.query_devices.return_value = [dev1]
    devs_first = discover_realsense()
    assert len(devs_first) == 1

    # Second call reuses context instance while reflecting device list changes
    mock_rs.context.return_value.query_devices.return_value = [dev1, dev2]
    devs_second = discover_realsense()
    assert len(devs_second) == 2

    mock_rs.context.assert_called_once()
    assert mock_rs.context.return_value.query_devices.call_count == 2


def test_discover_zero_devices(realsense_cls: tuple) -> None:
    """discover_realsense() returns empty list when context reports 0 devices."""
    _, mock_rs = realsense_cls
    mock_rs.context.return_value.query_devices.return_value = []
    from physicalai.capture.cameras.realsense._discover import discover_realsense

    assert discover_realsense() == []


def test_discover_multiple_devices(realsense_cls: tuple) -> None:
    """discover_realsense() returns DeviceInfo for each discovered device."""
    _, mock_rs = realsense_cls

    dev1 = mock.MagicMock()
    dev1.get_info.side_effect = lambda k: "serial-1" if k == mock_rs.camera_info.serial_number else "Camera 1"
    dev2 = mock.MagicMock()
    dev2.get_info.side_effect = lambda k: "serial-2" if k == mock_rs.camera_info.serial_number else "Camera 2"

    mock_rs.context.return_value.query_devices.return_value = [dev1, dev2]
    from physicalai.capture.cameras.realsense._discover import discover_realsense

    devices = discover_realsense()
    assert len(devices) == 2
    assert devices[0].device_id == "serial-1"
    assert devices[0].index == 0
    assert devices[0].name == "Camera 1"
    assert devices[1].device_id == "serial-2"
    assert devices[1].index == 1
    assert devices[1].name == "Camera 2"


def test_discover_context_init_failure_does_not_cache(realsense_cls: tuple) -> None:
    """rs.context() exception propagates and is not cached for subsequent calls."""
    _, mock_rs = realsense_cls
    from physicalai.capture.cameras.realsense import _discover

    mock_rs.context.side_effect = RuntimeError("Failed to create context")
    with pytest.raises(RuntimeError, match="Failed to create context"):
        _discover.discover_realsense()

    assert _discover._context is None

    mock_rs.context.side_effect = None
    devices = _discover.discover_realsense()
    assert len(devices) == 1
    assert _discover._context is not None


def test_color_mode_bgr_conversion(realsense_cls: tuple) -> None:
    """BGR mode swaps channels so red appears in channel 2."""
    camera_cls, mock_rs = realsense_cls
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    raw[:, :, 0] = 100
    mock_rs.pipeline.return_value.wait_for_frames.return_value.get_color_frame.return_value.get_data.return_value = raw
    camera = camera_cls(serial_number="123", color_mode=ColorMode.BGR)
    camera.connect()
    frame = camera.read()
    assert frame.data[:, :, 2][0, 0] == 100


def test_color_mode_gray_conversion(realsense_cls: tuple) -> None:
    """GRAY mode returns a uint8 2D frame."""
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="123", color_mode=ColorMode.GRAY)
    camera.connect()
    frame = camera.read()
    assert frame.data.shape == (480, 640)
    assert frame.data.dtype == np.uint8


def test_read_not_connected_raises(realsense_cls: tuple) -> None:
    """read() before connect() raises NotConnectedError."""
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="123")
    with pytest.raises(NotConnectedError):
        camera.read()


def test_context_manager_lifecycle(realsense_cls: tuple) -> None:
    """Context manager connects on enter and stops on exit."""
    camera_cls, mock_rs = realsense_cls
    with camera_cls(serial_number="123") as camera:
        assert camera.is_connected
    mock_rs.pipeline.return_value.stop.assert_called_once()


def test_device_id_format(realsense_cls: tuple) -> None:
    """device_id formats as realsense:<serial>."""
    camera_cls, _ = realsense_cls
    camera = camera_cls(serial_number="ABC123")
    assert camera.device_id == "realsense:ABC123"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aligned_depth_width": 0},
        {"aligned_depth_width": -1},
        {"aligned_depth_height": 0},
        {"aligned_depth_height": -10},
    ],
)
def test_aligned_depth_dimensions_must_be_positive(realsense_cls: tuple, kwargs: dict[str, int]) -> None:
    camera_cls, _ = realsense_cls
    with pytest.raises(ValueError, match="must be positive"):
        camera_cls(serial_number="123", enable_depth=True, **kwargs)


def test_aligned_depth_dimensions_do_not_implicitly_enable_depth(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(serial_number="123", width=1280, height=720, aligned_depth_width=640, aligned_depth_height=360)
    camera.connect()
    assert native.config.return_value.enable_stream.call_count == 1
    native.align.assert_not_called()
    assert camera._scaled_aligner is None


def test_aligned_depth_matching_color_size_uses_native_align(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera = camera_cls(
        serial_number="123",
        width=640,
        height=480,
        enable_depth=True,
        aligned_depth_width=640,
        aligned_depth_height=480,
    )
    camera.connect()
    native.align.assert_called_once_with(native.stream.color)
    assert camera._scaled_aligner is None


def test_scaled_aligned_depth_uses_scaled_aligner_and_closes_it(realsense_cls: tuple) -> None:
    camera_cls, native = realsense_cls
    camera_module = sys.modules["physicalai.capture.cameras.realsense._camera"]
    fake_aligner = mock.MagicMock()
    expected_depth = np.full((360, 640), 777, dtype=np.uint16)
    fake_aligner.align.return_value = expected_depth

    with mock.patch.object(camera_module.ScaledDepthAligner, "from_pipeline_profile", return_value=fake_aligner) as mk:
        camera = camera_cls(
            serial_number="123",
            width=1280,
            height=720,
            fps=30,
            enable_depth=True,
            depth_width=640,
            depth_height=360,
            aligned_depth_width=640,
            aligned_depth_height=360,
        )
        camera.connect()
        mk.assert_called_once_with(
            native,
            native.pipeline.return_value.start.return_value,
            width=640,
            height=360,
            fps=30,
        )
        native.align.assert_not_called()

        color, depth = camera.read_rgbd()
        assert color.data.shape == (480, 640, 3)
        assert depth.data.shape == (360, 640)
        assert int(depth.data[0, 0]) == 777
        assert fake_aligner.align.call_count == 1

        depth_only = camera.read_depth()
        assert depth_only.data.shape == (360, 640)
        assert fake_aligner.align.call_count == 2

        camera.disconnect()
        fake_aligner.close.assert_called_once()


def test_scaled_aligner_matches_librealsense_with_non_identity_extrinsics() -> None:
    """Real pyrealsense2 check: non-identity extrinsics, distortion, occlusions, and holes."""
    import math
    from typing import Any

    rs = pytest.importorskip("pyrealsense2")
    from physicalai.capture.cameras.realsense._align import ScaledDepthAligner, scale_intrinsics

    def _intr(w: int, h: int, hfov: float, model: Any, coeffs: list[float], dx: float, dy: float) -> Any:  # noqa: ANN401
        intr = rs.intrinsics()
        intr.width, intr.height = w, h
        intr.fx = intr.fy = w / (2.0 * math.tan(math.radians(hfov / 2.0)))
        intr.ppx, intr.ppy = w / 2.0 + dx, h / 2.0 + dy
        intr.model = model
        intr.coeffs = coeffs
        return intr

    depth_intr = _intr(640, 360, 65.0, rs.distortion.none, [0.0] * 5, 2.3, -1.7)
    color_intr = _intr(1280, 720, 69.4, rs.distortion.inverse_brown_conrady, [0.055, -0.18, 0.001, -0.0005, 0.09], -5.4, 3.2)
    extr = rs.extrinsics()
    a = math.radians(0.5)
    rot = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    extr.rotation = rot.T.reshape(-1).tolist()
    extr.translation = [0.015, 0.0005, -0.002]

    # Step scene: table at 1000mm, near box at 450mm (parallax occlusion), holes at 0.
    raw = np.full((360, 640), 1000, dtype=np.uint16)
    raw[90:230, 160:350] = 450
    raw[0:30, 0:30] = 0
    raw[140:170, 220:260] = 0

    scaled_aligner = ScaledDepthAligner(
        rs,
        depth_intrinsics=depth_intr,
        color_intrinsics=color_intr,
        extrinsics=extr,
        depth_scale=0.001,
        width=640,
        height=360,
        fps=30,
    )
    full_aligner = ScaledDepthAligner(
        rs,
        depth_intrinsics=depth_intr,
        color_intrinsics=color_intr,
        extrinsics=extr,
        depth_scale=0.001,
        width=1280,
        height=720,
        fps=30,
    )
    try:
        out_scaled = scaled_aligner.align(raw)
        out_full_sub = full_aligner.align(raw)[::2, ::2]
        out_zero = scaled_aligner.align(np.zeros_like(raw))
    finally:
        scaled_aligner.close()
        full_aligner.close()

    assert out_scaled.shape == (360, 640)
    assert out_scaled.dtype == np.uint16
    # Never invents non-zero values or interpolates between distances.
    assert np.all(out_zero == 0)
    assert set(np.unique(out_scaled).tolist()) <= {0, 450, 1000}
    # Over 99% identical to full-res rs.align + ::2 on step scene.
    assert float(np.mean(out_scaled == out_full_sub)) > 0.99

    # Verify scale_intrinsics preserves distortion model and coefficients.
    scaled_c = scale_intrinsics(rs, color_intr, 640, 360)
    assert (scaled_c.width, scaled_c.height) == (640, 360)
    assert scaled_c.model == color_intr.model
    assert np.allclose(scaled_c.coeffs, color_intr.coeffs)


def test_scaled_aligner_skips_a_pair_left_over_from_an_earlier_push() -> None:
    """A frameset left in the syncer must not be aligned in place of the current depth."""
    import math

    rs = pytest.importorskip("pyrealsense2")
    from physicalai.capture.cameras.realsense._align import ScaledDepthAligner

    def _intr(w: int, h: int) -> object:
        intr = rs.intrinsics()
        intr.width, intr.height = w, h
        intr.fx = intr.fy = w / (2.0 * math.tan(math.radians(34.0)))
        intr.ppx, intr.ppy = w / 2.0, h / 2.0
        intr.model = rs.distortion.none
        intr.coeffs = [0.0] * 5
        return intr

    extr = rs.extrinsics()
    extr.rotation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    extr.translation = [0.0, 0.0, 0.0]
    aligner = ScaledDepthAligner(
        rs,
        depth_intrinsics=_intr(64, 36),
        color_intrinsics=_intr(128, 72),
        extrinsics=extr,
        depth_scale=0.001,
        width=64,
        height=36,
    )
    try:
        aligner._push_pair(np.full((36, 64), 500, np.uint16))  # a pair nobody waited for
        out = aligner.align(np.full((36, 64), 900, np.uint16))
    finally:
        aligner.close()
    assert set(np.unique(out).tolist()) <= {0, 900}
    assert np.any(out == 900)
