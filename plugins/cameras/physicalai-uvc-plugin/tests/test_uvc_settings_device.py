# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, SLF001

"""UVCCamera applies Linux camera settings to the device it captures from."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
import pytest

from physicalai_uvc_plugin import UVCCamera
from physicalai_uvc_plugin._camera_setting import CameraSetting
from physicalai_uvc_plugin.v4l2 import V4L2Camera, find_v4l2_device
from physicalai.capture.discovery import DeviceInfo
from physicalai.capture.errors import CaptureError, CaptureTimeoutError

if TYPE_CHECKING:
    from collections.abc import Iterator

EXPOSURE = CameraSetting(id=0x009A0902, name="exposure", setting_type="integer", value=50)
SERIAL_A = "0x11110000aaaa"
SERIAL_B = "0x21230000c456366"

Selector = int | str | dict[str, str | int]


@pytest.fixture(autouse=True)
def _no_frame_interval_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep connect() from opening real /dev/video* nodes on the test machine."""
    monkeypatch.setattr("physicalai_uvc_plugin._camera.fix_zero_frame_intervals", list)


@pytest.fixture
def touched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the device path of every standalone V4L2 controls call on Linux.

    Returns:
        The recorded device paths, in call order.
    """
    paths: list[str] = []

    class RecordingControls:
        def __init__(self, device_path: str, **_kwargs: object) -> None:
            self._device_path = device_path

        def set_control(self, _control_id: int, _value: object) -> None:
            paths.append(self._device_path)

        def list_controls(self) -> list[CameraSetting]:
            paths.append(self._device_path)
            return []

    v4l2_package = importlib.import_module("physicalai_uvc_plugin.v4l2")
    monkeypatch.setattr(v4l2_package, "V4L2CameraControls", RecordingControls)
    monkeypatch.setattr(sys, "platform", "linux")
    return paths


# ---------------------------------------------------------------------------
# OmniCamera backend (the default)
# ---------------------------------------------------------------------------


def _camera_info(index: int, serial: str) -> mock.MagicMock:
    info = mock.MagicMock()
    info.index = index
    info.name = "UVC Camera"
    info.description = ""
    info.device_meta_json = {"serial": serial}
    info.can_open.return_value = True
    return info


@pytest.fixture
def omni(monkeypatch: pytest.MonkeyPatch) -> Iterator[mock.MagicMock]:
    """Fake pynokhwa with SERIAL_A at /dev/video0 and SERIAL_B at /dev/video2.

    Yields:
        The fake pynokhwa module; set ``query.return_value`` to replug cameras.
    """
    fake = mock.MagicMock()
    fake.query.return_value = [_camera_info(0, SERIAL_A), _camera_info(2, SERIAL_B)]
    fake.resolve_camera_for_device_meta_json.side_effect = lambda meta: [
        info
        for info in fake.query.return_value
        if all(info.device_meta_json.get(key) == value for key, value in meta.items())
    ]
    stream = fake.Camera.return_value
    stream.get_format_options.return_value = [mock.MagicMock(width=640, height=480, frame_rate=30)]
    stream.poll_frame_np_with_seq.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), 0)

    monkeypatch.setitem(sys.modules, "pynokhwa", fake)
    monkeypatch.delitem(sys.modules, "physicalai_uvc_plugin._omnicamera", raising=False)
    module = importlib.import_module("physicalai_uvc_plugin._omnicamera")
    monkeypatch.setattr(module, "_usb_identity", lambda _index: None)
    yield fake
    sys.modules.pop("physicalai_uvc_plugin._omnicamera", None)


@pytest.mark.parametrize(
    "device",
    [2, "2", "index:2", "/dev/video2", SERIAL_B, {"serial": SERIAL_B}],
    ids=["index", "index-string", "synthetic-index", "device-path", "discovered-serial", "identity-dict"],
)
def test_settings_go_to_the_selected_camera(omni: mock.MagicMock, touched: list[str], device: Selector) -> None:
    UVCCamera(device=device).apply_settings(EXPOSURE)

    assert touched == ["/dev/video2"]


def test_settings_are_read_from_the_selected_camera(omni: mock.MagicMock, touched: list[str]) -> None:
    UVCCamera(device={"serial": SERIAL_B}).get_settings()

    assert touched == ["/dev/video2"]


@pytest.mark.parametrize("device_id", [2, SERIAL_B], ids=["index", "serial"])
def test_backend_options_device_id_also_drives_settings(
    omni: mock.MagicMock, touched: list[str], device_id: Selector
) -> None:
    UVCCamera(device=0, backend_options={"device_id": device_id}).apply_settings(EXPOSURE)

    assert touched == ["/dev/video2"]


def test_connected_camera_keeps_its_device_and_reconnect_resolves_again(
    omni: mock.MagicMock, touched: list[str]
) -> None:
    camera = UVCCamera(device=SERIAL_B)
    camera.connect()
    omni.query.reset_mock()

    omni.query.return_value = [_camera_info(0, SERIAL_A), _camera_info(4, SERIAL_B)]
    camera.apply_settings(EXPOSURE)
    omni.query.assert_not_called()

    camera.disconnect()
    camera.apply_settings(EXPOSURE)

    assert touched == ["/dev/video2", "/dev/video4"]


def test_failed_connect_does_not_pin_a_device(omni: mock.MagicMock, touched: list[str]) -> None:
    omni.Camera.return_value.poll_frame_np_with_seq.return_value = None
    camera = UVCCamera(device=SERIAL_B)
    with pytest.raises(CaptureTimeoutError):
        camera.connect(timeout=0.01)

    omni.query.return_value = [_camera_info(0, SERIAL_A), _camera_info(4, SERIAL_B)]
    camera.apply_settings(EXPOSURE)

    assert touched == ["/dev/video4"]


@pytest.mark.parametrize("device", ["0xdeadbeef", {"serial": "0xdeadbeef"}], ids=["string", "dict"])
def test_unknown_identity_raises_instead_of_using_video0(
    omni: mock.MagicMock, touched: list[str], device: Selector
) -> None:
    with pytest.raises(CaptureError):
        UVCCamera(device=device).apply_settings(EXPOSURE)

    assert touched == []


@pytest.mark.parametrize("device", [7, "index:7", "/dev/video7"], ids=["index", "synthetic-index", "device-path"])
def test_index_the_backend_cannot_see_raises_like_connect(
    omni: mock.MagicMock, touched: list[str], device: Selector
) -> None:
    camera = UVCCamera(device=device)

    with pytest.raises(CaptureError, match="No camera found at index 7"):
        camera.apply_settings(EXPOSURE)
    with pytest.raises(CaptureError, match="No camera found at index 7"):
        camera.connect()

    assert touched == []


@pytest.mark.parametrize("device", [SERIAL_B, {"serial": SERIAL_B}], ids=["string", "dict"])
def test_identity_shared_by_two_cameras_raises(omni: mock.MagicMock, touched: list[str], device: Selector) -> None:
    omni.query.return_value = [_camera_info(0, SERIAL_B), _camera_info(2, SERIAL_B)]

    with pytest.raises(CaptureError, match="more than one"):
        UVCCamera(device=device).apply_settings(EXPOSURE)

    assert touched == []


# ---------------------------------------------------------------------------
# V4L2 backend
# ---------------------------------------------------------------------------


def _v4l2_device(index: int, serial: str, bus: str) -> DeviceInfo:
    return DeviceInfo(
        device_id=f"/dev/video{index}",
        index=index,
        name="UVC Camera",
        driver="v4l2",
        hardware_payload={"serial": serial, "bus": bus, "index": index},
        metadata={
            "serial": serial,
            "bus_info": bus,
            # Discovery reports link names, not full paths (see _find_symlink).
            "by_id": f"usb-{serial}-video-index0",
            "by_path": f"{bus}-video-index0",
        },
    )


@pytest.fixture
def v4l2_devices(monkeypatch: pytest.MonkeyPatch) -> list[DeviceInfo]:
    """Fake V4L2 discovery with SERIAL_A at /dev/video0 and SERIAL_B at /dev/video2.

    Returns:
        The discovered devices; mutate the list to replug cameras.
    """
    devices = [_v4l2_device(0, SERIAL_A, "usb-1"), _v4l2_device(2, SERIAL_B, "usb-2")]
    discover_module = importlib.import_module("physicalai_uvc_plugin.v4l2._discover")
    monkeypatch.setattr(discover_module, "discover_v4l2", lambda: devices)
    return devices


@pytest.fixture
def no_v4l2_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if V4L2 discovery runs."""
    discover_module = importlib.import_module("physicalai_uvc_plugin.v4l2._discover")
    monkeypatch.setattr(discover_module, "discover_v4l2", mock.Mock(side_effect=AssertionError("discovery ran")))


@pytest.fixture
def fake_v4l2_stream(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace V4L2 streaming with a fake that records which device it opens.

    Returns:
        The device paths opened by connect(), in call order.
    """
    opened: list[str] = []

    def connect(self: V4L2Camera, timeout: float = 5.0) -> None:  # noqa: ARG001
        opened.append(self.device_path)
        self._connected = True

    def disconnect(self: V4L2Camera) -> None:
        self._connected = False

    monkeypatch.setattr(V4L2Camera, "connect", connect)
    monkeypatch.setattr(V4L2Camera, "_do_disconnect", disconnect)
    return opened


@pytest.mark.parametrize(
    "device",
    [SERIAL_B, {"serial": SERIAL_B}, {"bus": "usb-2"}],
    ids=["discovered-serial", "identity-dict", "bus-dict"],
)
def test_v4l2_settings_before_connect_go_to_the_identified_camera(
    v4l2_devices: list[DeviceInfo], touched: list[str], device: Selector
) -> None:
    UVCCamera(device=device, backend="v4l2").apply_settings(EXPOSURE)

    assert touched == ["/dev/video2"]


@pytest.mark.parametrize(
    "device",
    [2, "2", "index:2", "/dev/video2", {"index": 2}],
    ids=["index", "index-string", "synthetic-index", "device-path", "index-only-dict"],
)
@pytest.mark.usefixtures("no_v4l2_discovery")
def test_v4l2_index_selectors_need_no_lookup(touched: list[str], device: Selector) -> None:
    camera = UVCCamera(device=device, backend="v4l2")
    camera.apply_settings(EXPOSURE)

    assert isinstance(camera._inner, V4L2Camera)
    assert camera._inner.device_path == "/dev/video2"
    assert touched == ["/dev/video2"]


def test_v4l2_connect_opens_the_identified_camera_again_after_a_replug(
    v4l2_devices: list[DeviceInfo], fake_v4l2_stream: list[str]
) -> None:
    camera = UVCCamera(device={"serial": SERIAL_B}, backend="v4l2")
    camera.connect()
    camera.disconnect()
    v4l2_devices[1] = _v4l2_device(5, SERIAL_B, "usb-2")
    camera.connect()

    assert fake_v4l2_stream == ["/dev/video2", "/dev/video5"]


@pytest.mark.parametrize("move", [(2, 4), (0, 4), (2, 0)], ids=["video2-to-video4", "video0-to-video4", "video2-to-video0"])
def test_v4l2_discovered_payload_follows_the_camera_after_a_replug(
    v4l2_devices: list[DeviceInfo], touched: list[str], fake_v4l2_stream: list[str], move: tuple[int, int]
) -> None:
    before, after = move
    v4l2_devices[:] = [_v4l2_device(before, SERIAL_B, "usb-2")]
    payload = v4l2_devices[0].hardware_payload
    assert payload is not None
    assert payload == {"serial": SERIAL_B, "bus": "usb-2", "index": before}

    camera = UVCCamera(device=payload, backend="v4l2")
    v4l2_devices[:] = [_v4l2_device(after, SERIAL_B, "usb-2"), _v4l2_device(before, SERIAL_A, "usb-1")]
    camera.apply_settings(EXPOSURE)
    camera.connect()

    assert touched == [f"/dev/video{after}"]
    assert fake_v4l2_stream == [f"/dev/video{after}"]


def test_v4l2_connected_settings_reuse_the_capture_controls(
    touched: list[str], fake_v4l2_stream: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    camera = UVCCamera(device=2, backend="v4l2")
    camera.connect()
    applied = mock.Mock()
    listed = mock.Mock(return_value=[])
    monkeypatch.setattr(camera._inner, "apply_settings", applied)
    monkeypatch.setattr(camera._inner, "get_settings", listed)

    camera.apply_settings(EXPOSURE)
    camera.get_settings()

    applied.assert_called_once_with(EXPOSURE)
    listed.assert_called_once_with()
    assert fake_v4l2_stream == ["/dev/video2"]
    assert touched == []


@pytest.mark.usefixtures("no_v4l2_discovery")
def test_v4l2_backend_options_device_path_also_drives_settings(touched: list[str]) -> None:
    camera = UVCCamera(device=0, backend="v4l2", backend_options={"device_path": "/dev/video3"})
    camera.apply_settings(EXPOSURE)

    assert isinstance(camera._inner, V4L2Camera)
    assert camera._inner.device_path == "/dev/video3"
    assert touched == ["/dev/video3"]


@pytest.mark.parametrize("device", ["0xdeadbeef", {"serial": "0xdeadbeef"}, {"serial": SERIAL_B, "bus": "usb-1"}])
def test_v4l2_unknown_identity_raises_instead_of_using_video0(
    v4l2_devices: list[DeviceInfo], touched: list[str], fake_v4l2_stream: list[str], device: Selector
) -> None:
    camera = UVCCamera(device=device, backend="v4l2")

    with pytest.raises(CaptureError, match="No V4L2 camera"):
        camera.apply_settings(EXPOSURE)
    with pytest.raises(CaptureError, match="No V4L2 camera"):
        camera.connect()

    assert touched == []
    assert fake_v4l2_stream == []


def test_v4l2_identity_shared_by_two_cameras_raises(v4l2_devices: list[DeviceInfo], touched: list[str]) -> None:
    v4l2_devices[0] = _v4l2_device(0, SERIAL_B, "usb-1")

    with pytest.raises(CaptureError, match="more than one"):
        UVCCamera(device={"serial": SERIAL_B}, backend="v4l2").apply_settings(EXPOSURE)

    assert touched == []


@pytest.mark.parametrize(
    "identity",
    [
        SERIAL_B,
        "usb-2",
        f"usb-{SERIAL_B}-video-index0",
        f"/dev/v4l/by-id/usb-{SERIAL_B}-video-index0",
        "/dev/v4l/by-path/usb-2-video-index0",
        {"serial": SERIAL_B, "bus": "usb-2"},
        {"by_id": f"/dev/v4l/by-id/usb-{SERIAL_B}-video-index0"},
        {"serial": SERIAL_B, "bus": "usb-2", "index": 7},
        {"index": 2},
    ],
    ids=[
        "serial",
        "bus",
        "by-id-name",
        "by-id-path",
        "by-path-path",
        "dict",
        "dict-by-id-path",
        "dict-with-stale-index",
        "index-only-dict",
    ],
)
def test_find_v4l2_device_matches_any_reported_identity(
    v4l2_devices: list[DeviceInfo], identity: str | dict[str, str | int]
) -> None:
    assert find_v4l2_device(identity) == "/dev/video2"


def test_find_v4l2_device_rejects_an_empty_dict(v4l2_devices: list[DeviceInfo]) -> None:
    with pytest.raises(CaptureError, match="No V4L2 camera"):
        find_v4l2_device({})
