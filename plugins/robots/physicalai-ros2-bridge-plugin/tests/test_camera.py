from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable


class _FakeRos:
    def __init__(self) -> None:
        self.is_connected = False
        self.terminated = False

    def run(self, timeout: float | None = None) -> None:
        self.is_connected = True

    def terminate(self) -> None:
        self.terminated = True
        self.is_connected = False


class _FakeTopic:
    instances: ClassVar[list[_FakeTopic]] = []

    def __init__(self, ros: _FakeRos, name: str, message_type: str) -> None:
        self.ros = ros
        self.name = name
        self.message_type = message_type
        self.callback: Callable[[dict[str, Any]], None] | None = None
        _FakeTopic.instances.append(self)

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self.callback = callback
        callback(_compressed_image_message() if self.message_type == "sensor_msgs/CompressedImage" else _raw_image_message())

    def unsubscribe(self) -> None:
        self.callback = None


@pytest.fixture
def fake_topic(monkeypatch: pytest.MonkeyPatch) -> type[_FakeTopic]:
    from physicalai_ros2_bridge_plugin import _topics

    _FakeTopic.instances = []
    monkeypatch.setattr(_topics, "ManagedTopic", _FakeTopic)
    return _FakeTopic


class _FakeService:
    response: ClassVar[dict[str, Any]] = {"topics": []}

    def __init__(self, ros: _FakeRos, name: str, service_type: str) -> None:
        self.ros = ros
        self.name = name
        self.service_type = service_type

    def call(self, request: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        return dict(_FakeService.response)


@pytest.fixture
def fake_rosapi(monkeypatch: pytest.MonkeyPatch) -> type[_FakeService]:
    import roslibpy

    _FakeService.response = {"topics": []}
    monkeypatch.setattr(roslibpy, "Service", _FakeService)
    monkeypatch.setattr(roslibpy, "ServiceRequest", dict)
    return _FakeService


def _raw_image_message(*, encoding: str = "rgb8", height: int = 2, width: int = 2) -> dict[str, Any]:
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1}[encoding]
    raw = bytes(range(height * width * channels))
    return {
        "height": height,
        "width": width,
        "encoding": encoding,
        "data": base64.b64encode(raw).decode("ascii"),
    }


def _compressed_image_message() -> dict[str, Any]:
    import cv2

    array = np.zeros((4, 4, 3), dtype=np.uint8)
    array[..., 0] = 255
    ok, buffer = cv2.imencode(".png", array)
    assert ok
    return {"format": "png", "data": base64.b64encode(buffer.tobytes()).decode("ascii")}


def test_invalid_message_type_raises(fake_topic: type[_FakeTopic]) -> None:
    from physicalai_ros2_bridge_plugin import RosCamera

    with pytest.raises(ValueError, match="Invalid message_type"):
        RosCamera(message_type="sensor_msgs/String", ros=_FakeRos())


def test_connect_subscribes_and_waits_for_first_frame(fake_topic: type[_FakeTopic]) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    camera = RosCamera(ros=_FakeRos())
    camera.connect()

    assert camera.is_connected
    (topic,) = fake_topic.instances
    assert topic.message_type == "sensor_msgs/Image"


def test_auto_detects_compressed_topic_when_available(
    fake_topic: type[_FakeTopic], fake_rosapi: type[_FakeService],
) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    fake_rosapi.response = {"topics": ["/camera/image_raw/compressed"]}
    camera = RosCamera(ros=_FakeRos())
    camera.connect()

    (topic,) = fake_topic.instances
    assert topic.name == "/camera/image_raw/compressed"
    assert topic.message_type == "sensor_msgs/CompressedImage"


def test_falls_back_to_raw_when_compressed_topic_missing(
    fake_topic: type[_FakeTopic], fake_rosapi: type[_FakeService],
) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    fake_rosapi.response = {"topics": []}
    camera = RosCamera(ros=_FakeRos())
    camera.connect()

    (topic,) = fake_topic.instances
    assert topic.name == "/camera/image_raw"
    assert topic.message_type == "sensor_msgs/Image"


def test_use_compressed_false_skips_detection(
    fake_topic: type[_FakeTopic], fake_rosapi: type[_FakeService],
) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    fake_rosapi.response = {"topics": ["/camera/image_raw/compressed"]}
    camera = RosCamera(use_compressed=False, ros=_FakeRos())
    camera.connect()

    (topic,) = fake_topic.instances
    assert topic.name == "/camera/image_raw"
    assert topic.message_type == "sensor_msgs/Image"


def test_explicit_message_type_skips_detection(
    fake_topic: type[_FakeTopic], fake_rosapi: type[_FakeService],
) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    fake_rosapi.response = {"topics": ["/camera/image_raw/compressed"]}
    camera = RosCamera(message_type="sensor_msgs/Image", ros=_FakeRos())
    camera.connect()

    (topic,) = fake_topic.instances
    assert topic.name == "/camera/image_raw"
    assert topic.message_type == "sensor_msgs/Image"


def test_read_raw_rgb8_frame(fake_topic: type[_FakeTopic]) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    camera = RosCamera(ros=_FakeRos())
    camera._connected = True  # ruff: ignore[private-member-access]
    camera.ros.is_connected = True
    camera._topic = fake_topic(_FakeRos(), "/camera/image_raw", "sensor_msgs/Image")  # ruff: ignore[private-member-access]

    message = _raw_image_message()
    camera._on_message(message)  # ruff: ignore[private-member-access]

    frame = camera.read_latest()

    assert frame.data.shape == (2, 2, 3)
    assert frame.data.dtype == np.uint8


def test_read_compressed_frame(fake_topic: type[_FakeTopic]) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    camera = RosCamera(message_type="sensor_msgs/CompressedImage", ros=_FakeRos())
    camera._connected = True  # ruff: ignore[private-member-access]
    camera.ros.is_connected = True

    message = _compressed_image_message()
    camera._on_message(message)  # ruff: ignore[private-member-access]

    frame = camera.read_latest()

    assert frame.data.shape == (4, 4, 3)
    assert frame.data.dtype == np.uint8
    # Source array's channel 0 (BGR from cv2) ends up at RGB index 2 after
    # the default color_mode=RGB conversion.
    assert frame.data[0, 0, 2] == 255


def test_read_latest_without_connection_raises(fake_topic: type[_FakeTopic]) -> None:
    from physicalai.capture.errors import NotConnectedError

    from physicalai_ros2_bridge_plugin.camera import RosCamera

    camera = RosCamera(ros=_FakeRos())

    with pytest.raises(NotConnectedError):
        camera.read_latest()


def test_read_times_out_without_new_message(fake_topic: type[_FakeTopic]) -> None:
    from physicalai.capture.errors import CaptureTimeoutError

    from physicalai_ros2_bridge_plugin.camera import RosCamera

    camera = RosCamera(ros=_FakeRos())
    camera._connected = True  # ruff: ignore[private-member-access]
    camera.ros.is_connected = True
    camera._on_message(_raw_image_message())

    with pytest.raises(CaptureTimeoutError):
        camera.read(timeout=0.05)


def test_disconnect_unsubscribes(fake_topic: type[_FakeTopic]) -> None:
    from physicalai_ros2_bridge_plugin.camera import RosCamera

    camera = RosCamera(ros=_FakeRos())
    camera._connected = True  # ruff: ignore[private-member-access]
    topic = fake_topic(_FakeRos(), "/camera/image_raw", "sensor_msgs/Image")
    camera._topic = topic  # ruff: ignore[private-member-access]
    topic.callback = lambda _msg: None

    camera.disconnect()

    assert not camera.is_connected
    assert topic.callback is None


def test_raw_row_padding_and_big_endian() -> None:
    from physicalai_ros2_bridge_plugin import RosCamera

    camera = RosCamera(message_type="sensor_msgs/Image", ros=_FakeRos())
    raw = b"\x00\x01\x00\x02\xff\xff\x00\x03\x00\x04\xff\xff"
    data = camera._decode_raw({
        "height": 2, "width": 2, "step": 6, "encoding": "mono16", "is_bigendian": True,
        "data": base64.b64encode(raw).decode("ascii"),
    })
    np.testing.assert_array_equal(data, [[1, 2], [3, 4]])
    assert data.dtype == np.uint16


@pytest.mark.parametrize("changes", [
    {"data": "not base64"}, {"height": -1}, {"width": 0}, {"step": 1},
    {"data": "YQ=="}, {"encoding": "unknown"}, {"height": 100_000_000},
])
def test_invalid_raw_images_raise_capture_error(changes: dict[str, Any]) -> None:
    from physicalai.capture.errors import CaptureError
    from physicalai_ros2_bridge_plugin import RosCamera

    camera = RosCamera(ros=_FakeRos())
    with pytest.raises(CaptureError):
        camera._decode_raw({**_raw_image_message(), **changes})


def test_invalid_first_frame_cleans_up(fake_topic: type[_FakeTopic], monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.capture.errors import CaptureError
    from physicalai_ros2_bridge_plugin import RosCamera

    def subscribe(self: _FakeTopic, callback: Callable[[dict[str, Any]], None]) -> None:
        self.callback = callback
        callback({**_raw_image_message(), "encoding": "unknown"})

    monkeypatch.setattr(fake_topic, "subscribe", subscribe)
    camera = RosCamera(use_compressed=False, ros=_FakeRos())
    with pytest.raises(CaptureError):
        camera.connect()
    assert not camera.is_connected
    assert fake_topic.instances[0].callback is None


def test_cached_frame_preserves_metadata_and_is_not_decoded_again(
    fake_topic: type[_FakeTopic], monkeypatch: pytest.MonkeyPatch
) -> None:
    from physicalai_ros2_bridge_plugin import RosCamera

    camera = RosCamera(use_compressed=False, ros=_FakeRos())
    camera.connect()
    first = camera.read_latest()
    assert first.sequence == 0

    def fail(message: dict[str, Any]) -> None:
        pytest.fail("A cached frame must not be decoded again")

    monkeypatch.setattr(camera, "_decode_frame", fail)
    assert camera.read_latest() is first
    assert camera.read_latest().timestamp == first.timestamp
    assert camera.read_latest().sequence == first.sequence


def test_read_waits_for_a_new_frame_and_advances_sequence_once(
    fake_topic: type[_FakeTopic], monkeypatch: pytest.MonkeyPatch
) -> None:
    from physicalai_ros2_bridge_plugin import camera as camera_module

    camera = camera_module.RosCamera(use_compressed=False, ros=_FakeRos())
    camera.connect()
    first = camera.read_latest()
    monkeypatch.setattr(camera_module.time, "sleep", lambda delay: camera._on_message(_raw_image_message()))
    second = camera.read(timeout=0.1)
    assert second is not first
    assert second.sequence == first.sequence + 1
    assert second.timestamp >= first.timestamp
    assert camera.read_latest() is second


def test_invalid_frame_does_not_refresh_cached_pixels(fake_topic: type[_FakeTopic]) -> None:
    from physicalai.capture.errors import CaptureError
    from physicalai_ros2_bridge_plugin import RosCamera

    camera = RosCamera(use_compressed=False, ros=_FakeRos())
    camera.connect()
    camera._on_message({**_raw_image_message(), "encoding": "invalid"})
    with pytest.raises(CaptureError, match="Unsupported image encoding"):
        camera.read_latest()
    camera._on_message(_raw_image_message())
    assert camera.read_latest().sequence == 1


def test_camera_recovery_reuses_subscription_and_waits_for_a_new_frame(
    fake_topic: type[_FakeTopic], monkeypatch: pytest.MonkeyPatch
) -> None:
    from physicalai_ros2_bridge_plugin import RosCamera

    ros = _FakeRos()
    camera = RosCamera(use_compressed=False, ros=ros)
    camera.connect()
    first = camera.read_latest()
    topic = fake_topic.instances[0]
    ros.is_connected = False

    def reconnect(timeout: float) -> None:
        ros.is_connected = True
        topic.callback(_raw_image_message())

    monkeypatch.setattr(ros, "run", reconnect)
    camera.connect()
    assert fake_topic.instances == [topic]
    assert camera.read_latest().sequence == first.sequence + 1
    camera.disconnect()
    assert topic.callback is None


@pytest.mark.parametrize("encoding", ["rgba8", "bgra8"])
@pytest.mark.parametrize("color_mode", ["rgb", "bgr", "gray"])
def test_alpha_encodings_follow_frame_color_contract(encoding: str, color_mode: str) -> None:
    from physicalai_ros2_bridge_plugin import RosCamera

    camera = RosCamera(color_mode=color_mode, ros=_FakeRos())
    pixel = [10, 20, 30, 250] if encoding == "rgba8" else [30, 20, 10, 250]
    data = camera._decode_raw({
        "height": 1, "width": 1, "encoding": encoding,
        "data": base64.b64encode(bytes(pixel)).decode("ascii"),
    })
    expected = [[18]] if color_mode == "gray" else [[[10, 20, 30] if color_mode == "rgb" else [30, 20, 10]]]
    np.testing.assert_array_equal(data, expected)
    assert data.dtype == np.uint8
    assert data.flags.c_contiguous
