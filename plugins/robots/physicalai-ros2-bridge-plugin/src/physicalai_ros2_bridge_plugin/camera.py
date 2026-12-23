# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 - load the network SDK only for live operations

"""ROS 2 camera adapter that reads image frames from a rosbridge server using roslibpy.

Supports raw ``sensor_msgs/Image`` topics as well as ``sensor_msgs/CompressedImage``
topics published by ``compressed_image_transport`` (JPEG/PNG payloads).
"""

from __future__ import annotations

import base64
import threading
import time
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from loguru import logger

from physicalai.capture.camera import Camera, ColorMode
from physicalai.capture.errors import CaptureError, CaptureTimeoutError, NotConnectedError
from physicalai.capture.frame import Frame
from physicalai.config import export_config
from physicalai_ros2_bridge_plugin._connection import RosbridgeConnection
from physicalai_ros2_bridge_plugin.constants import (
    COMPRESSED_IMAGE_MESSAGE_TYPE,
    DEFAULT_IMAGE_TOPIC,
    DEFAULT_ROSBRIDGE_HOST,
    DEFAULT_ROSBRIDGE_PORT,
    IMAGE_ENCODING_SPECS,
    IMAGE_MESSAGE_TYPE,
    VALID_IMAGE_MESSAGE_TYPES,
)

RosCameraMessageType = Literal["sensor_msgs/Image", "sensor_msgs/CompressedImage"]

if TYPE_CHECKING:
    import roslibpy

_POLL_INTERVAL_S: float = 0.01
_COLOR_IMAGE_NDIM: int = 3
_ROSAPI_TOPICS_SERVICE: str = "/rosapi/topics"
_ROSAPI_TOPICS_SERVICE_TYPE: str = "rosapi/Topics"
_MAX_IMAGE_BYTES: int = 64 * 1024 * 1024


@export_config(class_path="physicalai_ros2_bridge_plugin.RosCamera")
class RosCamera(RosbridgeConnection, Camera):
    """Reads image frames from a ROS topic through rosbridge (via roslibpy).

    Subscribes to either a raw ``sensor_msgs/Image`` topic or a compressed
    ``sensor_msgs/CompressedImage`` topic (as published by
    ``compressed_image_transport``, typically on a ``.../compressed``
    sibling of the raw topic) and decodes messages into :class:`Frame`.
    """

    def __init__(
        self,
        topic: str = DEFAULT_IMAGE_TOPIC,
        *,
        host: str = DEFAULT_ROSBRIDGE_HOST,
        port: int = DEFAULT_ROSBRIDGE_PORT,
        message_type: RosCameraMessageType | None = None,
        use_compressed: bool = True,
        color_mode: ColorMode | str = ColorMode.RGB,
        connect_timeout: float = 10.0,
        ros: roslibpy.Ros | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            topic: Raw image topic, e.g. ``/camera/image_raw``. When
                ``use_compressed`` finds a ``<topic>/compressed`` sibling on
                the server, that topic is subscribed to instead.
            host: Rosbridge server host.
            port: Rosbridge server websocket port.
            message_type: Force ``"sensor_msgs/Image"`` or
                ``"sensor_msgs/CompressedImage"``, bypassing auto-detection.
                ``None`` (default) auto-detects based on ``use_compressed``.
            use_compressed: When ``message_type`` is ``None``, probe the
                rosbridge server for a ``<topic>/compressed``
                (``sensor_msgs/CompressedImage``) sibling topic on
                :meth:`connect` and prefer it over the raw topic if present.
            color_mode: Pixel format for returned colour frames.
            connect_timeout: Seconds to wait for the rosbridge connection.
            ros: Pre-built ``roslibpy.Ros`` client, mainly for testing.

        Raises:
            ValueError: If any parameter has an invalid value.
        """
        if message_type is not None and message_type not in VALID_IMAGE_MESSAGE_TYPES:
            msg = f"Invalid message_type {message_type!r}. Must be one of {sorted(VALID_IMAGE_MESSAGE_TYPES)}."
            raise ValueError(msg)
        if not topic.startswith("/") or not topic.strip("/") or any(char.isspace() for char in topic):
            msg = "topic must be an absolute ROS topic name without whitespace."
            raise ValueError(msg)

        Camera.__init__(self, color_mode=color_mode)
        RosbridgeConnection.__init__(self, host=host, port=port, connect_timeout=connect_timeout, ros=ros)

        self._base_topic = topic
        self._topic_name = topic
        self._explicit_message_type = message_type
        self._use_compressed = use_compressed
        self._message_type: RosCameraMessageType = message_type or IMAGE_MESSAGE_TYPE
        self._topic: roslibpy.Topic | None = None
        self._latest_frame: Frame | None = None
        self._frame_error: CaptureError | None = None
        self._frame_lock = threading.Lock()
        self._sequence = 0
        self._connected = False

    def connect(self, timeout: float = 5.0) -> None:
        """Open the rosbridge connection, subscribe, and wait for the first frame.

        If ``message_type`` was not forced at construction, the rosbridge
        server is probed for a ``<topic>/compressed`` sibling topic and, when
        ``use_compressed`` is set, that topic is preferred over the raw one.

        Raises ``CaptureTimeoutError`` if no frame arrives within *timeout*.
        """
        from physicalai_ros2_bridge_plugin._topics import ManagedTopic

        if self.is_connected:
            return

        with self._frame_lock:
            previous = self._latest_frame
        try:
            self._connect_ros()
            if self._topic is None:
                self._resolve_transport()
                self._topic = ManagedTopic(self.ros, self._topic_name, self._message_type)
                self._topic.subscribe(self._on_message)
            self._wait_for_frame(timeout, since=previous)
        except Exception:
            self._do_disconnect()
            raise

        self._connected = True
        logger.info(f"RosCamera connected to {self._topic_name} ({self._message_type})")

    def _resolve_transport(self) -> None:
        """Pick the topic/message type to subscribe to, auto-detecting compressed transport."""
        self._topic_name = self._base_topic
        if self._explicit_message_type is not None:
            self._message_type = self._explicit_message_type
            return

        self._message_type = IMAGE_MESSAGE_TYPE
        if not self._use_compressed:
            return

        compressed_topic = f"{self._base_topic.rstrip('/')}/compressed"
        if self._topic_exists(compressed_topic):
            self._topic_name = compressed_topic
            self._message_type = COMPRESSED_IMAGE_MESSAGE_TYPE

    def _topic_exists(self, topic: str) -> bool:
        """Check whether *topic* is currently published, via the rosapi service.

        Returns:
            True if *topic* is currently published, False otherwise or if
            the rosapi service is unavailable.
        """
        import roslibpy

        service = roslibpy.Service(self.ros, _ROSAPI_TOPICS_SERVICE, _ROSAPI_TOPICS_SERVICE_TYPE)
        try:
            response = service.call(roslibpy.ServiceRequest(), timeout=self._connect_timeout)
        except Exception:  # noqa: BLE001 - optional ROS API service can be unavailable
            logger.debug(f"Could not query {_ROSAPI_TOPICS_SERVICE} to detect compressed transport for {topic}")
            return False
        return topic in ((response or {}).get("topics") or [])

    def _do_disconnect(self) -> None:
        if self._topic is not None:
            try:
                self._topic.unsubscribe()
            except Exception:  # noqa: BLE001 - finish releasing the connection if unsubscribe fails
                logger.exception("Error unsubscribing from {}", self._topic_name)
            self._topic = None

        self._disconnect_ros()
        with self._frame_lock:
            self._latest_frame = None
            self._frame_error = None
            self._sequence = 0
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Whether the camera is currently subscribed and receiving frames."""
        return bool(self._connected and self._ros is not None and self._ros.is_connected)

    @property
    def device_id(self) -> str:
        """Stable identifier combining the rosbridge endpoint and topic."""
        return f"rosbridge://{self._host}:{self._port}{self._topic_name}"

    def read(self, timeout: float = 2.0) -> Frame:
        """Read the next frame, blocking until a new message arrives.

        Args:
            timeout: Maximum seconds to wait for a new frame.

        Returns:
            The next decoded frame.

        Raises:
            NotConnectedError: If not connected.
        """
        if not self.is_connected:
            raise NotConnectedError
        with self._frame_lock:
            previous = self._latest_frame
        return self._wait_for_frame(timeout, since=previous)

    def read_latest(self) -> Frame:
        """Read the most recently received frame without waiting.

        Returns:
            The most recently decoded frame.

        Raises:
            NotConnectedError: If not connected.
            CaptureError: If the received message cannot be decoded.
        """
        if not self.is_connected:
            raise NotConnectedError
        with self._frame_lock:
            frame = self._latest_frame
            error = self._frame_error
        if error is not None:
            raise error
        if frame is None:
            msg = f"No frame received yet from {self._topic_name}"
            raise CaptureError(msg)
        return frame

    def _on_message(self, message: dict[str, Any]) -> None:
        with self._frame_lock:
            try:
                self._latest_frame = self._decode_frame(message)
            except CaptureError as exc:
                self._latest_frame = None
                self._frame_error = exc
            except cv2.error as exc:
                self._latest_frame = None
                self._frame_error = CaptureError(f"Failed to decode image on {self._topic_name}: {exc}")
            else:
                self._frame_error = None
                self._sequence += 1

    def _wait_for_frame(self, timeout: float, *, since: Frame | None) -> Frame:
        deadline = time.monotonic() + timeout
        while True:
            with self._frame_lock:
                frame = self._latest_frame
                error = self._frame_error
            if error is not None:
                raise error
            if frame is not None and frame is not since:
                return frame
            if self._ros is None or not self._ros.is_connected:
                raise NotConnectedError
            if time.monotonic() >= deadline:
                msg = f"Timed out waiting for a frame on {self._topic_name} after {timeout} seconds."
                raise CaptureTimeoutError(msg)
            time.sleep(_POLL_INTERVAL_S)

    def _decode_frame(self, message: dict[str, Any]) -> Frame:
        if self._message_type == COMPRESSED_IMAGE_MESSAGE_TYPE:
            data = self._decode_compressed(message)
        else:
            data = self._decode_raw(message)

        return Frame(data=data, timestamp=time.monotonic(), sequence=self._sequence)

    def _decode_compressed(self, message: dict[str, Any]) -> np.ndarray:
        encoded = message.get("data")
        if not encoded:
            msg = f"CompressedImage message on {self._topic_name} has no data."
            raise CaptureError(msg)

        raw = self._decode_payload(encoded)
        buffer = np.frombuffer(raw, dtype=np.uint8)
        read_flag = cv2.IMREAD_GRAYSCALE if self._color_mode == ColorMode.GRAY else cv2.IMREAD_COLOR
        decoded = cv2.imdecode(buffer, read_flag)
        if decoded is None:
            msg = f"Failed to decode compressed image on {self._topic_name} (format={message.get('format')!r})."
            raise CaptureError(msg)

        if read_flag == cv2.IMREAD_COLOR and self._color_mode == ColorMode.RGB:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        return decoded

    def _decode_raw(self, message: dict[str, Any]) -> np.ndarray:
        encoding = message.get("encoding", "")
        spec = IMAGE_ENCODING_SPECS.get(encoding)
        if spec is None:
            msg = f"Unsupported image encoding {encoding!r} on {self._topic_name}."
            raise CaptureError(msg)
        dtype, channels = spec

        encoded = message.get("data")
        if not encoded:
            msg = f"Image message on {self._topic_name} has no data."
            raise CaptureError(msg)

        try:
            height = int(message["height"])
            width = int(message["width"])
            row_bytes = width * channels * dtype.itemsize
            step_value = message.get("step", row_bytes)
            step = int(step_value if step_value is not None else -1)
        except (KeyError, TypeError, ValueError) as exc:
            msg = "Image dimensions and step must be integers."
            raise CaptureError(msg) from exc
        if height <= 0 or width <= 0 or step < row_bytes or height * step > _MAX_IMAGE_BYTES:
            msg = "Image dimensions or row stride are invalid or exceed the 64 MiB limit."
            raise CaptureError(msg)
        raw = self._decode_payload(encoded)
        if len(raw) < height * step:
            msg = "Image data is smaller than expected."
            raise CaptureError(msg)

        wire_dtype = dtype.newbyteorder(">" if message.get("is_bigendian") else "<")
        array = np.ndarray(
            (height, width, channels),
            dtype=wire_dtype,
            buffer=raw,
            strides=(step, channels * dtype.itemsize, dtype.itemsize),
        ).astype(dtype, copy=True)
        if channels == 1:
            array = array[..., 0]
        return self._apply_color_mode(array, encoding)

    @staticmethod
    def _decode_payload(encoded: object) -> bytes:
        if not isinstance(encoded, str) or len(encoded) > ((_MAX_IMAGE_BYTES + 2) // 3) * 4:
            msg = "Image payload must be base64 text no larger than 64 MiB decoded."
            raise CaptureError(msg)
        try:
            return base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            msg = "Invalid base64 image payload."
            raise CaptureError(msg) from exc

    def _apply_color_mode(self, array: np.ndarray, encoding: str) -> np.ndarray:
        if array.ndim != _COLOR_IMAGE_NDIM:
            return array

        # Frame's color contract has exactly three channels, including when the
        # requested channel order already matches an RGBA/BGRA source.
        array = np.ascontiguousarray(array[..., :3])
        is_bgr = encoding.startswith(("bgr", "bgra"))
        is_rgb = encoding.startswith(("rgb", "rgba"))
        if self._color_mode == ColorMode.GRAY:
            if is_bgr:
                return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
            if is_rgb:
                return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        elif self._color_mode == ColorMode.RGB and is_bgr:
            return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        elif self._color_mode == ColorMode.BGR and is_rgb:
            return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        return array
