# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 - load the network SDK only when connecting

"""Shared rosbridge (roslibpy) connection lifecycle management."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from loguru import logger

from physicalai_ros2_plugin.constants import DEFAULT_ROSBRIDGE_HOST, DEFAULT_ROSBRIDGE_PORT

if TYPE_CHECKING:
    import roslibpy

_MAX_PORT = 65535


class RosbridgeConnection:
    """Owns a ``roslibpy.Ros`` client and manages its connect/disconnect lifecycle.

    :class:`~physicalai_ros2_plugin.robot.RosRobot` and
    :class:`~physicalai_ros2_plugin.camera.RosCamera` both extend this class
    to avoid duplicating the low-level websocket connection handling; each
    subclass is still responsible for its own topics and connection state.
    """

    def __init__(
        self,
        *,
        host: str = DEFAULT_ROSBRIDGE_HOST,
        port: int = DEFAULT_ROSBRIDGE_PORT,
        connect_timeout: float = 10.0,
        ros: roslibpy.Ros | None = None,
    ) -> None:
        """Store connection parameters and create (or reuse) a roslibpy client.

        Args:
            host: Rosbridge server host.
            port: Rosbridge server websocket port.
            connect_timeout: Seconds to wait for the rosbridge connection.
            ros: Pre-built ``roslibpy.Ros`` client, mainly for testing.

        Raises:
            ValueError: If ``connect_timeout`` is not positive.
        """
        if not host.strip() or any(char in host for char in "/\\?#@"):
            msg = "host must be a non-empty hostname or IP address, not a URL."
            raise ValueError(msg)
        if not 1 <= port <= _MAX_PORT:
            msg = "port must be between 1 and 65535."
            raise ValueError(msg)
        if not math.isfinite(connect_timeout) or connect_timeout <= 0:
            msg = f"connect_timeout must be positive, got {connect_timeout!r}"
            raise ValueError(msg)

        self._host = host
        self._port = port
        self._connect_timeout = connect_timeout
        self._ros = ros
        self._owns_ros = ros is None

    @property
    def ros(self) -> roslibpy.Ros:
        """The underlying roslibpy client."""
        if self._ros is None:
            import roslibpy

            self._ros = roslibpy.Ros(host=self._host, port=self._port)
        return self._ros

    @property
    def host(self) -> str:
        """Rosbridge server host."""
        return self._host

    @property
    def port(self) -> int:
        """Rosbridge server websocket port."""
        return self._port

    def _connect_ros(self) -> None:
        """Open the underlying websocket connection. Idempotent.

        Raises:
            ConnectionError: If the rosbridge connection cannot be established.
        """
        ros = self.ros
        if ros.is_connected:
            return

        try:
            ros.run(timeout=self._connect_timeout)
        except Exception as e:
            msg = f"Failed to connect to rosbridge at ws://{self._host}:{self._port}: {e}"
            raise ConnectionError(msg) from e

        if not ros.is_connected:
            msg = f"Failed to connect to rosbridge at ws://{self._host}:{self._port}"
            raise ConnectionError(msg)

    def _disconnect_ros(self) -> None:
        """Close the underlying websocket connection. Safe to call repeatedly."""
        if self._ros is None or not self._owns_ros:
            return
        try:
            # close() permits reconnecting; terminate() stops the global reactor.
            self._ros.close()
        except Exception:  # noqa: BLE001 - shutdown must not prevent remaining cleanup
            logger.exception("Error closing rosbridge connection")
        finally:
            self._ros = None
