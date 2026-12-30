# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 - load the network SDK only when connecting

"""Shared rosbridge (roslibpy) connection lifecycle management."""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, cast

from loguru import logger

from physicalai_ros2_bridge_plugin.constants import DEFAULT_ROSBRIDGE_HOST, DEFAULT_ROSBRIDGE_PORT

if TYPE_CHECKING:
    import roslibpy
    from roslibpy.comm.comm_autobahn import AutobahnRosBridgeClientFactory

_MAX_PORT = 65535


class RosbridgeConnection:
    """Owns a ``roslibpy.Ros`` client and manages its connect/disconnect lifecycle.

    :class:`~physicalai_ros2_bridge_plugin.robot.RosRobot` and
    :class:`~physicalai_ros2_bridge_plugin.camera.RosCamera` both extend this class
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

            # Pin the owned transport so cleanup can cancel its connector/retries.
            # Borrowed clients retain their caller-selected transport and lifecycle.
            self._ros = roslibpy.Ros(host=self._host, port=self._port, transport="twisted")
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
            msg = f"Failed to connect to rosbridge at {self._host}:{self._port}: {e}"
            raise ConnectionError(msg) from e

        if not ros.is_connected:
            msg = f"Failed to connect to rosbridge at {self._host}:{self._port}"
            raise ConnectionError(msg)

    def _disconnect_ros(self) -> None:
        """Close the underlying websocket connection. Safe to call repeatedly."""
        if self._ros is None or not self._owns_ros:
            return
        try:
            self._close_owned_ros()
        except Exception:  # noqa: BLE001 - shutdown must not prevent remaining cleanup
            logger.exception("Error closing rosbridge connection")
        else:
            self._ros = None

    def _close_owned_ros(self) -> None:
        """Cancel the owned Twisted connector without terminating its reactor.

        Raises:
            TimeoutError: If reactor-thread cleanup does not complete in time.
        """
        from twisted.internet import reactor
        from twisted.python.threadable import isInIOThread

        ros = self._ros
        if ros is None:
            return
        finished = threading.Event()
        errors: list[Exception] = []

        def cancel() -> None:
            try:
                factory = cast("AutobahnRosBridgeClientFactory", ros.factory)
                factory.stopTrying()
                factory.remove_all_listeners()
                connector = factory.connector
                if connector is not None:
                    connector.disconnect()
            except Exception as exc:  # noqa: BLE001 - transfer reactor-thread failures to the caller
                errors.append(exc)
            finally:
                finished.set()

        # Ros.close() is a no-op while disconnected; stopTrying() also cancels
        # delayed retries. FIFO reactor scheduling runs initial _connect before
        # cancel, covering clients whose constructor queued an initial attempt.
        ros.factory.manager.run()
        if isInIOThread():
            cancel()
        else:
            reactor.callFromThread(cancel)
        if not finished.wait(self._connect_timeout):
            msg = "Timed out cancelling the owned rosbridge connection."
            raise TimeoutError(msg)
        if errors:
            raise errors[0]
