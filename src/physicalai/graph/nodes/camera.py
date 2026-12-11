# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Camera capture nodes for runtime graphs."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, ClassVar

from physicalai.capture import Frame
from physicalai.graph.types import Node

if TYPE_CHECKING:
    from collections.abc import Mapping

    from physicalai.capture import Camera


class CameraNode(Node):
    """Publish the frame returned by the configured camera on each step."""

    outputs: ClassVar[Mapping[str, type]] = {"frame": Frame}

    def __init__(self, name: str, camera: Camera) -> None:
        """Store a disconnected camera for the node to manage."""
        super().__init__(name)
        self._camera = camera

    def setup(self) -> None:
        """Connect the supplied camera on the assigned thread.

        Raises:
            RuntimeError: If the camera is already connected.
        """
        camera = self._camera
        if camera.is_connected:
            msg = f"{self.name}: setup requires a disconnected camera"
            raise RuntimeError(msg)

        with ExitStack() as rollback:
            rollback.callback(camera.disconnect)
            camera.connect()
            rollback.pop_all()

    def __call__(self) -> dict[str, Frame]:
        """Publish the camera's latest frame as-is.

        Returns:
            The camera's frame under the ``frame`` output key.
        """
        return {"frame": self._camera.read_latest()}

    def stop(self) -> None:
        """Release the camera after successful setup, even if the connection failed."""
        self._camera.disconnect()
