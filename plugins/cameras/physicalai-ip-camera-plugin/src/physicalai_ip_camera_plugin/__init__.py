# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""IP camera driver and Physical AI Studio catalog integration."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._camera import IPCamera
    from .studio_catalog import IPCameraPayload

__all__ = ["IPCamera", "IPCameraPayload"]


def __getattr__(name: str) -> object:
    """Load camera drivers and catalog types only when requested.

    Returns:
        The requested camera class or catalog type.

    Raises:
        AttributeError: If the name is not exported by this package.
    """
    if name == "IPCamera":
        return getattr(import_module("physicalai_ip_camera_plugin._camera"), name)
    if name == "IPCameraPayload":
        return getattr(import_module("physicalai_ip_camera_plugin.studio_catalog"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
