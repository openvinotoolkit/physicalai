# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RealSense camera driver and Physical AI Studio catalog integration."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._camera import RealSenseCamera
    from ._discover import discover_realsense
    from .studio_catalog import RealSenseCameraPayload, RealSenseCameraProbe

__all__ = ["RealSenseCamera", "RealSenseCameraPayload", "RealSenseCameraProbe", "discover_realsense"]


def __getattr__(name: str) -> object:
    """Load camera drivers and catalog types only when requested.

    Returns:
        The requested camera class, discovery function, or catalog type.

    Raises:
        AttributeError: If the name is not exported by this package.
    """
    if name == "RealSenseCamera":
        return getattr(import_module("physicalai_realsense_plugin._camera"), name)
    if name == "discover_realsense":
        return getattr(import_module("physicalai_realsense_plugin._discover"), name)
    if name in {"RealSenseCameraPayload", "RealSenseCameraProbe"}:
        return getattr(import_module("physicalai_realsense_plugin.studio_catalog"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
