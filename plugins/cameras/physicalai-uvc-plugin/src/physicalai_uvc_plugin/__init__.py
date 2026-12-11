# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""USB camera drivers and Physical AI Studio catalog integration."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._camera import UVCCamera
    from ._camera_setting import CameraSetting
    from ._discover import discover_uvc

__all__ = ["CameraSetting", "UVCCamera", "discover_uvc"]


def __getattr__(name: str) -> object:
    """Load camera drivers only when requested.

    Returns:
        The requested camera class, discovery function, or settings type.

    Raises:
        AttributeError: If the name is not exported by this package.
    """
    if name == "UVCCamera":
        return getattr(import_module("physicalai_uvc_plugin._camera"), name)
    if name == "CameraSetting":
        return getattr(import_module("physicalai_uvc_plugin._camera_setting"), name)
    if name == "discover_uvc":
        return getattr(import_module("physicalai_uvc_plugin._discover"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
