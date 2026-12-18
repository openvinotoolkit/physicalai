# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""UVC camera type implementation.

Public exports:
  - :class:`~physicalai.capture.cameras.uvc.UVCCamera`
  - :func:`~physicalai.capture.cameras.uvc.discover_uvc`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_uvc_plugin import CameraSetting, UVCCamera, discover_uvc

__all__ = ["CameraSetting", "UVCCamera", "discover_uvc"]


def __getattr__(name: str) -> object:
    if name in __all__:
        return getattr(load_camera_plugin("physicalai_uvc_plugin", "uvc"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
