# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RealSense camera type implementation.

Public exports:
  - :class:`~physicalai.capture.cameras.realsense.RealSenseCamera`
  - :func:`~physicalai.capture.cameras.realsense.discover_realsense`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_realsense_plugin import RealSenseCamera, discover_realsense

__all__ = ["RealSenseCamera", "discover_realsense"]


def __getattr__(name: str) -> object:
    if name in __all__:
        return getattr(load_camera_plugin("physicalai_realsense_plugin", "realsense"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
