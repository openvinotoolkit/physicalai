# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""IP camera type implementation.

Public exports:
  - :class:`~physicalai.capture.cameras.ip.IPCamera`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_ip_camera_plugin import IPCamera

__all__ = ["IPCamera"]


def __getattr__(name: str) -> object:
    if name in __all__:
        return getattr(load_camera_plugin("physicalai_ip_camera_plugin", "ip"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
