# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Basler camera type implementation.

Public exports:
  - :class:`~physicalai.capture.cameras.basler.BaslerCamera`
  - :func:`~physicalai.capture.cameras.basler.discover_basler`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_basler_plugin import BaslerCamera, discover_basler

__all__ = ["BaslerCamera", "discover_basler"]


def __getattr__(name: str) -> object:
    if name in __all__:
        return getattr(load_camera_plugin("physicalai_basler_plugin", "basler"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
