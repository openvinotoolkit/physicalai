# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Basler camera driver and Physical AI Studio catalog integration."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._camera import BaslerCamera
    from ._discover import discover_basler
    from .studio_catalog import BaslerCameraPayload, BaslerCameraProbe

__all__ = ["BaslerCamera", "BaslerCameraPayload", "BaslerCameraProbe", "discover_basler"]


def __getattr__(name: str) -> object:
    """Load camera drivers and catalog types only when requested.

    Returns:
        The requested camera class, discovery function, or catalog type.

    Raises:
        AttributeError: If the name is not exported by this package.
    """
    if name == "BaslerCamera":
        return getattr(import_module("physicalai_basler_plugin._camera"), name)
    if name == "discover_basler":
        return getattr(import_module("physicalai_basler_plugin._discover"), name)
    if name in {"BaslerCameraPayload", "BaslerCameraProbe"}:
        return getattr(import_module("physicalai_basler_plugin.studio_catalog"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
