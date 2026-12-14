# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible Basler driver module forwarded to the plugin."""

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_basler_plugin import BaslerCamera

__all__ = ["BaslerCamera"]


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_basler_plugin._camera", "basler"), name)
