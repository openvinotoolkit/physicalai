# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible IP driver module forwarded to the plugin."""

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_ip_camera_plugin import IPCamera

__all__ = ["IPCamera"]


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_ip_camera_plugin._camera", "ip"), name)
