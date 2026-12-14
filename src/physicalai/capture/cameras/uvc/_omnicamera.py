# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible OmniCamera module forwarded to the UVC plugin."""

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_uvc_plugin._omnicamera import OmniCamera  # noqa: PLC2701 - shim preserves this private backend API.

__all__ = ["OmniCamera"]


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_uvc_plugin._omnicamera", "uvc"), name)
