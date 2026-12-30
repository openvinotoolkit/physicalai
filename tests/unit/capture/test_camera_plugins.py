# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Public capture exports resolve to the same objects as their camera plugins."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock

import pytest

from physicalai.capture import Camera
from physicalai.config._export import resolve_public_class_path

BACKENDS = [
    ("physicalai_basler_plugin", "BaslerCamera"),
    ("physicalai_ip_camera_plugin", "IPCamera"),
    ("physicalai_realsense_plugin", "RealSenseCamera"),
    ("physicalai_uvc_plugin", "UVCCamera"),
]


@pytest.mark.parametrize(("package", "class_name"), BACKENDS)
def test_capture_exports_resolve_to_plugin_class(
    monkeypatch: pytest.MonkeyPatch, package: str, class_name: str
) -> None:
    # Importing a driver must not require actual camera hardware or native SDKs.
    for sdk in ("pyrealsense2", "pypylon", "pypylon.pylon", "pypylon.genicam"):
        monkeypatch.setitem(sys.modules, sdk, MagicMock())
    monkeypatch.delitem(sys.modules, f"{package}._camera", raising=False)
    driver = getattr(importlib.import_module(package), class_name)

    assert issubclass(driver, Camera)
    assert driver.__module__ == f"{package}._camera"
    assert getattr(importlib.import_module("physicalai.capture"), class_name) is driver
    assert resolve_public_class_path(driver) == f"physicalai.capture.{class_name}"
