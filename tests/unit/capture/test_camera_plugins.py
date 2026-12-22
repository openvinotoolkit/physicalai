# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Legacy camera imports resolve to the same objects as their plugins."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock

import pytest

from physicalai.capture import Camera
from physicalai.config._export import resolve_public_class_path

BACKENDS = [
    ("basler", "physicalai_basler_plugin", "BaslerCamera"),
    ("ip", "physicalai_ip_camera_plugin", "IPCamera"),
    ("realsense", "physicalai_realsense_plugin", "RealSenseCamera"),
    ("uvc", "physicalai_uvc_plugin", "UVCCamera"),
]


@pytest.mark.parametrize(("backend", "package", "class_name"), BACKENDS)
def test_legacy_paths_resolve_to_plugin_class(
    monkeypatch: pytest.MonkeyPatch, backend: str, package: str, class_name: str
) -> None:
    # Importing a driver must not require actual camera hardware or native SDKs.
    for sdk in ("pyrealsense2", "pypylon", "pypylon.pylon", "pypylon.genicam"):
        monkeypatch.setitem(sys.modules, sdk, MagicMock())
    monkeypatch.delitem(sys.modules, f"{package}._camera", raising=False)
    driver = getattr(importlib.import_module(package), class_name)

    assert issubclass(driver, Camera)
    assert driver.__module__ == f"{package}._camera"
    assert getattr(importlib.import_module("physicalai.capture"), class_name) is driver
    assert getattr(importlib.import_module(f"physicalai.capture.cameras.{backend}"), class_name) is driver
    assert getattr(importlib.import_module(f"physicalai.capture.cameras.{backend}._camera"), class_name) is driver
    assert resolve_public_class_path(driver) == f"physicalai.capture.{class_name}"


@pytest.mark.parametrize(
    ("legacy", "target", "symbol"),
    [
        ("uvc._camera_setting", "physicalai_uvc_plugin._camera_setting", "CameraSetting"),
        ("uvc._omnicamera", "physicalai_uvc_plugin._omnicamera", "OmniCamera"),
        ("uvc.v4l2", "physicalai_uvc_plugin.v4l2", "V4L2Camera"),
        ("uvc.v4l2._camera", "physicalai_uvc_plugin.v4l2._camera", "V4L2Camera"),
        ("uvc.v4l2._controls", "physicalai_uvc_plugin.v4l2._controls", "V4L2CameraControls"),
        ("uvc.v4l2._ioctl", "physicalai_uvc_plugin.v4l2._ioctl", "VIDIOC_QUERYCAP"),
        ("uvc.v4l2._discover", "physicalai_uvc_plugin.v4l2._discover", "discover_v4l2"),
        ("uvc._discover", "physicalai_uvc_plugin._discover", "discover_uvc"),
        ("basler._discover", "physicalai_basler_plugin._discover", "discover_basler"),
        ("realsense._discover", "physicalai_realsense_plugin._discover", "discover_realsense"),
    ],
)
def test_legacy_helper_paths_forward_to_plugin(
    monkeypatch: pytest.MonkeyPatch, legacy: str, target: str, symbol: str
) -> None:
    monkeypatch.setitem(sys.modules, "pynokhwa", MagicMock())
    monkeypatch.delitem(sys.modules, "physicalai_uvc_plugin._omnicamera", raising=False)
    expected = getattr(importlib.import_module(target), symbol)
    assert getattr(importlib.import_module(f"physicalai.capture.cameras.{legacy}"), symbol) is expected
