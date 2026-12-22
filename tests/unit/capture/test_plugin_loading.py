# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Optional camera loading preserves Runtime's dependency boundary."""

import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from physicalai.capture import plugins


def test_capture_import_does_not_load_plugins_or_sdks() -> None:
    script = """
import importlib
import importlib.abc
import sys

class BlockOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('physicalai_') or fullname.split('.')[0] in {
            'pynokhwa', 'turbojpeg', 'pyrealsense2', 'pyorbbecsdk', 'pypylon', 'pyzed', 'cv2'
        }:
            raise AssertionError(f'Unexpected optional import: {fullname}')

sys.meta_path.insert(0, BlockOptionalImports())
import physicalai.capture
for backend in ('basler', 'ip', 'realsense', 'uvc', 'uvc.v4l2'):
    importlib.import_module(f'physicalai.capture.cameras.{backend}')
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_missing_plugin_has_installation_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    importer = MagicMock(side_effect=ModuleNotFoundError(name="physicalai_uvc_plugin"))
    monkeypatch.setattr(plugins, "import_module", importer)
    with pytest.raises(ModuleNotFoundError, match=r"physicalai\[uvc\]"):
        plugins.load_camera_plugin("physicalai_uvc_plugin._camera", "uvc")


def test_missing_vendor_sdk_error_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ModuleNotFoundError("No module named 'pyrealsense2'", name="pyrealsense2")
    monkeypatch.setattr(plugins, "import_module", MagicMock(side_effect=error))
    with pytest.raises(ModuleNotFoundError) as caught:
        plugins.load_camera_plugin("physicalai_realsense_plugin._camera", "realsense")
    assert caught.value is error


def test_unapproved_plugin_is_rejected_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    importer = MagicMock()
    monkeypatch.setattr(plugins, "import_module", importer)
    with pytest.raises(ValueError, match="Unsupported camera plugin"):
        plugins.load_camera_plugin("untrusted.camera", "uvc")
    importer.assert_not_called()
