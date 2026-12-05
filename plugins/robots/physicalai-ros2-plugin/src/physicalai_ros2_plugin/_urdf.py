# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Locate the plugin's reserved robot asset directory."""

from __future__ import annotations

from pathlib import Path


def get_urdf_path() -> Path:
    """Return the placeholder asset directory (no robot-specific model bundled)."""
    package_dir = Path(__file__).resolve().parent
    bundled = package_dir / "urdf"
    return bundled if bundled.is_dir() else package_dir.parent.parent / "urdf"
