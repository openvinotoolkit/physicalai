# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""URDF path utility for bundled OpenArm visualization assets."""

from __future__ import annotations

# importlib.resources is safe here because this package requires Python >=3.12.
import importlib.resources as ir  # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def get_urdf_path() -> Path:
    """Return the directory containing the bundled OpenArm URDF assets.

    Installed, they are inside the package (``physicalai_openarm_plugin/urdf``); in a source checkout,
    next to ``src``.
    """
    with ir.as_file(ir.files("physicalai_openarm_plugin")) as package_path:
        candidates = (package_path / "urdf", package_path.parent.parent / "urdf")
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[1]
