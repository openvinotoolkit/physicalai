# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Helpers for loading optional first-party camera plugins."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

CAMERA_EXPORTS: dict[str, tuple[str, str]] = {
    "BaslerCamera": ("physicalai_basler_plugin", "basler"),
    "IPCamera": ("physicalai_ip_camera_plugin", "ip"),
    "RealSenseCamera": ("physicalai_realsense_plugin", "realsense"),
    "UVCCamera": ("physicalai_uvc_plugin", "uvc"),
}

_PLUGIN_PACKAGES = frozenset({pkg for pkg, _ in CAMERA_EXPORTS.values()})


def load_camera_plugin(module_name: str, extra_name: str) -> ModuleType:
    """Import an approved optional camera plugin with installation guidance.

    Args:
        module_name: Import path for an approved camera plugin or one of its modules.
        extra_name: Root package extra that installs the plugin.

    Returns:
        The imported plugin module.

    Raises:
        ValueError: If the plugin module is not approved.
        ModuleNotFoundError: If the requested plugin is not installed.
    """
    package_name, _, _ = module_name.partition(".")
    if package_name not in _PLUGIN_PACKAGES:
        msg = f"Unsupported camera plugin module: {module_name!r}"
        raise ValueError(msg)
    try:
        # module_name is constrained to an approved first-party package above.
        # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import
        return import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name is None or error.name not in {package_name, module_name}:
            raise
        msg = f"{module_name} is required for this camera. Install it with: pip install 'physicalai[{extra_name}]'"
        raise ModuleNotFoundError(msg, name=module_name) from error
