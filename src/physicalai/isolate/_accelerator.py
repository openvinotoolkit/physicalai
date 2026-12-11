# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Accelerator profile canonicalization and hardware auto-detection.

Uses only the Python standard library and optional GPU probe commands
(``xpu-smi``, ``nvidia-smi``). Never imports ``torch`` eagerly.
"""

from __future__ import annotations

import re
import shutil
import subprocess  # noqa: S404  # nosec B404  # ruff: ignore[noqa-comments] - GPU probes use fixed argv lists with shell disabled.
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# One CUDA profile; environments map it to their own CUDA extra (for example cu128 or cu132).
_ACCELERATOR_ALIASES: dict[str, str] = {
    "cpu": "cpu",
    "cuda": "cuda",
    "cu128": "cuda",
    "cu132": "cuda",
    "xpu": "xpu",
}
_PCI_DISPLAY_CLASS = 0x03
_PCI_VENDOR_INTEL = "0x8086"
_PCI_VENDOR_NVIDIA = "0x10de"


def canonical_accelerator(accelerator: str) -> str:
    """Normalize an accelerator name or CUDA alias to ``cpu``, ``cuda``, or ``xpu``.

    Args:
        accelerator: Requested accelerator profile or alias (such as ``cu128`` or ``cu132``).

    Returns:
        Canonical accelerator name.

    Raises:
        ValueError: If *accelerator* is not a recognized accelerator profile.
    """
    try:
        return _ACCELERATOR_ALIASES[accelerator.strip().lower()]
    except KeyError:
        supported = ", ".join((*_ACCELERATOR_ALIASES, "auto"))
        msg = f"Unsupported accelerator {accelerator!r}; choose one of {supported}."
        raise ValueError(msg) from None


def resolve_accelerator(accelerator: str = "auto", *, allowed: Sequence[str] | None = None) -> str:
    """Resolve ``auto`` or a profile name to one supported canonical accelerator.

    Automatic selection checks an already-imported ``torch`` runtime (if present) and
    physical GPU hardware via PCI sysfs and ``xpu-smi`` / ``nvidia-smi``, so a CPU-only
    host interpreter does not hide an available GPU.

    Args:
        accelerator: ``auto`` or an explicit accelerator profile name.
        allowed: Optional sequence of supported profiles to constrain the result.

    Returns:
        Canonical accelerator profile: ``cpu``, ``cuda``, or ``xpu``.

    Raises:
        ValueError: If the requested profile is unknown, unsupported, or conflicts with
            detected GPU hardware.
    """
    normalized_allowed = None if allowed is None else {canonical_accelerator(value) for value in allowed}
    if accelerator.strip().lower() == "auto":
        return _automatic_accelerator(normalized_allowed)

    selected = canonical_accelerator(accelerator)
    if normalized_allowed is not None and selected not in normalized_allowed:
        msg = f"Accelerator {accelerator!r} is not supported by this environment."
        raise ValueError(msg)
    return selected


def _automatic_accelerator(allowed: set[str] | None) -> str:
    if allowed is not None and len(allowed) == 1:
        # A single-profile environment (for example, a CUDA-only upstream lock) has nothing to choose.
        return next(iter(allowed))
    runtime = _torch_accelerators()
    candidates = [device for device in ("xpu", "cuda") if runtime.get(device, False)]
    if not candidates or (allowed is not None and not any(device in allowed for device in candidates)):
        hardware = _hardware_accelerators()
        hardware_candidates = (
            [device for device in ("xpu", "cuda") if device in hardware]
            if isinstance(hardware, (set, frozenset))
            else list(hardware)
        )
        for device in hardware_candidates:
            if device not in candidates:
                candidates.append(device)
    if allowed is None:
        return candidates[0] if candidates else "cpu"
    for candidate in candidates:
        if candidate in allowed:
            return candidate
    if candidates:
        detected = ", ".join("XPU" if candidate == "xpu" else "CUDA" for candidate in candidates)
        supported = ", ".join(sorted(allowed))
        msg = f"Detected {detected} hardware, but this environment supports only {supported}."
        raise ValueError(msg)
    for fallback in ("cpu", "xpu", "cuda"):
        if fallback in allowed:
            return fallback
    msg = "The environment does not declare a supported accelerator profile."
    raise ValueError(msg)


def _torch_accelerators() -> dict[str, bool]:
    # Never import torch eagerly; inspect it only if the host has already loaded it.
    torch = sys.modules.get("torch")
    if torch is None:
        return {"xpu": False, "cuda": False}

    def available(name: str) -> bool:
        try:
            backend = getattr(torch, name, None)
            is_available = getattr(backend, "is_available", None)
            return bool(backend is not None and callable(is_available) and is_available())
        except (AttributeError, OSError, RuntimeError, TypeError):
            return False

    return {"xpu": available("xpu"), "cuda": available("cuda")}


def _smi_gpu_hardware() -> set[str]:
    detected: set[str] = set()
    if _command_reports_gpu("xpu-smi", ("discovery",), r"\bGPU\s*#?\s*\d+\b"):
        detected.add("xpu")
    if _command_reports_gpu("nvidia-smi", ("-L",), r"\bGPU\s+\d+\s*:"):
        detected.add("cuda")
    return detected


def _hardware_accelerators(devices: Path = Path("/sys/bus/pci/devices")) -> tuple[str, ...]:
    """Return detected hardware accelerators in preference order.

    Verified compute drivers (``xpu-smi``, ``nvidia-smi``) take precedence over
    bare PCI display enumeration so an Intel CPU's integrated display adapter
    does not shadow a discrete NVIDIA GPU. When neither CLI tool is installed,
    PCI display devices are used as a fallback (preferring discrete NVIDIA over
    unverified Intel display adapters when both are present).

    Returns:
        Canonical accelerator names ordered by preference.
    """
    verified = _smi_gpu_hardware()
    if verified:
        return tuple(device for device in ("xpu", "cuda") if device in verified)
    pci = _pci_gpu_hardware(devices)
    return tuple(device for device in ("cuda", "xpu") if device in pci)


def _pci_gpu_hardware(devices: Path) -> set[str]:
    detected: set[str] = set()
    if not devices.is_dir():
        return detected
    try:
        entries = tuple(devices.iterdir())
    except OSError:
        return detected
    for device in entries:
        try:
            vendor = (device / "vendor").read_text(encoding="ascii").strip().lower()
            class_code = int((device / "class").read_text(encoding="ascii").strip(), 16)
        except (OSError, ValueError):
            continue
        if class_code >> 16 != _PCI_DISPLAY_CLASS:
            continue
        if vendor == _PCI_VENDOR_INTEL:
            detected.add("xpu")
        elif vendor == _PCI_VENDOR_NVIDIA:
            detected.add("cuda")
    return detected


def _command_reports_gpu(command: str, arguments: tuple[str, ...], pattern: str) -> bool:
    executable = shutil.which(command)
    if executable is None:
        return False
    try:
        result = subprocess.run(  # noqa: S603  # nosec B603  # ruff: ignore[noqa-comments] - fixed probe argv, no shell.
            [executable, *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and re.search(pattern, result.stdout + result.stderr, re.IGNORECASE) is not None


__all__ = ["canonical_accelerator", "resolve_accelerator"]
