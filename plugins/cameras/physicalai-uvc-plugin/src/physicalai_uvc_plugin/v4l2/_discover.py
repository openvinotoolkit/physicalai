# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: DOC201, PLR0914

"""V4L2 device enumeration via sysfs and QUERYCAP ioctl.

Scans ``/sys/class/video4linux/`` for ``video*`` entries, opens each
``/dev/videoN`` device, and queries capabilities via ``VIDIOC_QUERYCAP``.
Only devices whose **per-node** ``device_caps`` advertise video capture
are included — this correctly filters out UVC metadata nodes that share
the same physical device.
"""

from __future__ import annotations

import os
import pathlib

from physicalai.capture.discovery import DeviceInfo
from physicalai.capture.errors import CaptureError

from ._ioctl import (
    V4L2_CAP_DEVICE_CAPS,
    V4L2_CAP_VIDEO_CAPTURE,
    VIDIOC_QUERYCAP,
    v4l2_capability,
    xioctl,
)

__all__ = ["discover_v4l2", "find_v4l2_device"]

_SYSFS_V4L2 = pathlib.Path("/sys/class/video4linux")
_V4L_BY_ID = pathlib.Path("/dev/v4l/by-id")
_V4L_BY_PATH = pathlib.Path("/dev/v4l/by-path")


def _read_sysfs_attr(entry: pathlib.Path, attr: str) -> str:
    """Read a single-line sysfs attribute, returning '' on any error."""
    try:
        return (entry / attr).read_text().strip()
    except (FileNotFoundError, OSError, PermissionError):
        return ""


def _find_usb_parent(entry: pathlib.Path) -> pathlib.Path | None:
    """Walk up the sysfs device tree to find the USB device directory.

    The USB device directory contains ``idVendor``, ``idProduct``, and
    optionally ``serial``, ``manufacturer``, ``product``.
    """
    device_link = entry / "device"
    if not device_link.exists():
        return None
    try:
        real = device_link.resolve()
    except OSError:
        return None
    # Walk up from the interface dir (e.g. 1-6.2:1.0) to USB device (e.g. 1-6.2)
    for parent in [real, *list(real.parents)]:
        if (parent / "idVendor").exists():
            return parent
    return None


def _find_symlink(symlink_dir: pathlib.Path, dev_path: str) -> str:
    """Find the symlink in *symlink_dir* that resolves to *dev_path*."""
    if not symlink_dir.is_dir():
        return ""
    try:
        for link in symlink_dir.iterdir():
            try:
                if link.resolve() == pathlib.Path(dev_path).resolve():
                    return link.name
            except OSError:
                continue
    except OSError:
        pass
    return ""


def discover_v4l2() -> list[DeviceInfo]:
    """Enumerate V4L2 capture devices via sysfs and QUERYCAP.

    Uses ``device_caps`` (per-node capabilities) to filter out metadata
    and non-capture nodes.  Enriches results with USB metadata from
    sysfs and stable ``by-id`` / ``by-path`` symlinks.

    Returns:
        Sorted list of :class:`~physicalai.capture.discovery.DeviceInfo`
        for every accessible V4L2 video capture device.
    """
    if not _SYSFS_V4L2.exists():
        return []

    try:
        entries = sorted(_SYSFS_V4L2.iterdir())
    except FileNotFoundError:
        return []

    devices: list[DeviceInfo] = []

    for entry in entries:
        if not entry.name.startswith("video"):
            continue

        device_path = f"/dev/{entry.name}"
        suffix = entry.name.removeprefix("video")
        video_index = int(suffix) if suffix.isdecimal() else -1

        sysfs_name = _read_sysfs_attr(entry, "name")

        fd = -1
        try:
            fd = os.open(device_path, os.O_RDWR | os.O_NONBLOCK)
            cap = v4l2_capability()
            xioctl(fd, VIDIOC_QUERYCAP, cap)

            # Use per-node device_caps when available (kernel >= 3.4),
            # falling back to union capabilities for ancient kernels.
            effective_caps = cap.device_caps if cap.capabilities & V4L2_CAP_DEVICE_CAPS else cap.capabilities

            if not (effective_caps & V4L2_CAP_VIDEO_CAPTURE):
                continue

            card_name = cap.card.decode().rstrip("\x00") or sysfs_name
            bus_info = cap.bus_info.decode().rstrip("\x00")
            driver_name = cap.driver.decode().rstrip("\x00")

            # Enrich from USB sysfs tree
            vid = ""
            pid = ""
            serial = ""
            manufacturer = ""
            product = ""
            usb_parent = _find_usb_parent(entry)
            if usb_parent is not None:
                vid = _read_sysfs_attr(usb_parent, "idVendor")
                pid = _read_sysfs_attr(usb_parent, "idProduct")
                serial = _read_sysfs_attr(usb_parent, "serial")
                manufacturer = _read_sysfs_attr(usb_parent, "manufacturer")
                product = _read_sysfs_attr(usb_parent, "product")

            # Stable symlinks
            by_id = _find_symlink(_V4L_BY_ID, device_path)
            by_path = _find_symlink(_V4L_BY_PATH, device_path)

            devices.append(
                DeviceInfo(
                    device_id=device_path,
                    index=video_index,
                    name=card_name,
                    driver="v4l2",
                    hardware_payload={
                        k: v
                        for k, v in {"serial": serial, "bus": bus_info, "index": video_index}.items()
                        if v not in {None, ""}
                    }
                    or None,
                    manufacturer=manufacturer,
                    model=product or card_name,
                    metadata={
                        "device_caps": effective_caps,
                        "capabilities": cap.capabilities,
                        "bus_info": bus_info,
                        "kernel_driver": driver_name,
                        "product": product,
                        "vid": vid,
                        "pid": pid,
                        "serial": serial,
                        "by_id": by_id,
                        "by_path": by_path,
                    },
                ),
            )
        except PermissionError:
            continue
        except OSError:
            continue
        finally:
            if fd >= 0:
                os.close(fd)

    return devices


def _identity_fields(device: DeviceInfo) -> dict[str, str]:
    """Return every identity value a discovered device reports, as strings."""
    meta = device.metadata or {}
    fields = {
        "serial": meta.get("serial"),
        "bus": meta.get("bus_info"),
        "index": device.index,
        "by_id": meta.get("by_id"),
        "by_path": meta.get("by_path"),
        "name": device.name,
        "vid": meta.get("vid"),
        "pid": meta.get("pid"),
        "product": meta.get("product"),
        **(device.hardware_payload or {}),
    }
    return {key: str(value) for key, value in fields.items() if value is not None and str(value)}


def _link_name(value: str) -> str:
    """Return the link name of a full ``/dev/v4l/by-id`` or ``by-path`` path, as discovery reports it."""
    path = pathlib.Path(value)
    return path.name if path.parent in {_V4L_BY_ID, _V4L_BY_PATH} else value


def find_v4l2_device(identity: str | dict[str, str | int]) -> str:
    """Find the ``/dev/videoN`` capture node of the camera an identity names.

    A string matches a camera that reports it as any identity value (serial,
    bus, by-id or by-path link, name, ...), like the OmniCamera backend does.
    A dict matches a camera that reports every given key with that value,
    for example the ``hardware_payload`` returned by :func:`discover_v4l2`.
    A dict's ``index`` only counts when it is the only key, because it changes
    when the camera is replugged while ``serial`` and ``bus`` do not.
    By-id and by-path links match by name or by their full ``/dev/v4l/...`` path.

    Returns:
        The device path of the single matching camera.

    Raises:
        CaptureError: If no camera or more than one camera matches.
    """
    matches = []
    for device in discover_v4l2():
        fields = _identity_fields(device)
        if isinstance(identity, dict):
            durable = {key: value for key, value in identity.items() if key != "index"} or identity
            found = bool(durable) and all(fields.get(key) == _link_name(str(value)) for key, value in durable.items())
        else:
            found = _link_name(identity) in fields.values()
        if found:
            matches.append(device.device_id)

    if len(matches) > 1:
        msg = (
            f"Camera identity {identity!r} is shared by more than one V4L2 device {matches}, "
            "so it cannot select a specific camera. Use a more specific identity or a device path."
        )
        raise CaptureError(msg)
    if not matches:
        msg = f"No V4L2 camera found matching {identity!r}"
        raise CaptureError(msg)
    return matches[0]
