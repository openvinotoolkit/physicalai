# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004

"""OmniCamera: opening a USB camera moved off its saved port."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any
from unittest import mock

import pytest

from physicalai.capture.errors import CaptureError
from tests.unit.capture.test_omnicamera import _fake_resolve_camera_for_device_meta_json, omnicamera_cls

if TYPE_CHECKING:
    import pathlib

__all__ = ["omnicamera_cls"]

_USB_G = "pci0000:00/0000:00:0d.0/usb2/2-1/2-1.1"
_USB_O = "pci0000:00/0000:00:0d.0/usb2/2-1/2-1.4/2-1.4.2"
_SAVED_G = {
    "bus": "usb-0000:00:0d.0-2.1",
    "index": 12,
    "interface": "1.4",
    "sensor": "",
    "serial": "CV2T66100093",
    "stream": 0,
}
_SAVED_O = {
    "bus": "usb-0000:00:14.0-1",
    "index": 16,
    "interface": "1.4",
    "sensor": "",
    "serial": "CV2T661000T1",
    "stream": 0,
}
_STREAMS = [(i, s) for i, n in (("1.0", 6), ("1.4", 2), ("1.6", 2)) for s in range(n)]


def _install(
    omnicamera_cls: tuple[Any, mock.MagicMock], mp: pytest.MonkeyPatch, root: pathlib.Path, **cfg: object
) -> tuple[Any, mock.MagicMock, pathlib.Path, dict[int, dict[str, Any]]]:
    camera_cls, omni = omnicamera_cls
    v4l2 = root / "class/video4linux"
    for d in (root / "bus/usb", root / "bus/pci", v4l2):
        d.mkdir(parents=True)
    o_ser, o_usb = str(cfg.get("o_ser", "CV2T661000T1")), str(cfg.get("o_usb", _USB_O))
    for path, serial in ((_USB_G, str(cfg.get("g_sys_ser", "CV2T66100093"))), (o_usb, o_ser)):
        dev = root / "devices" / path
        dev.mkdir(parents=True)
        for k, v in (("idVendor", "2bc5"), ("idProduct", "0840"), ("serial", serial)):
            (dev / k).write_text(f"{v}\n")
        (dev / "subsystem").symlink_to(root / "bus/usb")
    cams = (
        (32, _USB_G, str(cfg.get("g_bus", "usb-0000:00:0d.0-1.1")), "CV2T66100093"),
        (42, o_usb, str(cfg.get("o_bus", "usb-0000:00:0d.0-1.4.2")), o_ser),
    )
    nodes = [(12, {"index": 12, "serial": "", "bus": "PCI:0000:00:05.0", "sensor": ""}, "pci0000:00/0000:00:05.0", 0)]
    for start, usb, bus, ser in cams:
        dev_name = usb.rsplit("/", 1)[-1]
        nodes.extend(
            (start + o, {"index": start + o, "serial": ser, "bus": bus, "sensor": ""}, f"{usb}/{dev_name}:{i}", s)
            for o, (i, s) in enumerate(_STREAMS)
        )
    infos, meta_by_idx = [], {}
    for idx, meta, dev_rel, stream in nodes:
        if idx == 48 and (blank := cfg.get("blank")):
            meta[str(blank)] = ""
        meta_by_idx[idx] = meta
        info = mock.MagicMock(index=idx, description=f"/dev/video{idx}", device_meta_json=dict(meta))
        info.name = "Orbbec Gemini 305" if meta["serial"] else "Intel IPU7"
        info.can_open.return_value = cfg.get("usable") is None or idx in cfg["usable"]  # type: ignore[operator]
        infos.append(info)
        parent = root / "devices" / dev_rel
        if not parent.exists():
            parent.mkdir(parents=True)
            is_usb = ":" in parent.name and "-" in parent.name
            if is_usb:
                (parent / "bInterfaceNumber").write_text("04\n")
            (parent / "subsystem").symlink_to(root / "bus" / ("usb" if is_usb else "pci"))
        real = parent / "video4linux" / f"video{idx}"
        real.mkdir(parents=True)
        (real / "device").symlink_to(parent)
        (real / "index").write_text(f"{stream}\n")
        (v4l2 / f"video{idx}").symlink_to(real)
    omni.query.side_effect = lambda only_usable=True: [i for i in infos if not only_usable or i.can_open()]
    omni.resolve_camera_for_device_meta_json.side_effect = lambda m: _fake_resolve_camera_for_device_meta_json(omni, m)
    mp.setattr(sys.modules[camera_cls.__module__], "_SYSFS_V4L2", v4l2)
    mp.setattr(sys, "platform", str(cfg.get("platform", "linux")))
    return camera_cls, omni, v4l2, meta_by_idx


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        (_SAVED_G, 38),
        ({**_SAVED_G, "index": 32}, 38),
        (_SAVED_O, 48),
        (None, 38),
    ],
    ids=["g", "g-index-reused-by-other-stream", "o", "same"],
)
def test_moved_camera_opens_its_saved_stream(
    omnicamera_cls: tuple[Any, mock.MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    identity: dict[str, Any] | None,
    expected: int,
) -> None:
    camera_cls, omni, _, meta = _install(omnicamera_cls, monkeypatch, tmp_path / "sys")
    target = {**meta[38], "interface": "1.4", "stream": 0} if identity is None else identity
    cam = camera_cls(device_id=target)
    cam.connect()
    assert cam.is_connected
    assert omni.Camera.call_args.args[0].index == expected
    camera_cls.query_formats(target)
    assert omni.Camera.call_args.args[0].index == expected


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({"o_ser": "CV2T66100093"}, "2 cameras report serial"),
        (
            {"o_bus": _SAVED_G["bus"], "o_usb": "pci0000:00/0000:00:0d.0/usb2/2-2/2-2.1"},
            "a camera is on its saved port",
        ),
        ({"g_sys_ser": "CV2T6610BEEF"}, "cannot be classified"),
        ({"g_bus": "usb-0000:00:14.0-9"}, "cannot be classified"),
        ({"blank": "serial"}, "cannot be classified"),
        ({"blank": "bus"}, "cannot be classified"),
        ({"unlink": "index"}, "cannot be classified"),
        ({"unlink": "bInterfaceNumber"}, "cannot be classified"),
        ({"unlink": "serial"}, "cannot be classified"),
        ({"unlink": "class"}, "do not list the same video nodes"),
        ({"drop_stream": True}, "does not name a serial, interface and stream"),
        ({"usable": {48}}, "/dev/video38 cannot be opened"),
        ({"platform": "darwin"}, "shared by more than one connected device"),
    ],
)
def test_moved_camera_refusals(
    omnicamera_cls: tuple[Any, mock.MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    opts: dict[str, Any],
    match: str,
) -> None:
    camera_cls, omni, v4l2, _ = _install(omnicamera_cls, monkeypatch, tmp_path / "sys", **opts)
    node = v4l2 / "video48"
    real = node.resolve()
    if unlink := opts.get("unlink"):
        {
            "index": real / "index",
            "bInterfaceNumber": real.parent.parent / "bInterfaceNumber",
            "serial": real.parent.parent.parent / "serial",
            "class": node,
        }[unlink].unlink()
    identity = {k: v for k, v in _SAVED_G.items() if not opts.get("drop_stream") or k not in {"interface", "stream"}}
    cam = camera_cls(device_id=identity)
    with pytest.raises(CaptureError, match=match):
        cam.connect()
    assert not cam.is_connected
    omni.Camera.assert_not_called()


def test_moved_camera_refuses_same_index_different_bus_between_snapshots(
    omnicamera_cls: tuple[Any, mock.MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    camera_cls, omni, _, _ = _install(omnicamera_cls, monkeypatch, tmp_path / "sys")
    module = sys.modules[camera_cls.__module__]
    first = mock.MagicMock(index=38, device_meta_json={"serial": "CV2T66100093", "bus": "usb-0000:00:0d.0-1.1"})
    second = mock.MagicMock(index=38, device_meta_json={"serial": "CV2T66100093", "bus": "usb-0000:00:0d.0-1.9"})
    monkeypatch.setattr(module, "_snapshot_target", mock.Mock(side_effect=[(first, ""), (second, "")]))

    cam = camera_cls(device_id=_SAVED_G)
    with pytest.raises(CaptureError, match="the cameras changed while it was being opened"):
        cam.connect()
    assert not cam.is_connected
    omni.Camera.assert_not_called()


def test_discover_adds_interface_and_stream(
    omnicamera_cls: tuple[Any, mock.MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    camera_cls, _, v4l2, meta = _install(omnicamera_cls, monkeypatch, tmp_path / "sys")
    devices = {d.index: d for d in camera_cls.discover()}
    for idx in (32, 42):
        assert devices[idx].hardware_payload == {**meta[idx], "interface": "1.0", "stream": 0}
        assert devices[idx].device_id == meta[idx]["serial"]
    assert devices[12].hardware_payload == meta[12]
    ((v4l2 / "video32").resolve() / "index").unlink()
    assert {d.index: d.hardware_payload for d in camera_cls.discover()}[32] == meta[32]
    monkeypatch.setattr(sys, "platform", "darwin")
    assert all(d.hardware_payload == meta[d.index] for d in camera_cls.discover())
