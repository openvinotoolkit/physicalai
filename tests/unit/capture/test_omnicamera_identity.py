# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, SLF001

"""OmniCamera: opening a USB camera moved off its saved port."""

from __future__ import annotations

import copy
import sys
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

import pytest

from physicalai.capture.errors import CaptureError
from tests.unit.capture.test_omnicamera import _fake_resolve_camera_for_device_meta_json, omnicamera_cls

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    _Builder = Callable[..., "_Machine"]

__all__ = ["omnicamera_cls"]

_GRIPPER_USB = "/sys/devices/pci0000:00/0000:00:0d.0/usb2/2-1/2-1.1"
_OVERVIEW_USB = "/sys/devices/pci0000:00/0000:00:0d.0/usb2/2-1/2-1.4/2-1.4.2"
_GRIPPER_FIRST, _GRIPPER_NOW = 32, 38
_OVERVIEW_FIRST, _OVERVIEW_NOW = 42, 48

_SAVED: dict[str, dict[str, Any]] = {
    "gripper": {
        "bus": "usb-0000:00:0d.0-2.1",
        "index": 12,
        "interface": "1.4",
        "sensor": "",
        "serial": "CV2T66100093",
        "stream": 0,
    },
    "overview": {
        "bus": "usb-0000:00:14.0-1",
        "index": 16,
        "interface": "1.4",
        "sensor": "",
        "serial": "CV2T661000T1",
        "stream": 0,
    },
}


def _build_fixture() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Return two moved Orbbec Gemini 305 cameras (1.0/1.4/1.6) plus two IPU7 nodes."""
    usb_devices = {
        _GRIPPER_USB: {"idVendor": "2bc5", "idProduct": "0840", "serial": "CV2T66100093"},
        _OVERVIEW_USB: {"idVendor": "2bc5", "idProduct": "0840", "serial": "CV2T661000T1"},
    }
    nodes: list[dict[str, Any]] = [
        {
            "index": i,
            "name": f"Intel IPU7 ISYS Capture {i}",
            "device_meta_json": {"index": i, "serial": "", "bus": "PCI:0000:00:05.0", "sensor": ""},
            "sysfs": {"device": "/sys/devices/pci0000:00/0000:00:05.0", "index": i},
        }
        for i in (0, 12)
    ]
    cameras = [
        (_GRIPPER_FIRST, _GRIPPER_USB, "usb-0000:00:0d.0-1.1", "CV2T66100093"),
        (_OVERVIEW_FIRST, _OVERVIEW_USB, "usb-0000:00:0d.0-1.4.2", "CV2T661000T1"),
    ]
    for start, usb_path, bus, serial in cameras:
        idx, dev = start, usb_path.rsplit("/", 1)[-1]
        for iface, count in (("1.0", 6), ("1.4", 2), ("1.6", 2)):
            for stream in range(count):
                nodes.append({
                    "index": idx,
                    "name": "Orbbec Gemini 305: Orbbec Gemin",
                    "device_meta_json": {"index": idx, "serial": serial, "bus": bus, "sensor": ""},
                    "sysfs": {"device": f"{usb_path}/{dev}:{iface}", "index": stream},
                })
                idx += 1
    return nodes, usb_devices


_NODES, _USB_DEVICES = _build_fixture()
_GRIPPER_LEGACY = {k: v for k, v in _SAVED["gripper"].items() if k not in {"interface", "stream"}}


class _Machine(NamedTuple):
    camera_cls: Any
    omni_camera: mock.MagicMock
    module: Any
    sysfs: pathlib.Path

    def node(self, index: int) -> pathlib.Path:
        return self.sysfs / "class" / "video4linux" / f"video{index}"


def _install_sysfs(root: pathlib.Path, nodes: list[dict[str, Any]], usb_devices: dict[str, dict[str, str]]) -> None:
    def local(path: str) -> pathlib.Path:
        return root / path.removeprefix("/sys/")

    for bus in ("usb", "pci"):
        (root / "bus" / bus).mkdir(parents=True)
    for path, attrs in usb_devices.items():
        device = local(path)
        device.mkdir(parents=True)
        for attr, value in attrs.items():
            (device / attr).write_text(f"{value}\n")
        (device / "subsystem").symlink_to(root / "bus" / "usb")
    (root / "class" / "video4linux").mkdir(parents=True)
    for node in nodes:
        parent = local(node["sysfs"]["device"])
        if not parent.exists():
            parent.mkdir(parents=True)
            _, sep, interface = parent.name.partition(":")
            if sep and "-" in parent.name:
                (parent / "bInterfaceNumber").write_text(f"{int(interface.split('.')[1]):02x}\n")
            (parent / "subsystem").symlink_to(root / "bus" / ("usb" if sep and "-" in parent.name else "pci"))
        real = parent / "video4linux" / f"video{node['index']}"
        real.mkdir(parents=True)
        (real / "device").symlink_to(parent)
        (real / "index").write_text(f"{node['sysfs']['index']}\n")
        (root / "class" / "video4linux" / f"video{node['index']}").symlink_to(real)


@pytest.fixture
def cexd(
    omnicamera_cls: tuple[Any, mock.MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> _Builder:
    """Return a builder installing the two-Orbbec fixture and a temp sysfs onto the shared mock."""
    camera_cls, omni_camera = omnicamera_cls
    module = sys.modules[camera_cls.__module__]

    def build(
        nodes: list[dict[str, Any]] | None = None,
        usb_devices: dict[str, dict[str, str]] | None = None,
        usable: set[int] | None = None,
    ) -> _Machine:
        nodes = _NODES if nodes is None else nodes
        usb_devices = _USB_DEVICES if usb_devices is None else usb_devices
        infos = []
        for node in nodes:
            info = mock.MagicMock(
                index=node["index"],
                description=f"Video4Linux Device @ /dev/video{node['index']}",
                device_meta_json=dict(node["device_meta_json"]),
            )
            info.name = node["name"]
            info.can_open.return_value = usable is None or node["index"] in usable
            infos.append(info)
        omni_camera.query.side_effect = lambda only_usable=True: [i for i in infos if not only_usable or i.can_open()]
        omni_camera.resolve_camera_for_device_meta_json.side_effect = lambda meta: (
            _fake_resolve_camera_for_device_meta_json(omni_camera, meta)
        )
        sysfs = tmp_path / "sys"
        _install_sysfs(sysfs, nodes, usb_devices)
        monkeypatch.setattr(module, "_SYSFS_V4L2", sysfs / "class" / "video4linux")
        monkeypatch.setattr(sys, "platform", "linux")
        return _Machine(camera_cls, omni_camera, module, sysfs)

    return build


def _meta(index: int) -> dict[str, Any]:
    return copy.deepcopy(next(n for n in _NODES if n["index"] == index)["device_meta_json"])


def _connect(machine: _Machine, identity: dict[str, Any]) -> int:
    cam = machine.camera_cls(device_id=identity)
    cam.connect()
    assert cam.is_connected
    target = machine.omni_camera.Camera.call_args.args[0]
    return target if isinstance(target, int) else target.index


def _refused(machine: _Machine, identity: dict[str, Any], match: str | None = None) -> str:
    cam = machine.camera_cls(device_id=identity)
    with pytest.raises(CaptureError, match=match) as excinfo:
        cam.connect()
    assert not cam.is_connected
    machine.omni_camera.Camera.assert_not_called()
    return str(excinfo.value)


def _same_serial_twins() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    nodes, usb_devices = copy.deepcopy(_NODES), copy.deepcopy(_USB_DEVICES)
    for node in nodes:
        if node["device_meta_json"]["serial"] == "CV2T661000T1":
            node["device_meta_json"]["serial"] = "CV2T66100093"
    usb_devices[_OVERVIEW_USB]["serial"] = "CV2T66100093"
    return nodes, usb_devices


def _overview_on_gripper_port() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    saved_usb = "/sys/devices/pci0000:00/0000:00:0d.0/usb2/2-2/2-2.1"
    nodes, usb_devices = copy.deepcopy(_NODES), copy.deepcopy(_USB_DEVICES)
    for node in nodes:
        if node["device_meta_json"]["serial"] == "CV2T661000T1":
            node["device_meta_json"]["bus"] = _SAVED["gripper"]["bus"]
            node["sysfs"]["device"] = f"{saved_usb}/2-2.1:{node['sysfs']['device'].rsplit(':', 1)[1]}"
    usb_devices[saved_usb] = usb_devices.pop(_OVERVIEW_USB)
    return nodes, usb_devices


@pytest.mark.parametrize(("camera", "expected"), [("gripper", _GRIPPER_NOW), ("overview", _OVERVIEW_NOW)])
def test_camera_moved_to_another_port_opens_its_saved_stream(cexd: _Builder, camera: str, expected: int) -> None:
    assert _connect(cexd(), _SAVED[camera]) == expected


def test_moved_camera_formats_are_queried_on_its_saved_stream(cexd: _Builder) -> None:
    machine = cexd()
    machine.camera_cls.query_formats(_SAVED["gripper"])
    assert machine.omni_camera.Camera.call_args.args[0].index == _GRIPPER_NOW


@pytest.mark.parametrize(
    "field",
    [
        "nokhwa-serial",
        "nokhwa-bus",
        "class-link",
        "device-link",
        "subsystem",
        "bInterfaceNumber",
        "index",
        "usb-serial",
    ],
)
@pytest.mark.parametrize("index", [_GRIPPER_NOW, _OVERVIEW_NOW], ids=["target-camera", "other-camera"])
def test_unreadable_or_blank_field_refuses(cexd: _Builder, index: int, field: str) -> None:
    machine = cexd()
    if field in {"nokhwa-serial", "nokhwa-bus"}:
        info = next(i for i in machine.omni_camera.query(only_usable=False) if i.index == index)
        info.device_meta_json[field.removeprefix("nokhwa-")] = ""
    else:
        real = machine.node(index).resolve()
        iface = real.parent.parent
        {
            "class-link": machine.node(index),
            "device-link": real / "device",
            "subsystem": iface / "subsystem",
            "bInterfaceNumber": iface / "bInterfaceNumber",
            "index": real / "index",
            "usb-serial": iface.parent / "serial",
        }[field].unlink()
    _refused(machine, _SAVED["gripper"])


def test_moved_camera_without_stream_keys_refuses(cexd: _Builder) -> None:
    _refused(cexd(), _GRIPPER_LEGACY, "does not name a serial, interface and stream")


def test_moved_cameras_stream_not_usable_refuses(cexd: _Builder) -> None:
    _refused(cexd(usable={_OVERVIEW_NOW}), _SAVED["gripper"], f"/dev/video{_GRIPPER_NOW} cannot be opened")


def test_two_cameras_with_saved_serial_refuses(cexd: _Builder) -> None:
    _refused(cexd(*_same_serial_twins()), _SAVED["gripper"], "2 cameras report serial")


def test_sysfs_serial_disagreeing_with_nokhwa_refuses(cexd: _Builder) -> None:
    usb_devices = copy.deepcopy(_USB_DEVICES)
    usb_devices[_GRIPPER_USB]["serial"] = "CV2T6610BEEF"
    _refused(cexd(usb_devices=usb_devices), _SAVED["gripper"], "cannot be classified")


def test_nokhwa_bus_disagreeing_with_sysfs_refuses(cexd: _Builder) -> None:
    nodes = copy.deepcopy(_NODES)
    for node in nodes:
        if node["device_meta_json"]["serial"] == "CV2T66100093":
            node["device_meta_json"]["bus"] = "usb-0000:00:14.0-9"
    _refused(cexd(nodes), _SAVED["gripper"], "cannot be classified")


def _after_first_snapshot(machine: _Machine, monkeypatch: pytest.MonkeyPatch, change: Callable[[], object]) -> None:
    real, taken = machine.module._take_snapshot, []

    def snapshot() -> object:
        result = real()
        if not taken:
            change()
        taken.append(None)
        return result

    monkeypatch.setattr(machine.module, "_take_snapshot", snapshot)


def _plug_between_snapshots(machine: _Machine, monkeypatch: pytest.MonkeyPatch, hidden: Callable[[Any], bool]) -> None:
    infos = machine.omni_camera.query(only_usable=False)
    late = {i.index: machine.node(i.index).resolve() for i in infos if hidden(i)}
    for idx in late:
        machine.node(idx).unlink()
    plugged = {"on": False}
    machine.omni_camera.query.side_effect = lambda only_usable=True: [
        i for i in infos if (plugged["on"] or i.index not in late) and (not only_usable or i.can_open())
    ]

    def plug() -> None:
        for idx, real in late.items():
            machine.node(idx).symlink_to(real)
        plugged["on"] = True

    _after_first_snapshot(machine, monkeypatch, plug)


def test_twin_connected_between_snapshots_refuses(cexd: _Builder, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = cexd(*_same_serial_twins())
    _plug_between_snapshots(machine, monkeypatch, lambda info: info.device_meta_json["bus"].endswith("-1.4.2"))
    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")


def test_saved_port_taken_between_snapshots_refuses(cexd: _Builder, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = cexd(*_overview_on_gripper_port())
    _plug_between_snapshots(machine, monkeypatch, lambda info: info.device_meta_json["serial"] == "CV2T661000T1")
    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")


def test_node_changed_between_snapshots_refuses(cexd: _Builder, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = cexd()
    index_file = machine.node(_GRIPPER_NOW).resolve() / "index"
    _after_first_snapshot(machine, monkeypatch, lambda: index_file.write_text("1\n"))
    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")


def test_twin_arriving_during_second_classification_refuses(cexd: _Builder, monkeypatch: pytest.MonkeyPatch) -> None:
    """Twin arrives after the second snapshot listed sysfs, during its classification; post-check catches it."""
    machine = cexd(*_same_serial_twins())
    infos = machine.omni_camera.query(only_usable=False)
    late = {i.index: machine.node(i.index).resolve() for i in infos if i.device_meta_json["bus"].endswith("-1.1")}
    for idx in late:
        machine.node(idx).unlink()
    plugged = {"on": False}
    machine.omni_camera.query.side_effect = lambda only_usable=True: [
        i for i in infos if (plugged["on"] or i.index not in late) and (not only_usable or i.can_open())
    ]
    real_classify, calls = machine.module._classify, []
    plug_at = len(infos) - len(late) + 1

    def classify(index: int, meta: dict[str, Any]) -> object:
        calls.append(index)
        if len(calls) == plug_at:
            for idx, real in late.items():
                machine.node(idx).symlink_to(real)
            plugged["on"] = True
        return real_classify(index, meta)

    monkeypatch.setattr(machine.module, "_classify", classify)

    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")
    assert len(machine.omni_camera.resolve_camera_for_device_meta_json(_SAVED["gripper"])) > 1


def test_unchanged_camera_resolves_as_main(cexd: _Builder) -> None:
    assert _connect(cexd(), {**_meta(_GRIPPER_NOW), "interface": "1.4", "stream": 0}) == _GRIPPER_NOW


def test_strict_mode_requires_exact_identity(cexd: _Builder) -> None:
    machine = cexd()
    infos = machine.omni_camera.query(only_usable=True)
    exact = machine.camera_cls._resolve_open_target(infos, _meta(_GRIPPER_NOW), resolve_strict=True)
    assert exact.index == _GRIPPER_NOW
    with pytest.raises(CaptureError):
        machine.camera_cls._resolve_open_target(infos, _SAVED["gripper"], resolve_strict=True)


def test_occupied_saved_port_refuses(cexd: _Builder) -> None:
    _refused(cexd(*_overview_on_gripper_port()), _SAVED["gripper"], "a camera is on its saved port")


def test_missing_serial_refuses(cexd: _Builder) -> None:
    _refused(cexd(), {**_SAVED["gripper"], "serial": "", "index": 99}, "No camera found matching")


def test_non_linux_refuses(cexd: _Builder, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = cexd()
    monkeypatch.setattr(sys, "platform", "darwin")
    _refused(machine, _SAVED["gripper"], "shared by more than one connected device")


def test_discover_adds_interface_and_stream_to_usb_cameras(cexd: _Builder) -> None:
    devices = {d.index: d for d in cexd().camera_cls.discover()}
    for idx in (_GRIPPER_FIRST, _OVERVIEW_FIRST):
        assert devices[idx].hardware_payload == {**_meta(idx), "interface": "1.0", "stream": 0}
        assert devices[idx].device_id == _meta(idx)["serial"]
    assert devices[12].hardware_payload == _meta(12)


def test_discover_omits_stream_keys_when_unreadable_or_off_linux(
    cexd: _Builder, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = cexd()
    (machine.node(_GRIPPER_FIRST).resolve() / "index").unlink()
    devices = {d.index: d for d in machine.camera_cls.discover()}
    assert devices[_GRIPPER_FIRST].hardware_payload == _meta(_GRIPPER_FIRST)
    assert devices[_OVERVIEW_FIRST].hardware_payload == {**_meta(_OVERVIEW_FIRST), "interface": "1.0", "stream": 0}
    monkeypatch.setattr(sys, "platform", "darwin")
    assert all(d.hardware_payload == _meta(d.index) for d in machine.camera_cls.discover())


@pytest.mark.parametrize("case", ["other-serial", "same-serial-other-bus"])
def test_discover_omits_stream_keys_when_index_belongs_to_another_camera(cexd: _Builder, case: str) -> None:
    machine = cexd(*_same_serial_twins()) if case == "same-serial-other-bus" else cexd()
    other_iface = machine.node(_OVERVIEW_NOW).resolve().parent.parent
    real = other_iface / "video4linux" / f"video{_GRIPPER_FIRST}"
    real.mkdir(parents=True)
    (real / "device").symlink_to(other_iface)
    (real / "index").write_text("0\n")
    machine.node(_GRIPPER_FIRST).unlink()
    machine.node(_GRIPPER_FIRST).symlink_to(real)
    devices = {d.index: d for d in machine.camera_cls.discover()}
    reported = {i.index: i.device_meta_json for i in machine.omni_camera.query(only_usable=False)}
    assert devices[_GRIPPER_FIRST].hardware_payload == reported[_GRIPPER_FIRST]
    assert devices[_GRIPPER_FIRST + 1].hardware_payload == {
        **_meta(_GRIPPER_FIRST + 1),
        "interface": "1.0",
        "stream": 1,
    }
