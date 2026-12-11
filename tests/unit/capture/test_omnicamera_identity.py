# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101

"""OmniCamera: opening a camera by a saved ``device_meta_json`` identity.

The camera nodes come from a real machine (``data/omnicamera_two_orbbec_moved.json``):
two Orbbec Gemini 305, each exposing ten V4L2 nodes that all report the
camera's serial, plus 32 IPU7 nodes without one, captured after both Orbbecs
had been moved to other USB ports than the ones their saved identities name.
Each test rebuilds that machine's sysfs under a temporary directory.

Identity dicts resolve exactly as pynokhwa's resolver (main) does, with one
addition: on Linux, when that resolver refuses, a camera moved off its now
empty saved port opens by its serial, interface and stream, if every node
can be classified and two snapshots agree. Everything else must equal
main's result.
"""

from __future__ import annotations

import copy
import importlib
import json
import pathlib
import sys
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

import numpy as np
import pytest

from physicalai.capture.errors import CaptureError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_FIXTURE = json.loads((pathlib.Path(__file__).parent / "data" / "omnicamera_two_orbbec_moved.json").read_text())
_SAVED: dict[str, dict[str, Any]] = _FIXTURE["saved_identities"]

# Where each saved camera's stream (serial, interface 1.4, stream 0) is now.
_GRIPPER_NOW = 38
_OVERVIEW_NOW = 48
_GRIPPER_FIRST_NODE = 32
_GRIPPER_USB = "/sys/devices/pci0000:00/0000:00:0d.0/usb2/2-1/2-1.1"
_OVERVIEW_USB = "/sys/devices/pci0000:00/0000:00:0d.0/usb2/2-1/2-1.4/2-1.4.2"
_ORBBEC_NODES = [n["index"] for n in _FIXTURE["nodes"] if n["device_meta_json"]["serial"]]
# The gripper identity as upstream discovery saved it before: no interface/stream keys.
_GRIPPER_LEGACY = {k: v for k, v in _SAVED["gripper"].items() if k not in {"interface", "stream"}}


class _Machine(NamedTuple):
    camera_cls: Any
    omni_camera: mock.MagicMock
    module: Any
    sysfs: pathlib.Path

    def node(self, index: int) -> pathlib.Path:
        """The class entry ``/sys/class/video4linux/videoN`` (a link into the device tree)."""
        return self.sysfs / "class" / "video4linux" / f"video{index}"


def _pynokhwa_resolver(query: mock.MagicMock) -> Callable[[dict], list]:
    """Return pynokhwa 0.1.4's ``resolve_camera_for_device_meta_json``, over the mocked query()."""

    def resolve(device_meta_json: dict) -> list:
        fields = ("serial", "bus", "sensor", "uuid", "index")
        criteria = {f: device_meta_json.get(f, "") for f in fields if device_meta_json.get(f, "")}
        if not criteria:
            return []
        scored = [
            (sum(c.device_meta_json.get(f, "") == v for f, v in criteria.items()), c) for c in query(only_usable=True)
        ]
        scored = [(score, c) for score, c in scored if score > 0]
        if not scored:
            return []
        best = max(score for score, _ in scored)
        return [c for score, c in scored if score == best]

    return resolve


def _install_sysfs(root: pathlib.Path, nodes: list[dict[str, Any]], usb_devices: dict[str, dict[str, str]]) -> None:
    """Recreate the fixture's sysfs under *root* (``/sys`` -> *root*), laid out as the kernel does.

    ``class/video4linux/videoN`` links to ``<device>/video4linux/videoN``,
    which holds ``index`` and a ``device`` link back to ``<device>``.
    """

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
            if sep and "-" in parent.name:  # a USB interface, <bus>-<port>:<config>.<interface>
                (parent / "bInterfaceNumber").write_text(f"{int(interface.split('.')[1]):02x}\n")
                (parent / "subsystem").symlink_to(root / "bus" / "usb")
            else:
                (parent / "subsystem").symlink_to(root / "bus" / "pci")
        real = parent / "video4linux" / f"video{node['index']}"
        real.mkdir(parents=True)
        (real / "device").symlink_to(parent)
        (real / "index").write_text(f"{node['sysfs']['index']}\n")
        (root / "class" / "video4linux" / f"video{node['index']}").symlink_to(real)


@pytest.fixture
def cexd(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Iterator[Callable[..., _Machine]]:
    """OmniCamera over the recorded machine: mocked pynokhwa, recorded nodes and sysfs.

    Yields:
        A factory taking optional edited copies of the recorded ``nodes`` and
        ``usb_devices``, and the ``usable`` node indices (all by default);
        ``query(only_usable=True)`` returns only those.
    """

    def build(
        nodes: list[dict[str, Any]] | None = None,
        usb_devices: dict[str, dict[str, str]] | None = None,
        usable: set[int] | None = None,
    ) -> _Machine:
        nodes = nodes if nodes is not None else _FIXTURE["nodes"]
        usb_devices = usb_devices if usb_devices is not None else _FIXTURE["usb_devices"]
        infos = []
        for node in nodes:
            info = mock.MagicMock()
            info.index = node["index"]
            info.name = node["name"]
            info.description = node["description"]
            info.device_meta_json = dict(node["device_meta_json"])
            info.can_open.return_value = usable is None or node["index"] in usable
            infos.append(info)

        omni_camera = mock.MagicMock()
        omni_camera.query.side_effect = lambda only_usable=True: [i for i in infos if not only_usable or i.can_open()]
        omni_camera.resolve_camera_for_device_meta_json.side_effect = _pynokhwa_resolver(omni_camera.query)
        cam = omni_camera.Camera.return_value
        cam.get_format_options.return_value = [mock.MagicMock(width=640, height=480, frame_rate=30)]
        cam.poll_frame_np_with_seq.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), 0)

        sys.modules["pynokhwa"] = omni_camera
        sys.modules.pop("physicalai.capture.cameras.uvc._omnicamera", None)
        module = importlib.import_module("physicalai.capture.cameras.uvc._omnicamera")
        sysfs = tmp_path / "sys"
        _install_sysfs(sysfs, nodes, usb_devices)
        monkeypatch.setattr(module, "_SYSFS_V4L2", sysfs / "class" / "video4linux")
        monkeypatch.setattr(sys, "platform", "linux")
        return _Machine(module.OmniCamera, omni_camera, module, sysfs)

    yield build

    sys.modules.pop("pynokhwa", None)
    sys.modules.pop("physicalai.capture.cameras.uvc._omnicamera", None)


def _opened_index(omni_camera: mock.MagicMock) -> int:
    target = omni_camera.Camera.call_args.args[0]
    return target if isinstance(target, int) else target.index


def _meta(index: int) -> dict[str, Any]:
    return copy.deepcopy(next(n for n in _FIXTURE["nodes"] if n["index"] == index)["device_meta_json"])


def _serial_of(node: dict[str, Any]) -> str:
    return node["device_meta_json"]["serial"]


def _serial(info: Any) -> str:
    return info.device_meta_json.get("serial", "")


def _connect(machine: _Machine, identity: dict[str, Any]) -> int:
    cam = machine.camera_cls(device_id=identity)
    cam.connect()
    assert cam.is_connected
    return _opened_index(machine.omni_camera)


def _refused(machine: _Machine, identity: dict[str, Any], match: str) -> str:
    cam = machine.camera_cls(device_id=identity)
    with pytest.raises(CaptureError, match=match) as excinfo:
        cam.connect()
    assert not cam.is_connected
    machine.omni_camera.Camera.assert_not_called()
    return str(excinfo.value)


def _main_outcome(machine: _Machine, identity: dict[str, Any]) -> int | str:
    """What origin/main's connect() does with *identity*: the opened index, or its error message.

    Main resolves an identity dict with pynokhwa's resolver only: a strict
    pass (exact device_meta_json), then a lenient one.
    """
    for strict in (True, False):
        matches = machine.omni_camera.resolve_camera_for_device_meta_json(identity)
        if len(matches) == 1 and (not strict or matches[0].device_meta_json == identity):
            return matches[0].index
    if len(matches) > 1:
        return f"Camera identity {identity!r} is shared by more than one connected device"
    return f"No camera found matching {identity!r}"


def _outcome(machine: _Machine, identity: dict[str, Any]) -> int | str:
    cam = machine.camera_cls(device_id=identity)
    try:
        cam.connect()
    except CaptureError as exc:
        machine.omni_camera.Camera.assert_not_called()
        return str(exc)
    return _opened_index(machine.omni_camera)


def _assert_refuses_or_equals_main(machine: _Machine, identity: dict[str, Any]) -> int | str:
    """Connect, then compare with main on the state the lookup ended in.

    Returns:
        Our outcome: main's node, or a refusal that starts with main's error.
    """
    ours = _outcome(machine, identity)
    main = _main_outcome(machine, identity)  # after connect(): timelines start with its queries
    if isinstance(ours, int):
        assert ours == main, f"opened /dev/video{ours}, main: {main!r}"
    else:
        assert isinstance(main, str), f"refused, main opened /dev/video{main}: {ours}"
        assert ours.startswith(main)
    return ours


def _same_serial_twins() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """The fixture with the overview camera reporting the gripper camera's serial."""
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    for node in nodes:
        if _serial_of(node) == "CV2T661000T1":
            node["device_meta_json"]["serial"] = "CV2T66100093"
    usb_devices = copy.deepcopy(_FIXTURE["usb_devices"])
    usb_devices[_OVERVIEW_USB]["serial"] = "CV2T66100093"
    return nodes, usb_devices


def _overview_on_the_gripper_port() -> list[dict[str, Any]]:
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    for node in nodes:
        if _serial_of(node) == "CV2T661000T1":
            node["device_meta_json"]["bus"] = _SAVED["gripper"]["bus"]
    return nodes


def _interface_dir(machine: _Machine, index: int) -> pathlib.Path:
    return machine.node(index).resolve().parent.parent


# ------------------------------------------------------------------
# The moved camera opens
# ------------------------------------------------------------------


@pytest.mark.parametrize(("camera", "expected"), [("gripper", _GRIPPER_NOW), ("overview", _OVERVIEW_NOW)])
def test_camera_moved_to_another_port_opens_its_saved_stream(cexd: Any, camera: str, expected: int) -> None:
    """Main refuses; the saved port is empty and serial + interface + stream name one usable node."""
    machine = cexd()

    assert isinstance(_main_outcome(machine, _SAVED[camera]), str)
    assert _connect(machine, _SAVED[camera]) == expected


def test_moved_camera_formats_are_queried_on_its_saved_stream(cexd: Any) -> None:
    """query_formats() resolves a moved identity the same way connect() does."""
    machine = cexd()

    machine.camera_cls.query_formats(_SAVED["gripper"])

    assert _opened_index(machine.omni_camera) == _GRIPPER_NOW


# ------------------------------------------------------------------
# Every unknown is main's refusal
# ------------------------------------------------------------------


def _mutate(machine: _Machine, index: int, field: str) -> None:
    """Blank one nokhwa field or remove one sysfs entry of node *index*."""
    if field in {"nokhwa-serial", "nokhwa-bus"}:
        info = next(i for i in machine.omni_camera.query(only_usable=False) if i.index == index)
        info.device_meta_json[field.removeprefix("nokhwa-")] = ""
        return
    real = machine.node(index).resolve()
    interface = real.parent.parent
    target = {
        "class-link": machine.node(index),
        "device-link": real / "device",
        "subsystem": interface / "subsystem",
        "bInterfaceNumber": interface / "bInterfaceNumber",
        "index": real / "index",
        "usb-serial": interface.parent / "serial",
    }[field]
    target.unlink()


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
@pytest.mark.parametrize("index", _ORBBEC_NODES)
def test_every_unreadable_or_blank_field_refuses_or_equals_main(cexd: Any, index: int, field: str) -> None:
    """Blank or remove each nokhwa/sysfs field of each Orbbec node (both cameras) in turn: never a guess.

    Every node must be classified before a moved camera opens, so one
    missing fact anywhere leaves main's result.
    """
    machine = cexd()
    _mutate(machine, index, field)

    _assert_refuses_or_equals_main(machine, _SAVED["gripper"])


def test_moved_camera_without_stream_keys_is_mains_refusal(cexd: Any) -> None:
    """An identity without interface/stream names no stream; there is no lowest-usable fallback."""
    machine = cexd()

    message = _assert_refuses_or_equals_main(machine, _GRIPPER_LEGACY)

    assert isinstance(message, str)
    assert "does not name a serial, interface and stream" in message


def test_moved_cameras_stream_not_usable_is_mains_refusal(cexd: Any) -> None:
    """The saved stream's node cannot be opened."""
    message = _assert_refuses_or_equals_main(cexd(usable={_OVERVIEW_NOW}), _SAVED["gripper"])

    assert isinstance(message, str)
    assert f"/dev/video{_GRIPPER_NOW} cannot be opened" in message


def test_two_cameras_with_the_saved_serial_are_mains_refusal(cexd: Any) -> None:
    """Twins: the saved serial is on two USB devices."""
    message = _assert_refuses_or_equals_main(cexd(*_same_serial_twins()), _SAVED["gripper"])

    assert isinstance(message, str)
    assert "2 cameras report serial" in message


def test_sysfs_serial_disagreeing_with_nokhwa_is_mains_refusal(cexd: Any) -> None:
    """query() still shows the gripper's serial, sysfs another camera's: unknown, so main's refusal."""
    usb_devices = copy.deepcopy(_FIXTURE["usb_devices"])
    usb_devices[_GRIPPER_USB]["serial"] = "CV2T6610BEEF"

    message = _assert_refuses_or_equals_main(cexd(usb_devices=usb_devices), _SAVED["gripper"])

    assert isinstance(message, str)
    assert "cannot be classified" in message


def test_nokhwa_bus_disagreeing_with_sysfs_is_mains_refusal(cexd: Any) -> None:
    """query() reports the moved gripper on another port than sysfs does: unknown, so main's refusal."""
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    for node in nodes:
        if _serial_of(node) == "CV2T66100093":
            node["device_meta_json"]["bus"] = "usb-0000:00:14.0-9"

    message = _assert_refuses_or_equals_main(cexd(nodes), _SAVED["gripper"])

    assert isinstance(message, str)
    assert "cannot be classified" in message


# ------------------------------------------------------------------
# Review replays (rounds 3-6): each refuses or equals main
# ------------------------------------------------------------------


def _timeline(machine: _Machine, visible: Callable[[int, bool, Any], bool]) -> None:
    """Make query() return, on its n-th call, the nodes *visible(n, only_usable, info)* accepts."""
    infos = machine.omni_camera.query(only_usable=False)
    calls: list[bool] = []

    def query(only_usable: bool = True) -> list:
        calls.append(only_usable)
        return [i for i in infos if visible(len(calls), only_usable, i)]

    machine.omni_camera.query.side_effect = query


def _at_the_confirming_usable_query(machine: _Machine, appears: Callable[[Any], bool]) -> None:
    """Hide the nodes *appears* accepts until the second snapshot's usable query.

    connect() queries all nodes once and each snapshot twice (before and
    after classifying), so that query is the first usable one after the
    third all-node query.
    """
    infos = machine.omni_camera.query(only_usable=False)
    node_queries: list[None] = []

    def query(only_usable: bool = True) -> list:
        if not only_usable:
            node_queries.append(None)
        late = only_usable and len(node_queries) >= 3
        return [i for i in infos if late or not appears(i)]

    machine.omni_camera.query.side_effect = query


def _r3_twin_after_first_query(cexd: Any) -> _Machine:
    machine = cexd(*_same_serial_twins())
    _timeline(machine, lambda n, _u, info: n > 1 or not info.device_meta_json["bus"].endswith("-1.1"))
    return machine


def _r3_port_taken_after_first_query(cexd: Any) -> _Machine:
    machine = cexd(_overview_on_the_gripper_port())
    _timeline(machine, lambda n, _u, info: n > 1 or _serial(info) != "CV2T661000T1")
    return machine


def _r4_twin_only_in_confirming_usable_query(cexd: Any) -> _Machine:
    machine = cexd(*_same_serial_twins())
    _at_the_confirming_usable_query(machine, lambda info: info.device_meta_json["bus"].endswith("-1.1"))
    return machine


def _r4_port_taken_only_in_confirming_usable_query(cexd: Any) -> _Machine:
    machine = cexd(_overview_on_the_gripper_port())
    _at_the_confirming_usable_query(machine, lambda info: _serial(info) == "CV2T661000T1")
    return machine


def _r5_twin_with_unreadable_serial(cexd: Any) -> _Machine:
    nodes, usb_devices = _same_serial_twins()
    for node in nodes:
        if node["device_meta_json"]["bus"].endswith("-1.1"):
            node["device_meta_json"]["serial"] = ""
    del usb_devices[_GRIPPER_USB]["serial"]
    return cexd(nodes, usb_devices)


def _r5_saved_port_with_unreadable_bus(cexd: Any) -> _Machine:
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    for node in nodes:
        if _serial_of(node) == "CV2T661000T1":
            node["device_meta_json"]["bus"] = ""
    return cexd(nodes)


def _r6_twin_without_device_links(cexd: Any) -> _Machine:
    """The gripper twin's device links are gone, so it reports serial="", but its bus still reads."""
    nodes, usb_devices = _same_serial_twins()
    for node in nodes:
        if node["device_meta_json"]["bus"].endswith("-1.1"):
            node["device_meta_json"]["serial"] = ""
    machine = cexd(nodes, usb_devices)
    for index in range(32, 42):
        (machine.node(index).resolve() / "device").unlink()
    return machine


def _r6_saved_port_without_bus_and_interface_number(cexd: Any) -> _Machine:
    """The overview on the saved port reports bus="" and its bInterfaceNumber files are gone."""
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    for node in nodes:
        if _serial_of(node) == "CV2T661000T1":
            node["device_meta_json"]["bus"] = ""
    machine = cexd(nodes)
    for index in (42, 48, 50):
        _interface_dir(machine, index).joinpath("bInterfaceNumber").unlink()
    return machine


@pytest.mark.parametrize(
    "replay",
    [
        _r3_twin_after_first_query,
        _r3_port_taken_after_first_query,
        _r4_twin_only_in_confirming_usable_query,
        _r4_port_taken_only_in_confirming_usable_query,
        _r5_twin_with_unreadable_serial,
        _r5_saved_port_with_unreadable_bus,
        _r6_twin_without_device_links,
        _r6_saved_port_without_bus_and_interface_number,
    ],
    ids=lambda replay: replay.__name__.lstrip("_"),
)
def test_review_replay_refuses_or_equals_main(cexd: Any, replay: Callable[[Any], _Machine]) -> None:
    """Each wrong open the reviewer reproduced in rounds 3-6 now refuses, as main does."""
    machine = replay(cexd)

    assert isinstance(_assert_refuses_or_equals_main(machine, _SAVED["gripper"]), str)


def test_streamless_identity_with_late_usable_node_is_mains_refusal(cexd: Any) -> None:
    """Review r3 #3: video32 becomes usable later. Without stream keys nothing is picked: main's refusal."""
    machine = cexd(usable={_GRIPPER_NOW, _OVERVIEW_NOW})
    infos = machine.omni_camera.query(only_usable=False)
    usable_queries: list[None] = []

    def query(only_usable: bool = True) -> list:
        if only_usable:
            usable_queries.append(None)
        late = len(usable_queries) > 1
        return [i for i in infos if not only_usable or i.index in {_GRIPPER_NOW, _OVERVIEW_NOW} or late]

    machine.omni_camera.query.side_effect = query

    _assert_refuses_or_equals_main(machine, _GRIPPER_LEGACY)


# ------------------------------------------------------------------
# Changes between the two snapshots
# ------------------------------------------------------------------


def _change_after_first_snapshot(
    machine: _Machine, monkeypatch: pytest.MonkeyPatch, change: Callable[[], None]
) -> None:
    real = machine.module._take_snapshot  # noqa: SLF001
    taken: list[None] = []

    def snapshot() -> Any:
        result = real()
        if not taken:
            change()
        taken.append(None)
        return result

    monkeypatch.setattr(machine.module, "_take_snapshot", snapshot)


def _plug_in_after_first_snapshot(
    machine: _Machine, monkeypatch: pytest.MonkeyPatch, hidden: Callable[[Any], bool]
) -> None:
    """Keep the nodes *hidden* accepts unplugged (no query entry, no sysfs class entry) until after the first snapshot."""
    infos = machine.omni_camera.query(only_usable=False)
    late = {i.index: machine.node(i.index).resolve() for i in infos if hidden(i)}
    for index in late:
        machine.node(index).unlink()
    plugged = {"on": False}
    machine.omni_camera.query.side_effect = lambda only_usable=True: [
        i for i in infos if plugged["on"] or i.index not in late
    ]

    def plug() -> None:
        for index, real in late.items():
            machine.node(index).symlink_to(real)
        plugged["on"] = True

    _change_after_first_snapshot(machine, monkeypatch, plug)


def test_twin_connected_between_snapshots_is_refused(cexd: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second camera with the saved serial appears between the two snapshots."""
    machine = cexd(*_same_serial_twins())
    _plug_in_after_first_snapshot(machine, monkeypatch, lambda info: info.device_meta_json["bus"].endswith("-1.4.2"))

    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")


def test_saved_port_taken_between_snapshots_is_refused(cexd: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera appears on the saved port between the two snapshots."""
    machine = cexd(_overview_on_the_gripper_port())
    _plug_in_after_first_snapshot(machine, monkeypatch, lambda info: _serial(info) == "CV2T661000T1")

    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")


@pytest.mark.parametrize("snapshot", ["first", "second"])
def test_camera_arriving_while_nodes_are_classified_is_refused(
    cexd: Any, monkeypatch: pytest.MonkeyPatch, snapshot: str
) -> None:
    """Review r7 #1: the gripper twin appears after a snapshot listed sysfs, while its nodes are classified.

    Classification only visits the nodes already listed; listing and
    querying again after classifying catches the newcomer.
    """
    machine = cexd(*_same_serial_twins())
    infos = machine.omni_camera.query(only_usable=False)
    late = {i.index: machine.node(i.index).resolve() for i in infos if i.device_meta_json["bus"].endswith("-1.1")}
    for index in late:
        machine.node(index).unlink()
    plugged = {"on": False}
    machine.omni_camera.query.side_effect = lambda only_usable=True: [
        i for i in infos if plugged["on"] or i.index not in late
    ]
    real_classify = machine.module._classify  # noqa: SLF001
    calls: list[int] = []
    plug_at = 1 if snapshot == "first" else len(infos) - len(late) + 1

    def classify(index: int, meta: dict) -> Any:
        calls.append(index)
        if len(calls) == plug_at:
            for i, real in late.items():
                machine.node(i).symlink_to(real)
            plugged["on"] = True
        return real_classify(index, meta)

    monkeypatch.setattr(machine.module, "_classify", classify)

    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")

    assert isinstance(_main_outcome(machine, _SAVED["gripper"]), str)  # main refuses as well


def test_stream_changed_between_snapshots_is_refused(cexd: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The chosen node's sysfs index changes after the first snapshot."""
    machine = cexd()
    index_file = machine.node(_GRIPPER_NOW).resolve() / "index"
    _change_after_first_snapshot(machine, monkeypatch, lambda: index_file.write_text("1\n"))

    _refused(machine, _SAVED["gripper"], "the cameras changed while it was being opened")


# ------------------------------------------------------------------
# Everything else: exactly main's result
# ------------------------------------------------------------------


def _unchanged(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), {**_meta(_GRIPPER_NOW), "interface": "1.4", "stream": 0}


def _unchanged_as_reported(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), _meta(_GRIPPER_NOW)


def _unchanged_serial_and_index(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), {"serial": "CV2T66100093", "index": _GRIPPER_NOW}


def _unchanged_without_index_files(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    machine = cexd()
    for node in _FIXTURE["nodes"]:
        (machine.node(node["index"]).resolve() / "index").unlink()
    return machine, {**_meta(_GRIPPER_NOW), "interface": "1.4", "stream": 0}


def _unchanged_without_sysfs(
    cexd: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> tuple[_Machine, dict]:
    machine = cexd()
    monkeypatch.setattr(machine.module, "_SYSFS_V4L2", tmp_path / "absent")
    return machine, {**_meta(_GRIPPER_NOW), "interface": "1.4", "stream": 0}


def _unchanged_partial_sysfs(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    """Review r2: the correct node's bInterfaceNumber is hidden; main still opens it."""
    machine = cexd()
    _interface_dir(machine, _GRIPPER_NOW).joinpath("bInterfaceNumber").unlink()
    return machine, {**_meta(_GRIPPER_NOW), "interface": "1.4", "stream": 0}


def _unchanged_readable_contradiction(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    """Review r2: bus/index/serial name video32 while the saved stream is video38's; main opens 32."""
    return cexd(), {**_meta(_GRIPPER_FIRST_NODE), "interface": "1.4", "stream": 0}


def _unchanged_legacy_unusable_index(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    """Review r2: a streamless identity naming unusable video32, only 38/48 usable; main opens 38."""
    return cexd(usable={_GRIPPER_NOW, _OVERVIEW_NOW}), _meta(_GRIPPER_FIRST_NODE)


def _twin_on_stale_index(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    """Review r2: twins share a serial; the gripper is still on its saved port, its stale index is the twin's."""
    identity = {**_SAVED["gripper"], "bus": "usb-0000:00:0d.0-1.1", "index": _OVERVIEW_NOW}
    return cexd(*_same_serial_twins()), identity


def _reused_port(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    """Review r2: a serial-less gripper moved away; the overview now sits on its saved port."""
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    for node in nodes:
        if _serial_of(node) == "CV2T66100093":
            node["device_meta_json"]["serial"] = ""
    usb_devices = copy.deepcopy(_FIXTURE["usb_devices"])
    usb_devices[_GRIPPER_USB]["serial"] = ""
    identity = {**_SAVED["gripper"], "bus": "usb-0000:00:0d.0-1.4.2", "serial": ""}
    return cexd(nodes, usb_devices), identity


def _macos_snapshot_swap(cexd: Any, monkeypatch: pytest.MonkeyPatch, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    """Review r2: query() saw camera A at 0, the usable query sees camera B there; main refuses A."""
    machine = cexd()
    monkeypatch.setattr(sys, "platform", "darwin")
    a, b = mock.MagicMock(index=0), mock.MagicMock(index=0)
    a.device_meta_json, b.device_meta_json = {"uuid": "A"}, {"uuid": "B"}
    machine.omni_camera.query.side_effect = lambda only_usable=True: [b] if only_usable else [a]
    return machine, {"uuid": "A"}


def _serial_gone(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), {**_SAVED["gripper"], "serial": "CV2T6610GONE"}


def _uuid_not_reported(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), {"uuid": "not-present", "index": 12}


def _moved_without_serial(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), {**_SAVED["gripper"], "serial": ""}


def _sensor_on_another_bus(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    nodes = copy.deepcopy(_FIXTURE["nodes"])
    nodes[5]["device_meta_json"]["sensor"] = "imx708/10-001a"
    return cexd(nodes), {"bus": "PCI:0000:00:06.0", "index": 5, "sensor": "imx708/10-001a", "serial": ""}


def _serial_less_nodes_on_shared_bus(cexd: Any, **_: Any) -> tuple[_Machine, dict[str, Any]]:
    return cexd(), {"bus": "PCI:0000:00:05.0", "index": 99, "serial": "", "sensor": ""}


@pytest.mark.parametrize(
    "scenario",
    [
        _unchanged,
        _unchanged_as_reported,
        _unchanged_serial_and_index,
        _unchanged_without_index_files,
        _unchanged_without_sysfs,
        _unchanged_partial_sysfs,
        _unchanged_readable_contradiction,
        _unchanged_legacy_unusable_index,
        _twin_on_stale_index,
        _reused_port,
        _macos_snapshot_swap,
        _serial_gone,
        _uuid_not_reported,
        _moved_without_serial,
        _sensor_on_another_bus,
        _serial_less_nodes_on_shared_bus,
    ],
    ids=lambda scenario: scenario.__name__.lstrip("_"),
)
def test_every_other_identity_resolves_exactly_as_main(
    cexd: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    scenario: Callable[..., tuple[_Machine, dict[str, Any]]],
) -> None:
    """Outside the moved-off-an-empty-port case, the outcome is main's: same node, or same refusal."""
    machine, identity = scenario(cexd, monkeypatch=monkeypatch, tmp_path=tmp_path)
    main = _main_outcome(machine, identity)

    ours = _outcome(machine, identity)

    if isinstance(main, int):
        assert ours == main
    else:
        assert isinstance(ours, str)
        assert ours.startswith(main)


def test_strict_resolution_is_mains(cexd: Any) -> None:
    """Strict mode accepts the node reporting exactly the identity, and nothing else."""
    machine = cexd()
    infos = machine.omni_camera.query(only_usable=True)

    exact = machine.camera_cls._resolve_open_target(infos, _meta(_GRIPPER_NOW), resolve_strict=True)  # noqa: SLF001
    assert exact.index == _GRIPPER_NOW

    with pytest.raises(CaptureError):
        machine.camera_cls._resolve_open_target(infos, _SAVED["gripper"], resolve_strict=True)  # noqa: SLF001


# ------------------------------------------------------------------
# discover() adds interface and stream
# ------------------------------------------------------------------


def test_discover_adds_interface_and_stream_to_usb_cameras(cexd: Any) -> None:
    """Each USB camera's payload gains its node's interface and stream; nothing else changes."""
    machine = cexd()

    devices = {d.index: d for d in machine.camera_cls.discover()}

    for index, interface in ((32, "1.0"), (42, "1.0")):
        assert devices[index].hardware_payload == {**_meta(index), "interface": interface, "stream": 0}
        assert devices[index].device_id == _meta(index)["serial"]
    assert devices[12].hardware_payload == _meta(12)  # IPU node: not USB, unchanged
    queried = {i.index: i for i in machine.omni_camera.query(only_usable=False)}
    assert queried[32].device_meta_json == _meta(32)  # the reported metadata itself is untouched


def test_discover_omits_interface_and_stream_when_unreadable(cexd: Any) -> None:
    machine = cexd()
    (machine.node(32).resolve() / "index").unlink()

    devices = {d.index: d for d in machine.camera_cls.discover()}

    assert devices[32].hardware_payload == _meta(32)
    assert devices[42].hardware_payload == {**_meta(42), "interface": "1.0", "stream": 0}


def test_discover_is_unchanged_off_linux(cexd: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = cexd()
    monkeypatch.setattr(sys, "platform", "darwin")

    assert all(d.hardware_payload == _meta(d.index) for d in machine.camera_cls.discover())


def _repoint(machine: _Machine, index: int, interface_dir: pathlib.Path, stream: int) -> None:
    """Make sysfs show /dev/video<index> as node *stream* of *interface_dir* (the index was reused)."""
    real = interface_dir / "video4linux" / f"video{index}"
    real.mkdir(parents=True)
    (real / "device").symlink_to(interface_dir)
    (real / "index").write_text(f"{stream}\n")
    machine.node(index).unlink()
    machine.node(index).symlink_to(real)


@pytest.mark.parametrize("twins", [False, True], ids=["other-serial", "same-serial-other-bus"])
def test_discover_omits_stream_keys_when_the_index_now_belongs_to_another_camera(cexd: Any, twins: bool) -> None:
    """Review r7 #2: query() reported the gripper at video32, sysfs already shows the overview's 1.4 there.

    The sysfs serial or USB device does not match what discovery reported,
    so no interface/stream is added: a saved identity must not name another
    camera's stream.
    """
    machine = cexd(*_same_serial_twins()) if twins else cexd()
    _repoint(machine, _GRIPPER_FIRST_NODE, _interface_dir(machine, _OVERVIEW_NOW), 0)

    devices = {d.index: d for d in machine.camera_cls.discover()}

    reported = {i.index: i.device_meta_json for i in machine.omni_camera.query(only_usable=False)}
    assert devices[_GRIPPER_FIRST_NODE].hardware_payload == reported[_GRIPPER_FIRST_NODE]
    # video33 now leads the gripper's remaining nodes; it is unaffected and still gains its keys.
    assert devices[33].hardware_payload == {**_meta(33), "interface": "1.0", "stream": 1}


@pytest.mark.parametrize(
    ("path", "bus"),
    [
        (_GRIPPER_USB, "usb-0000:00:0d.0-1.1"),
        (_OVERVIEW_USB, "usb-0000:00:0d.0-1.4.2"),
        ("/sys/devices/pci0000:00/0000:00:14.0/usb3/3-1", "usb-0000:00:14.0-1"),
        ("/sys/devices/pci0000:00/0000:00:05.0", ""),
    ],
)
def test_usb_bus_info_spells_the_sysfs_device_as_v4l2_does(cexd: Any, path: str, bus: str) -> None:
    machine = cexd()

    assert machine.module._usb_bus_info(pathlib.Path(path)) == bus  # noqa: SLF001


# ------------------------------------------------------------------
# Classification
# ------------------------------------------------------------------


def test_classify_usb_stream(cexd: Any) -> None:
    machine = cexd()

    usb = machine.module._classify(_GRIPPER_NOW, _meta(_GRIPPER_NOW))  # noqa: SLF001

    assert usb == machine.module._Usb("2-1.1", "CV2T66100093", "usb-0000:00:0d.0-1.1", "1.4", 0)  # noqa: SLF001


def test_classify_ipu_node_is_cleared(cexd: Any) -> None:
    machine = cexd()

    assert machine.module._classify(12, _meta(12)) == machine.module._CLEARED  # noqa: SLF001


@pytest.mark.parametrize(
    ("parent", "subsystem", "bus", "expected"),
    [
        ("platform/i2c-OVTI2680:00", "i2c", "platform:ipu7", "cleared"),
        ("platform/i2c-OVTI2680:00", "i2c", "", "unknown"),
        ("virtual", None, "platform:v4l2loopback-000", "cleared"),
        ("pci0000:00/0000:00:14.0/usb3/3-1/3-1:1.0", "pci", "PCI:x", "unknown"),
        ("platform/i2c-OVTI2680:00", "i2c", "usb-0000:00:14.0-1", "unknown"),
    ],
    ids=["i2c-sensor", "empty-bus", "virtual", "under-usbN", "usb-bus"],
)
def test_classify_non_usb_nodes(cexd: Any, parent: str, subsystem: str | None, bus: str, expected: str) -> None:
    """A node is cleared only with a readable non-USB subsystem (or virtual), no usbN parent and a non-USB bus."""
    machine = cexd()
    device = machine.sysfs / "devices" / parent
    device.mkdir(parents=True)
    if subsystem:
        (machine.sysfs / "bus" / subsystem).mkdir(exist_ok=True)
        (device / "subsystem").symlink_to(machine.sysfs / "bus" / subsystem)
    real = device / "video4linux" / "video60"
    real.mkdir(parents=True)
    if subsystem:
        (real / "device").symlink_to(device)
    (real / "index").write_text("0\n")
    machine.node(60).symlink_to(real)

    assert machine.module._classify(60, {"serial": "", "bus": bus}) == expected  # noqa: SLF001


@pytest.mark.parametrize(
    ("sysfs_serial", "reported"),
    [("CV2T66100093", "CV2T66100093"), ("  SN 01/02  ", "SN_01_02"), ("a__b!!", "a_b"), ("_x", "_x")],
)
def test_reported_serial_mirrors_nokhwa(cexd: Any, sysfs_serial: str, reported: str) -> None:
    """The sysfs serial is compared in the spelling pynokhwa reports it in."""
    machine = cexd()

    assert machine.module._reported_serial(sysfs_serial) == reported  # noqa: SLF001
