from __future__ import annotations

import os
from pathlib import Path

import pytest

_RETIRED_UI_KEYS = {"groups", "group", "widget", "connection_key", "serial_number_key"}

_CONNECTION_UI = [
    {
        "kind": "connection",
        "label": "Robot control unit",
        "description": "Enter the FCI hostname or IP address of the control unit.",
        "device_discovery": False,
        "manual_entry": True,
        "bind": {"connection": "connection_string"},
    },
]


def _assert_no_retired_ui_keys(value: object) -> None:
    if isinstance(value, dict):
        assert not _RETIRED_UI_KEYS.intersection(value)
        for nested_value in value.values():
            _assert_no_retired_ui_keys(nested_value)
    elif isinstance(value, list):
        for nested_value in value:
            _assert_no_retired_ui_keys(nested_value)


class _StubRobot:
    def __init__(self, payload: object) -> None:
        self.payload = payload


class _StubFactory:
    def __init__(self, port: str | None = None) -> None:
        self._port = port

    async def find_port(self, serial_info: object) -> str | None:
        _ = serial_info
        return self._port


class _FakeRegistry:
    def __init__(self) -> None:
        self.definitions: list = []

    def register_robot(self, definition: object) -> None:
        self.definitions.append(definition)


@pytest.mark.anyio
async def test_single_arm_gello_matches_franka_after_config_roundtrip() -> None:
    from physicalai_franka_plugin import FrankaFR3, GelloLeader
    from physicalai_franka_plugin.studio_catalog import GelloPayload, _build_gello_driver, _definitions

    from physicalai.config import Config

    driver = await _build_gello_driver(_StubRobot(GelloPayload(port="/dev/ttyACM0")), _StubFactory())
    restored = Config.from_instance(driver).instantiate()
    follower = FrankaFR3(host="192.168.1.1")
    assert restored.joint_names == follower.joint_names
    assert GelloLeader("/dev/ttyACM0").joint_names == [*(f"joint_{index}" for index in range(7)), "gripper"]
    asset = next(definition.asset for definition in _definitions() if definition.type == "GELLO_Leader")
    assert set(asset.joint_map) == {f"{name}.pos" for name in restored.joint_names}


@pytest.mark.anyio
async def test_studio_gello_leaders_command_the_hand_in_the_followers_unit() -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    from physicalai_franka_plugin.constants import FR3_GRIPPER_WIDTH_RANGE_M
    from physicalai_franka_plugin.gello import GelloCalibration
    from physicalai_franka_plugin.studio_catalog import (
        BimanualGelloPayload,
        GelloPayload,
        _build_bimanual_gello_driver,
        _build_gello_driver,
    )

    from physicalai.config import Config

    pressed, released = GelloCalibration.default().gripper_range_rad
    trigger_rad = released

    def read(port: object, motor_id: int, address: int) -> tuple[int, int, int]:
        return round((trigger_rad if motor_id == 8 else np.pi) * 4095 / (2 * np.pi)), 0, 0

    packets = SimpleNamespace(
        ping=lambda port, motor_id: (1200, 0, 0),
        write1ByteTxRx=lambda port, motor_id, address, value: (0, 0),
        read4ByteTxRx=read,
    )
    sdk = SimpleNamespace(
        PortHandler=lambda port: SimpleNamespace(
            openPort=lambda: True, setBaudRate=lambda baudrate: True, closePort=lambda: None
        ),
        PacketHandler=lambda protocol: packets,
    )

    single = await _build_gello_driver(_StubRobot(GelloPayload(port="/dev/ttyACM0")), _StubFactory())
    duo = await _build_bimanual_gello_driver(
        _StubRobot(BimanualGelloPayload(left_port="/dev/ttyACM0", right_port="/dev/ttyACM1")), _StubFactory()
    )
    with patch.dict(sys.modules, {"dynamixel_sdk": sdk}):
        # Studio's session connects the driver rebuilt from its config, not the one built here.
        for leader, grippers in ((Config.from_instance(single).instantiate(), [7]), (duo, [7, 15])):
            leader.connect()
            np.testing.assert_allclose(leader.get_observation().joint_positions[grippers], FR3_GRIPPER_WIDTH_RANGE_M[1])
            trigger_rad = pressed
            # FrankaFR3 clips this element to a width: a trigger fraction above 0.08 would hold the hand open.
            np.testing.assert_allclose(leader.get_observation().joint_positions[grippers], 0.0)
            trigger_rad = released
            leader.disconnect()


@pytest.mark.anyio
async def test_fr3_online_checks_every_desk_off_the_event_loop() -> None:
    import threading
    from contextlib import nullcontext
    from unittest.mock import patch

    from physicalai_franka_plugin.studio_catalog import BimanualFrankaFR3Payload, FrankaFR3Payload, _definitions

    loop_thread = threading.get_ident()
    offline: set[str] = set()

    def connect(address: tuple[str, int], timeout: float) -> nullcontext[None]:
        assert threading.get_ident() != loop_thread
        assert address[1] == 443
        assert timeout > 0
        if address[0] in offline:
            raise TimeoutError
        return nullcontext()

    probes = {definition.type: definition.probe for definition in _definitions()}
    single = FrankaFR3Payload(connection_string="left")
    pair = BimanualFrankaFR3Payload(left_host="left", right_host="right")
    with patch("physicalai_franka_plugin.studio_catalog.socket.create_connection", side_effect=connect):
        assert await probes["Franka_FR3_Follower"].is_online(single)
        assert await probes["Bimanual_Franka_FR3_Follower"].is_online(pair)
        offline.add("right")
        assert not await probes["Bimanual_Franka_FR3_Follower"].is_online(pair)
        assert await probes["Franka_FR3_Follower"].is_online(single)
        offline = {"left"}
        assert not await probes["Bimanual_Franka_FR3_Follower"].is_online(pair)
        assert not await probes["Franka_FR3_Follower"].is_online(single)


@pytest.mark.anyio
async def test_gello_online_check_handles_one_arm_and_serial_aliases(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from physicalai_franka_plugin.studio_catalog import BimanualGelloPayload, GelloPayload, _definitions
    from physicalai_studio_plugin import SerialPortInfo

    device = tmp_path / "ttyACM0"
    device.touch()
    alias = tmp_path / "usb-ROBOTIS_OpenRB-150-if00"
    alias.symlink_to(device)
    scan = SimpleNamespace(
        robots=[
            SerialPortInfo(connection_string=None, serial_number="NO-PATH"),
            SerialPortInfo(connection_string=str(device), serial_number=None),
        ]
    )
    probes = {definition.type: definition.probe for definition in _definitions()}

    assert await probes["GELLO_Leader"].is_online(GelloPayload(port=str(alias)), scan)
    assert not await probes["GELLO_Leader"].is_online(GelloPayload(port=str(tmp_path / "ttyACM1")), scan)
    duo = BimanualGelloPayload(left_port=str(alias), right_port=str(tmp_path / "ttyACM1"))
    assert not await probes["Bimanual_GELLO_Leader"].is_online(duo, scan)

    second = tmp_path / "ttyACM1"
    second.touch()
    scan.robots.append(SerialPortInfo(connection_string=str(second), serial_number=None))
    assert await probes["Bimanual_GELLO_Leader"].is_online(duo, scan)
    alias.unlink()
    alias.symlink_to(second)
    assert not await probes["Bimanual_GELLO_Leader"].is_online(duo, scan)


def test_gello_duo_rejects_two_paths_to_the_same_adapter(tmp_path: Path) -> None:
    from physicalai_franka_plugin import BimanualGelloLeader, GelloLeader
    from physicalai_franka_plugin.studio_catalog import BimanualGelloPayload

    device = tmp_path / "ttyACM0"
    device.touch()
    alias = tmp_path / "by-id"
    alias.symlink_to(device)
    assert GelloLeader(str(alias)).device_ids == GelloLeader(str(device)).device_ids
    with pytest.raises(ValueError, match="distinct"):
        BimanualGelloPayload(left_port=str(device), right_port=str(alias))
    with pytest.raises(ValueError, match="distinct"):
        BimanualGelloLeader(str(device), str(alias))


def test_definitions_count() -> None:
    from physicalai_franka_plugin.studio_catalog import _definitions

    assert len(_definitions()) == 4


def test_register_physicalai_studio_plugin() -> None:
    from physicalai_franka_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _FakeRegistry()
    register_physicalai_studio_plugin(registry)
    assert len(registry.definitions) == 4


def test_fr3_follower_structure() -> None:
    from physicalai_franka_plugin.studio_catalog import _definitions

    fr3 = next(d for d in _definitions() if d.type == "Franka_FR3_Follower")

    assert fr3.display_name == "Franka FR3 Follower"
    assert fr3.role == "follower"
    assert fr3.asset is not None
    assert fr3.asset.urdf_relative_path == Path("franka_description/urdf/fr3.urdf")
    assert fr3.asset.packages == {"franka_description": Path("franka_description")}
    assert fr3.asset.root_resolver is not None
    assert (fr3.asset.root_resolver() / fr3.asset.urdf_relative_path).is_file()


def test_fr3_follower_has_robot_builder() -> None:
    from physicalai_franka_plugin.studio_catalog import FrankaFR3Payload, _definitions

    fr3 = next(d for d in _definitions() if d.type == "Franka_FR3_Follower")

    assert callable(fr3.robot_builder)
    assert fr3.robot_payload is FrankaFR3Payload
    assert fr3.adapter_options.include_velocities is True
    assert fr3.adapter_options.external_effort_gain is None
    assert fr3.adapter_options.goal_time_scale == 1.0


def test_bimanual_fr3_follower_structure() -> None:
    from physicalai_franka_plugin.studio_catalog import _definitions

    fr3 = next(d for d in _definitions() if d.type == "Bimanual_Franka_FR3_Follower")
    assert fr3.display_name == "Bimanual Franka FR3 Follower"
    assert fr3.role == "follower"
    assert fr3.asset is not None
    assert fr3.asset.urdf_relative_path == Path("franka_description/urdf/fr3_bimanual.urdf")
    assert fr3.asset.root_resolver is not None
    assert (fr3.asset.root_resolver() / fr3.asset.urdf_relative_path).is_file()


@pytest.mark.anyio
async def test_bimanual_gello_leader_structure() -> None:
    from physicalai_franka_plugin import BimanualFrankaFR3, BimanualGelloLeader, FrankaFR3
    from physicalai_franka_plugin.studio_catalog import _build_bimanual_gello_driver, _definitions

    from physicalai.config import Config

    gello = next(d for d in _definitions() if d.type == "Bimanual_GELLO_Leader")
    assert gello.display_name == "Bimanual GELLO Leader"
    assert gello.role == "leader"
    assert gello.asset is not None
    assert gello.asset.urdf_relative_path == Path("gello_duo/urdf/gello_duo.urdf")
    assert gello.asset.root_resolver is not None
    assert (gello.asset.root_resolver() / gello.asset.urdf_relative_path).is_file()
    assert gello.adapter_options.include_velocities is False
    ports = {"left_port": "/dev/ttyACM0", "right_port": "/dev/ttyACM1"}
    leader = await _build_bimanual_gello_driver(_StubRobot(ports), _StubFactory())
    restored = Config.from_instance(leader).instantiate()
    follower = BimanualFrankaFR3(FrankaFR3("left"), FrankaFR3("right"))
    assert restored.joint_names == follower.joint_names
    assert set(gello.asset.joint_map) == {f"{name}.pos" for name in restored.joint_names}
    assert BimanualGelloLeader(**ports).joint_names[0] == "left_joint_0"


def test_gello_payloads_use_advanced_calibration_json_strings() -> None:
    from physicalai_franka_plugin.studio_catalog import BimanualGelloPayload, GelloPayload

    single_schema = GelloPayload.model_json_schema()
    bimanual_schema = BimanualGelloPayload.model_json_schema()
    single_ui = single_schema["x-physicalai-ui"]
    assert {
        "kind": "connection",
        "label": "GELLO USB adapter",
        "device_discovery": True,
        "manual_entry": True,
        "bind": {"connection": "port"},
    } in single_ui
    assert {"type": "string"} in single_schema["properties"]["calibration"]["anyOf"]
    assert {"type": "string"} in bimanual_schema["properties"]["left_calibration"]["anyOf"]
    assert {"type": "string"} in bimanual_schema["properties"]["right_calibration"]["anyOf"]


def test_fr3_payload_defaults() -> None:
    from physicalai_franka_plugin.studio_catalog import FrankaFR3Payload

    payload = FrankaFR3Payload(connection_string="172.16.0.2")
    assert payload.connection_string == "172.16.0.2"
    assert payload.gripper_enabled is True
    assert payload.realtime_config == "kEnforce"
    assert payload.goal_time == 0.1
    assert payload.auto_recover_on_error is True
    assert payload.gripper_speed_m_s == 0.05


def test_payload_requires_host() -> None:
    from pydantic import ValidationError

    from physicalai_franka_plugin.studio_catalog import FrankaFR3Payload

    with pytest.raises(ValidationError, match="robot host"):
        FrankaFR3Payload()


def test_payload_schema_configures_manual_network_connection() -> None:
    from physicalai_studio_plugin import validate_robot_payload_ui

    from physicalai_franka_plugin.studio_catalog import FrankaFR3Payload

    validate_robot_payload_ui(FrankaFR3Payload)
    schema = FrankaFR3Payload.model_json_schema()

    assert schema["x-physicalai-ui"] == _CONNECTION_UI
    _assert_no_retired_ui_keys(schema)


def test_payload_models_rebuild() -> None:
    from physicalai_franka_plugin.studio_catalog import FrankaFR3Payload

    FrankaFR3Payload.model_rebuild(raise_errors=True)


@pytest.mark.anyio
async def test_build_fr3_from_pydantic_payload() -> None:
    from physicalai_franka_plugin.studio_catalog import FrankaFR3Payload, _build_franka_fr3_driver

    payload = FrankaFR3Payload(connection_string="172.16.0.2", gripper_enabled=False)
    driver = await _build_franka_fr3_driver(_StubRobot(payload), _StubFactory(port="172.16.0.2"))
    assert driver is not None
    assert driver.host == "172.16.0.2"
    assert driver.gripper_enabled is False


@pytest.mark.anyio
async def test_build_fr3_from_dict_payload() -> None:
    from physicalai_franka_plugin.studio_catalog import _build_franka_fr3_driver

    payload: dict[str, object] = {
        "connection_string": "172.16.0.2",
        "gripper_enabled": True,
        "goal_time": 0.25,
    }
    driver = await _build_franka_fr3_driver(_StubRobot(payload), _StubFactory())
    assert driver is not None
    assert driver.host == "172.16.0.2"
    assert driver.goal_time == pytest.approx(0.25)


@pytest.mark.anyio
async def test_dynamics_factor_reaches_the_driver_studio_rebuilds() -> None:
    from physicalai_franka_plugin.studio_catalog import (
        BimanualFrankaFR3Payload,
        FrankaFR3Payload,
        _build_bimanual_franka_fr3_driver,
        _build_franka_fr3_driver,
    )
    from pydantic import ValidationError

    from physicalai.config import Config

    payload = FrankaFR3Payload(connection_string="172.16.0.2", dynamics_factor=0.5)
    driver = await _build_franka_fr3_driver(_StubRobot(payload), _StubFactory())
    # Studio's robot worker rebuilds the driver from its exported config.
    assert Config.from_instance(driver).instantiate()._dynamics_factor == pytest.approx(0.5)

    duo = BimanualFrankaFR3Payload(left_host="172.16.0.2", right_host="172.16.0.3", dynamics_factor=0.5)
    arms = await _build_bimanual_franka_fr3_driver(_StubRobot(duo), _StubFactory())
    assert arms.left._dynamics_factor == arms.right._dynamics_factor == pytest.approx(0.5)

    for model, saved in (
        (FrankaFR3Payload, {"connection_string": "172.16.0.2"}),
        (BimanualFrankaFR3Payload, {"left_host": "172.16.0.2", "right_host": "172.16.0.3"}),
    ):
        assert model.model_validate(saved).dynamics_factor == pytest.approx(0.7)
        for valid in (0.3, 1):
            assert model.model_validate({**saved, "dynamics_factor": valid}).dynamics_factor == valid
        for invalid in (True, False, 0.0, 1.5):
            with pytest.raises(ValidationError, match="dynamics_factor"):
                model.model_validate({**saved, "dynamics_factor": invalid})


@pytest.mark.anyio
async def test_home_pose_reaches_the_driver_studio_rebuilds() -> None:
    import numpy as np
    from physicalai_franka_plugin.studio_catalog import (
        BimanualFrankaFR3Payload,
        FrankaFR3Payload,
        _build_bimanual_franka_fr3_driver,
        _build_franka_fr3_driver,
    )
    from pydantic import ValidationError

    from physicalai.config import Config

    standard = [0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0]
    driver = await _build_franka_fr3_driver(
        _StubRobot(FrankaFR3Payload(connection_string="172.16.0.2")), _StubFactory()
    )
    # Studio reads the home pose from the driver it builds, and its robot worker rebuilds that driver.
    home = Config.from_instance(driver).instantiate().home_positions
    np.testing.assert_array_equal(home[:7], standard)
    assert np.isnan(home[7])

    custom = FrankaFR3Payload(connection_string="172.16.0.2", gripper_enabled=False, home_pose="10,-30, 5,-120,0,80,20")
    driver = await _build_franka_fr3_driver(_StubRobot(custom), _StubFactory())
    np.testing.assert_array_equal(driver.home_positions, [10.0, -30.0, 5.0, -120.0, 0.0, 80.0, 20.0])

    none = FrankaFR3Payload(connection_string="172.16.0.2", home_pose=" ")
    assert (await _build_franka_fr3_driver(_StubRobot(none), _StubFactory())).home_positions is None

    duo = BimanualFrankaFR3Payload(left_host="172.16.0.2", right_host="172.16.0.3", gripper_enabled=False)
    arms = await _build_bimanual_franka_fr3_driver(_StubRobot(duo), _StubFactory())
    np.testing.assert_array_equal(arms.home_positions, standard * 2)

    for invalid, match in (("0, -45, 0", "7 joint angles"), ("home", "separated by commas"), ("0,-45,0,0,0,90,45", "joint 4")):
        with pytest.raises(ValidationError, match=match):
            FrankaFR3Payload(connection_string="172.16.0.2", home_pose=invalid)


def test_auto_home_requires_a_nonblank_pose() -> None:
    from physicalai_franka_plugin.studio_catalog import BimanualFrankaFR3Payload, FrankaFR3Payload
    from pydantic import ValidationError

    for model, hosts in (
        (FrankaFR3Payload, {"connection_string": "172.16.0.2"}),
        (BimanualFrankaFR3Payload, {"left_host": "172.16.0.2", "right_host": "172.16.0.3"}),
    ):
        for blank in ("", "  "):
            with pytest.raises(ValidationError, match="requires a home pose"):
                model.model_validate({**hosts, "home_pose": blank, "auto_home": True})
            model.model_validate({**hosts, "home_pose": blank, "auto_home": False})


@pytest.mark.anyio
async def test_auto_home_default_reaches_the_driver_studio_rebuilds() -> None:
    from physicalai_franka_plugin.studio_catalog import (
        BimanualFrankaFR3Payload,
        FrankaFR3Payload,
        _build_bimanual_franka_fr3_driver,
        _build_franka_fr3_driver,
    )

    from physicalai.config import Config

    # A robot saved before the setting existed has no ``auto_home`` in its payload.
    saved = await _build_franka_fr3_driver(_StubRobot({"connection_string": "172.16.0.2"}), _StubFactory())
    assert saved.auto_home is False
    assert Config.from_instance(saved).instantiate().pre_home_positions is not None

    enabled = FrankaFR3Payload(connection_string="172.16.0.2", auto_home=True, open_gripper_on_home=False)
    driver = await _build_franka_fr3_driver(_StubRobot(enabled), _StubFactory())
    rebuilt = Config.from_instance(driver).instantiate()
    assert rebuilt.auto_home is True
    assert rebuilt.pre_home_positions is None
    assert rebuilt.home_positions is not None
    await rebuilt.prepare_home()  # no hand connection required when disabled

    duo = BimanualFrankaFR3Payload(
        left_host="172.16.0.2", right_host="172.16.0.3", auto_home=True, open_gripper_on_home=False
    )
    arms = await _build_bimanual_franka_fr3_driver(_StubRobot(duo), _StubFactory())
    assert arms.auto_home is True
    assert arms.pre_home_positions is None
    await arms.prepare_home()


@pytest.mark.anyio
@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux only")
async def test_control_cpu_reaches_the_driver_studio_rebuilds(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from physicalai_franka_plugin import studio_catalog
    from physicalai_franka_plugin.studio_catalog import (
        BimanualFrankaFR3Payload,
        FrankaFR3Payload,
        _build_bimanual_franka_fr3_driver,
        _build_franka_fr3_driver,
    )
    from pydantic import ValidationError

    from physicalai.config import Config

    loop_thread = threading.get_ident()
    probes = []

    def probe(cores: set[int]) -> list[int]:
        assert threading.get_ident() != loop_thread
        probes.append(cores)
        return sorted(cpu for cpu in cores if cpu >= 8)

    monkeypatch.setattr(studio_catalog, "unavailable_cpus", probe)

    async def cpus(control_cpu: object) -> tuple[int, ...] | None:
        payload = {"connection_string": "172.16.0.2", "control_cpu": control_cpu}
        driver = await _build_franka_fr3_driver(_StubRobot(payload), _StubFactory())
        # Studio's robot worker rebuilds the driver from its exported config.
        return Config.from_instance(driver).instantiate().cpus

    assert await cpus("3") == (3,)
    assert await cpus("5,6,7") == (5, 6, 7)
    assert await cpus("4-7") == (4, 5, 6, 7)
    assert await cpus(" 6 - 7, 1 ,6") == (1, 6, 7)
    # An emptied field, a robot saved before the setting existed, and one saved when it was a number.
    assert await cpus(" ") is None
    assert await cpus(None) is None
    assert await cpus(3) == (3,)
    saved = await _build_franka_fr3_driver(_StubRobot({"connection_string": "172.16.0.2"}), _StubFactory())
    assert saved.cpus is None

    with pytest.raises(ValueError, match="cannot be pinned to CPU 8, 9"):
        await cpus("7-9")
    for invalid in ("five", "5-", "8-5", "1-2-3", "5,,6", "-1", "0-99999", "+3", "1_2"):
        with pytest.raises(ValidationError, match="core numbers or ranges"):
            FrankaFR3Payload(connection_string="172.16.0.2", control_cpu=invalid)

    hosts = {"left_host": "172.16.0.2", "right_host": "172.16.0.3"}
    duo = BimanualFrankaFR3Payload(**hosts, left_control_cpu="2", right_control_cpu="3-4")
    probes.clear()
    arms = await _build_bimanual_franka_fr3_driver(_StubRobot(duo), _StubFactory())
    assert probes == [{2, 3, 4}]
    assert (arms.left.cpus, arms.right.cpus) == ((2,), (3, 4))
    with pytest.raises(ValidationError, match="must not share a core"):
        BimanualFrankaFR3Payload(**hosts, left_control_cpu="2-4", right_control_cpu="4,5")


@pytest.mark.anyio
async def test_build_bimanual_fr3_from_payload() -> None:
    from physicalai_franka_plugin.studio_catalog import BimanualFrankaFR3Payload, _build_bimanual_franka_fr3_driver

    payload = BimanualFrankaFR3Payload(left_host="172.16.0.2", right_host="172.16.0.3", gripper_enabled=False)
    driver = await _build_bimanual_franka_fr3_driver(_StubRobot(payload), _StubFactory())
    assert driver.left.host == "172.16.0.2"
    assert driver.right.host == "172.16.0.3"
    assert driver.joint_names[0] == "left_fr3_joint1"


def test_get_franka_urdf_root_returns_path() -> None:
    from physicalai_franka_plugin.studio_catalog import _get_franka_urdf_root

    root = _get_franka_urdf_root()
    assert isinstance(root, Path)
    assert root.exists()
