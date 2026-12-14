from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from physicalai_openarm_plugin import get_urdf_path
from physicalai_openarm_plugin.constants import LEFT_JOINT_LIMITS_DEG, OPENARM_JOINT_ORDER, RIGHT_JOINT_LIMITS_DEG
from physicalai_openarm_plugin.studio_catalog import _definitions


class _Registry:
    def __init__(self) -> None:
        self.definitions = []

    def register_robot(self, definition) -> None:
        self.definitions.append(definition)


def _urdf(definition) -> tuple[Path, ET.Element]:
    asset = definition.asset
    root = asset.root_resolver() if asset.root_resolver is not None else get_urdf_path()
    path = root / asset.urdf_relative_path
    return path, ET.parse(path).getroot()


def _joints(robot: ET.Element) -> dict[str, ET.Element]:
    return {joint.get("name"): joint for joint in robot.iter("joint")}


@pytest.fixture(scope="module")
def definitions():
    from physicalai_openarm_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _Registry()
    register_physicalai_studio_plugin(registry)
    return {definition.type: definition for definition in registry.definitions}


def test_registers_single_and_bimanual_types(definitions) -> None:
    assert set(definitions) == {
        "OpenArm_Follower",
        "OpenArm_Leader",
        "BimanualOpenArm_Follower",
        "BimanualOpenArm_Leader",
    }
    assert len(_definitions()) == len(definitions)


@pytest.mark.parametrize(
    "robot_type", ["OpenArm_Follower", "OpenArm_Leader", "BimanualOpenArm_Follower", "BimanualOpenArm_Leader"]
)
def test_asset_urdf_and_meshes_exist(definitions, robot_type: str) -> None:
    path, robot = _urdf(definitions[robot_type])
    meshes = [mesh.get("filename") for mesh in robot.iter("mesh")]

    assert path.is_file()
    assert len(meshes) > 20
    for filename in meshes:
        # COLLADA: Studio's urdf-loader takes its materials and normals from the file.
        assert filename.endswith(".dae"), filename
        assert (path.parent / filename).is_file(), filename


@pytest.mark.parametrize(
    ("robot_type", "observations"),
    [
        ("OpenArm_Follower", [f"{name}.pos" for name in OPENARM_JOINT_ORDER]),
        (
            "BimanualOpenArm_Follower",
            [f"{side}_{name}.pos" for side in ("left", "right") for name in OPENARM_JOINT_ORDER],
        ),
    ],
)
def test_joint_map_covers_observations_with_moving_urdf_joints(definitions, robot_type, observations) -> None:
    definition = definitions[robot_type]
    _, robot = _urdf(definition)
    joints = _joints(robot)

    assert sorted(definition.asset.joint_map) == sorted(observations)
    for observation, targets in definition.asset.joint_map.items():
        assert targets, observation
        for target in targets:
            # Studio sets a revolute joint to radians(degrees): every observation is in degrees.
            assert joints[target].get("type") == "revolute", (observation, target)
            assert joints[target].find("mimic") is None, (observation, target)


@pytest.mark.parametrize(
    ("side", "limits"), [("left", LEFT_JOINT_LIMITS_DEG["gripper"]), ("right", RIGHT_JOINT_LIMITS_DEG["gripper"])]
)
def test_fingers_follow_the_gripper_motor(definitions, side: str, limits: tuple[float, float]) -> None:
    _, robot = _urdf(definitions["BimanualOpenArm_Follower"])
    joints = _joints(robot)
    gripper = joints[f"openarm_{side}_gripper_joint"]
    lower, upper = (float(gripper.find("limit").get(key)) for key in ("lower", "upper"))

    assert (math.degrees(lower), math.degrees(upper)) == pytest.approx(limits)
    for finger in (1, 2):
        joint = joints[f"openarm_{side}_finger_joint{finger}"]
        mimic = joint.find("mimic")
        finger_limit = joint.find("limit")
        open_finger = float(mimic.get("multiplier")) * (upper if side == "left" else lower)

        assert mimic.get("joint") == f"openarm_{side}_gripper_joint"
        # The gripper fully open (65 motor degrees) turns the finger to its 45 degree stop.
        assert math.degrees(open_finger) == pytest.approx(45.0 if side == "left" else -45.0)
        assert float(finger_limit.get("lower")) <= open_finger <= float(finger_limit.get("upper")) + 1e-6


def _run(coroutine):
    import asyncio

    return asyncio.run(coroutine)


def test_gripper_gain_defaults_to_12_and_reaches_every_follower() -> None:
    from types import SimpleNamespace

    from physicalai_openarm_plugin.studio_catalog import _build_bimanual_follower, _build_follower

    single = _run(_build_follower(SimpleNamespace(payload={"port": "can0", "side": "left"}), None))
    tuned = _run(
        _build_follower(SimpleNamespace(payload={"port": "can0", "side": "right", "gripper_position_kp": 20.0}), None)
    )
    pair = _run(
        _build_bimanual_follower(
            SimpleNamespace(payload={"left_port": "can1", "right_port": "can0", "gripper_position_kp": 8.0}), None
        )
    )

    assert single.position_kp[-1] == 12.0
    assert tuned.position_kp[-1] == 20.0
    assert pair.left.position_kp[-1] == pair.right.position_kp[-1] == 8.0
    assert pair.left.position_kp[:-1] == single.position_kp[:-1]


@pytest.mark.parametrize("payload_name", ["OpenArmPayload", "BimanualOpenArmPayload"])
def test_can_and_gripper_settings_are_advanced(payload_name: str) -> None:
    from physicalai_openarm_plugin import studio_catalog

    properties = getattr(studio_catalog, payload_name).model_json_schema()["properties"]
    advanced = {
        name for name, schema in properties.items() if schema.get("x-physicalai-ui", {}).get("advanced_configuration")
    }

    assert advanced == {
        "can_adapter",
        "dm_serial_baud",
        "use_can_fd",
        "can_bitrate",
        "can_data_bitrate",
        "disable_torque_on_disconnect",
        "max_relative_target",
        "gripper_position_kp",
        "gripper_max_opening_deg",
    }
    assert properties["gripper_position_kp"]["default"] == 12.0
    assert properties["gripper_max_opening_deg"]["default"] == 65.0


def test_gripper_max_opening_reaches_every_follower() -> None:
    from types import SimpleNamespace

    from physicalai_openarm_plugin.studio_catalog import _build_bimanual_follower, _build_follower

    single = _run(_build_follower(SimpleNamespace(payload={"port": "can0", "side": "right"}), None))
    capped = _run(
        _build_follower(SimpleNamespace(payload={"port": "can0", "side": "right", "gripper_max_opening_deg": 50.0}), None)
    )
    pair = _run(
        _build_bimanual_follower(
            SimpleNamespace(payload={"left_port": "can1", "right_port": "can0", "gripper_max_opening_deg": 40.0}), None
        )
    )

    assert single._limits["gripper"] == (-65.0, 0.0)
    assert capped._limits["gripper"] == (-50.0, 0.0)
    assert pair.left._limits["gripper"] == (0.0, 40.0)
    assert pair.right._limits["gripper"] == (-40.0, 0.0)


def test_default_model_is_the_stock_arm(definitions) -> None:
    paths = {str(d.asset.urdf_relative_path) for d in definitions.values()}
    assert paths == {"openarm/openarm_right.urdf", "openarm/openarm_bimanual.urdf"}
    for definition in definitions.values():
        _, robot = _urdf(definition)
        assert not [name for name in _joints(robot) if "wrist_camera" in name]


@pytest.mark.parametrize("robot_type", ["OpenArm_Follower", "BimanualOpenArm_Follower"])
def test_d405_wrist_cameras_can_be_drawn(monkeypatch, robot_type: str) -> None:
    import importlib

    from physicalai_openarm_plugin import studio_catalog

    monkeypatch.setenv(studio_catalog.WRIST_CAMERAS_ENV, "d405")
    with_cameras = importlib.reload(studio_catalog)
    try:
        definition = {d.type: d for d in with_cameras._definitions()}[robot_type]
        path, robot = _urdf(definition)
        joints = _joints(robot)
        cameras = [name for name in joints if name.endswith("wrist_camera_joint")]

        assert path.name.endswith("_d405.urdf")
        assert len(cameras) == (2 if robot_type.startswith("Bimanual") else 1)
        for name in cameras:
            assert joints[name].get("type") == "fixed"
            assert joints[name].find("parent").get("link").endswith("ee_base_link")
    finally:
        monkeypatch.delenv(studio_catalog.WRIST_CAMERAS_ENV)
        importlib.reload(studio_catalog)


@pytest.mark.parametrize("urdf", ["openarm_bimanual", "openarm_bimanual_d405", "openarm_left", "openarm_left_d405", "openarm_right", "openarm_right_d405"])
def test_urdf_limits_are_the_drivers(urdf: str) -> None:
    # Studio's joint controls offer the URDF limits of each observation's joint: exactly what the driver accepts.
    robot = ET.parse(get_urdf_path() / "openarm" / f"{urdf}.urdf").getroot()
    joints = _joints(robot)
    sides = ("left", "right") if "bimanual" in urdf else (urdf.split("_")[1],)
    for side in sides:
        limits = LEFT_JOINT_LIMITS_DEG if side == "left" else RIGHT_JOINT_LIMITS_DEG
        prefix = f"openarm_{side}_" if len(sides) == 2 else "openarm_"
        targets = [f"{prefix}joint{index}" for index in range(1, 8)] + [f"{prefix}gripper_joint"]
        for name, target in zip(OPENARM_JOINT_ORDER, targets, strict=True):
            limit = joints[target].find("limit")
            degrees = (math.degrees(float(limit.get("lower"))), math.degrees(float(limit.get("upper"))))
            assert degrees == pytest.approx(limits[name], abs=1e-6), (urdf, target)
