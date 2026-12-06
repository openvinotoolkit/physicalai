# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from importlib.metadata import entry_points
from types import SimpleNamespace
from typing import Any

import pytest
from physicalai.config import Config
from physicalai.robot.interface import Robot
from physicalai_studio_plugin import validate_robot_payload_ui
from pydantic import ValidationError

from physicalai_ros2_plugin import RosCamera, RosRobot
from physicalai_ros2_plugin.studio_catalog import RosRobotPayload, _definitions


def test_entry_point_loads() -> None:
    (entry,) = [entry for entry in entry_points(group="physicalai.studio.catalog_plugins") if entry.name == "ros2"]
    assert callable(entry.load())


@pytest.mark.parametrize("definition", _definitions(), ids=lambda definition: definition.type)
def test_builder_and_config_round_trip(definition: Any) -> None:
    payload = RosRobotPayload(joint_order=["shoulder", "elbow"])
    validate_robot_payload_ui(RosRobotPayload)
    RosRobotPayload.model_rebuild(raise_errors=True)
    robot = asyncio.run(definition.robot_builder(SimpleNamespace(type=definition.type, payload=payload), None))
    assert isinstance(robot, Robot)
    assert robot.joint_names == ["shoulder", "elbow"]
    assert robot.device_ids == ()
    assert not robot.is_connected()
    assert robot._ros is None
    config = Config.from_instance(robot)
    rebuilt = config.instantiate()
    assert isinstance(rebuilt, RosRobot)
    assert rebuilt._role == definition.role
    assert Config.from_instance(rebuilt) == config
    assert definition.asset is None
    assert definition.probe is None


@pytest.mark.parametrize("kwargs", [
    {}, {"joint_order": []}, {"joint_order": ["j", "j"]}, {"joint_order": [" "]},
    {"host": "ws://localhost"}, {"port": 0}, {"port": 65536},
    {"observation_timeout": float("nan")}, {"connect_timeout": 0},
    {"command_message_type": "std_msgs/String"}, {"joint_states_topic": "relative"},
])
def test_payload_validation(kwargs: dict[str, Any]) -> None:
    values = {} if not kwargs else {"joint_order": ["j"], **kwargs}
    with pytest.raises(ValidationError):
        RosRobotPayload(**values)


def test_camera_config_round_trip() -> None:
    camera = RosCamera("/test/image", color_mode="bgr", use_compressed=False)
    config = Config.from_instance(camera)
    rebuilt = config.instantiate()
    assert isinstance(rebuilt, RosCamera)
    assert rebuilt.color_mode == "bgr"
    assert rebuilt.device_id == camera.device_id
    assert rebuilt._ros is None
    assert Config.from_instance(rebuilt) == config
