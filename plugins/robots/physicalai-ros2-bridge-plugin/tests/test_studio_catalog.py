# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from importlib.metadata import entry_points
from types import SimpleNamespace
from typing import Any

import pytest
from physicalai.capture.camera import Camera
from physicalai.config import Config
from physicalai.robot.interface import Robot
from physicalai_studio_plugin import validate_camera_payload_ui, validate_robot_payload_ui
from pydantic import ValidationError

from physicalai_ros2_bridge_plugin import RosCamera, RosRobot
from physicalai_ros2_bridge_plugin.studio_catalog import (
    RosCameraPayload,
    RosRobotPayload,
    _camera_definitions,
    _definitions,
)


def test_entry_point_loads() -> None:
    (entry,) = [entry for entry in entry_points(group="physicalai.studio.catalog_plugins") if entry.name == "ros2_bridge"]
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


@pytest.mark.parametrize("definition", _camera_definitions(), ids=lambda definition: definition.type)
def test_camera_builder_and_config_round_trip(definition: Any) -> None:
    validate_camera_payload_ui(RosCameraPayload)
    RosCameraPayload.model_rebuild(raise_errors=True)
    payload = RosCameraPayload(host="robot.local", port=9091, topic="/wrist/image_raw")
    camera = definition.camera_builder(
        SimpleNamespace(
            type=definition.type,
            fingerprint={"host": "robot.local", "port": 9091, "topic": "/wrist/image_raw"},
            payload=payload,
        )
    )
    assert isinstance(camera, Camera)
    assert isinstance(camera, RosCamera)
    assert not camera.is_connected
    assert camera._ros is None
    assert camera._explicit_message_type is None
    assert camera.device_id == "rosbridge://robot.local:9091/wrist/image_raw"
    config = Config.from_instance(camera)
    rebuilt = config.instantiate()
    assert isinstance(rebuilt, RosCamera)
    assert rebuilt.device_id == camera.device_id
    assert Config.from_instance(rebuilt) == config
    assert definition.probe is None


def test_camera_builder_preserves_explicit_message_type_and_dict_payload() -> None:
    (definition,) = _camera_definitions()
    camera = definition.camera_builder(
        SimpleNamespace(
            type=definition.type,
            fingerprint={"topic": "/cam/image_raw/compressed"},
            payload={
                "topic": "/cam/image_raw/compressed",
                "message_type": "sensor_msgs/CompressedImage",
                "use_compressed": False,
                "connect_timeout": 4.5,
            },
        )
    )
    assert isinstance(camera, RosCamera)
    assert camera._explicit_message_type == "sensor_msgs/CompressedImage"
    assert camera._use_compressed is False
    assert camera._connect_timeout == 4.5


@pytest.mark.parametrize("kwargs", [
    {},
    {"topic": ""},
    {"topic": "/"},
    {"topic": "///"},
    {"topic": "relative/topic"},
    {"topic": "/camera/image raw"},
    {"topic": "/cam/image_raw", "host": "ws://localhost"},
    {"topic": "/cam/image_raw", "port": 0},
    {"topic": "/cam/image_raw", "port": 65536},
    {"topic": "/cam/image_raw", "connect_timeout": 0},
    {"topic": "/cam/image_raw", "connect_timeout": float("nan")},
    {"topic": "/cam/image_raw", "message_type": "std_msgs/String"},
])
def test_camera_payload_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RosCameraPayload(**kwargs)
