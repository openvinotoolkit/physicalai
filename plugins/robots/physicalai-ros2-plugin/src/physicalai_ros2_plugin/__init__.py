# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 - public adapters are lazily imported

"""ROS 2 plugin for PhysicalAI.

Exposes ``RosRobot`` (a rosbridge-based Robot adapter, via ``roslibpy``) that
reads ``sensor_msgs/JointState`` and publishes joint commands, and
``RosCamera`` (a rosbridge-based Camera adapter) that reads
``sensor_msgs/Image`` or ``sensor_msgs/CompressedImage`` topics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai_ros2_plugin._urdf import get_urdf_path as get_urdf_path

if TYPE_CHECKING:
    from physicalai_ros2_plugin.camera import RosCamera as RosCamera
    from physicalai_ros2_plugin.robot import RosRobot as RosRobot
    from physicalai_ros2_plugin.robot import (
        RosRobotObservation as RosRobotObservation,
    )

__all__ = [
    "RosCamera",
    "RosRobot",
    "RosRobotObservation",
    "get_urdf_path",
]


def __getattr__(name: str) -> object:
    if name == "RosRobot":
        from physicalai_ros2_plugin.robot import RosRobot

        return RosRobot
    if name == "RosRobotObservation":
        from physicalai_ros2_plugin.robot import RosRobotObservation

        return RosRobotObservation
    if name == "RosCamera":
        from physicalai_ros2_plugin.camera import RosCamera

        return RosCamera
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
