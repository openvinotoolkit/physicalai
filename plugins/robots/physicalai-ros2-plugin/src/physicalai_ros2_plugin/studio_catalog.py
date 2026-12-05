# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generic ROS 2 leader and follower catalog definitions for Studio."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Protocol, cast

from physicalai_studio_plugin import RobotCatalogDefinition, robot_field_ui
from pydantic import BaseModel, Field, field_validator

from physicalai_ros2_plugin.robot import RosRobot, RosRobotCommandMessageType

if TYPE_CHECKING:
    from typing import Any

    from physicalai_studio_plugin import CatalogRobot, CatalogRobotFactory

_JointName = Annotated[str, Field(min_length=1, pattern=r"\S")]
_Topic = Annotated[str, Field(pattern=r"^/\S+$")]
_ADVANCED = cast("dict[str, Any]", robot_field_ui({"advanced_configuration": True}))


class RosRobotPayload(BaseModel):
    """Connection and joint configuration persisted by Studio."""

    host: str = Field(default="localhost", title="Rosbridge host", min_length=1)
    port: int = Field(default=9090, title="Rosbridge port", ge=1, le=65535)
    joint_order: list[_JointName] = Field(
        min_length=1, title="Joint order", description="ROS joint names in policy observation/action order."
    )
    joint_states_topic: _Topic = Field(default="/joint_states", title="Joint states topic")
    command_topic: _Topic = Field(
        default="/joint_trajectory_controller/joint_trajectory", title="Position command topic"
    )
    command_message_type: RosRobotCommandMessageType = Field(
        default="trajectory_msgs/JointTrajectory",
        title="Command message type",
        description="The controller must interpret commands as joint positions, not velocities or torques.",
    )
    connect_timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False, json_schema_extra=_ADVANCED)
    observation_timeout: float = Field(default=5.0, gt=0, allow_inf_nan=False, json_schema_extra=_ADVANCED)

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        if not value.strip() or any(char in value for char in "/\\?#@"):
            msg = "host must be a hostname or IP address, not a URL."
            raise ValueError(msg)
        return value

    @field_validator("joint_order")
    @classmethod
    def _validate_joints(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            msg = "Joint names must be unique."
            raise ValueError(msg)
        return value


async def _build_robot(  # noqa: RUF029 - Studio requires async builders; construction performs no I/O
    robot: CatalogRobot[RosRobotPayload], _factory: CatalogRobotFactory
) -> RosRobot:
    return RosRobot(**robot.payload.model_dump(), role="leader" if robot.type == "ROS2_Leader" else "follower")


class _RobotCatalogRegistry(Protocol):
    def register_robot(self, definition: RobotCatalogDefinition[RosRobotPayload]) -> None: ...


def _definitions() -> list[RobotCatalogDefinition[RosRobotPayload]]:
    return [
        RobotCatalogDefinition[RosRobotPayload](
            type="ROS2_Follower",
            display_name="ROS 2 Follower (rosbridge)",
            role="follower",
            robot_builder=_build_robot,
            robot_payload=RosRobotPayload,
        ),
        RobotCatalogDefinition[RosRobotPayload](
            type="ROS2_Leader",
            display_name="ROS 2 Leader (rosbridge)",
            role="leader",
            robot_builder=_build_robot,
            robot_payload=RosRobotPayload,
        ),
    ]


def register_physicalai_studio_plugin(registry: _RobotCatalogRegistry) -> None:
    """Register generic ROS 2 position-control and read-only robot types."""
    for definition in _definitions():
        registry.register_robot(definition)
