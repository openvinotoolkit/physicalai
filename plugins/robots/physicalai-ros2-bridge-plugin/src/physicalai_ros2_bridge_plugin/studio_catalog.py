# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generic ROS 2 robot and camera catalog definitions for Studio."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, cast

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    RobotCatalogDefinition,
    camera_field_ui,
    camera_payload_ui,
    robot_field_ui,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from physicalai_ros2_bridge_plugin.camera import RosCamera
from physicalai_ros2_bridge_plugin.robot import RosRobot, RosRobotCommandMessageType

if TYPE_CHECKING:
    from typing import Any

    from physicalai_studio_plugin import (
        CatalogCamera,
        CatalogRegistry,
        CatalogRobot,
        CatalogRobotFactory,
    )

RosCameraTransportMode = Literal["auto", "sensor_msgs/Image", "sensor_msgs/CompressedImage"]

_JointName = Annotated[str, Field(min_length=1, pattern=r"\S")]
_Topic = Annotated[str, Field(pattern=r"^/\S*[^\s/]\S*$")]
_ROBOT_ADVANCED = cast("dict[str, Any]", robot_field_ui({"advanced_configuration": True}))
_CAMERA_ADVANCED = cast("dict[str, Any]", camera_field_ui({"advanced_configuration": True}))


def _validate_host(value: str) -> str:
    if not value.strip() or any(char in value for char in "/\\?#@"):
        msg = "host must be a hostname or IP address, not a URL."
        raise ValueError(msg)
    return value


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
    connect_timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False, json_schema_extra=_ROBOT_ADVANCED)
    observation_timeout: float = Field(default=5.0, gt=0, allow_inf_nan=False, json_schema_extra=_ROBOT_ADVANCED)

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        return _validate_host(value)

    @field_validator("joint_order")
    @classmethod
    def _validate_joints(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            msg = "Joint names must be unique."
            raise ValueError(msg)
        return value


class RosCameraPayload(BaseModel):
    """Rosbridge endpoint and image topic configuration persisted by Studio."""

    host: str = Field(default="localhost", title="Rosbridge host", min_length=1)
    port: int = Field(default=9090, title="Rosbridge port", ge=1, le=65535)
    topic: _Topic = Field(
        title="Image topic",
        description="Absolute ROS image topic, e.g. /camera/image_raw.",
    )
    use_compressed: bool = Field(
        default=True,
        title="Prefer compressed transport",
        description="Subscribe to <topic>/compressed when message type is automatic and available.",
    )
    message_type: RosCameraTransportMode = Field(
        default="auto",
        title="Message type",
        description="Use 'auto' to auto-detect raw vs. compressed transport, or force a specific ROS message type.",
        json_schema_extra=_CAMERA_ADVANCED,
    )
    connect_timeout: float = Field(
        default=10.0,
        gt=0,
        allow_inf_nan=False,
        title="Connect timeout (s)",
        json_schema_extra=_CAMERA_ADVANCED,
    )

    model_config = ConfigDict(
        json_schema_extra=cast(
            "dict[str, Any]",
            camera_payload_ui(
                [
                    {"kind": "field", "name": "host", "fingerprint_key": "host"},
                    {"kind": "field", "name": "port", "fingerprint_key": "port"},
                    {"kind": "field", "name": "topic", "fingerprint_key": "topic"},
                    {"kind": "field", "name": "use_compressed"},
                    {"kind": "field", "name": "message_type"},
                    {"kind": "field", "name": "connect_timeout"},
                ],
                form_defaults={"topic": ""},
            ),
        ),
    )

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        return _validate_host(value)


async def _build_robot(  # noqa: RUF029 - Studio requires async builders; construction performs no I/O
    robot: CatalogRobot[RosRobotPayload], _factory: CatalogRobotFactory
) -> RosRobot:
    return RosRobot(**robot.payload.model_dump(), role="leader" if robot.type == "ROS2_Leader" else "follower")


def _build_camera(camera: CatalogCamera[RosCameraPayload]) -> RosCamera:
    """Build an unconnected ROS 2 camera; Studio adds shared transport separately.

    Returns:
        An unshared Runtime :class:`RosCamera` for Studio to own and wrap.
    """
    payload = camera.payload
    if not isinstance(payload, RosCameraPayload):
        payload = RosCameraPayload.model_validate(payload)
    return RosCamera(
        topic=payload.topic,
        host=payload.host,
        port=payload.port,
        message_type=None if payload.message_type == "auto" else payload.message_type,
        use_compressed=payload.use_compressed,
        connect_timeout=payload.connect_timeout,
    )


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


def _camera_definitions() -> list[CameraCatalogDefinition[RosCameraPayload]]:
    return [
        CameraCatalogDefinition[RosCameraPayload](
            type="ROS2_Camera",
            display_name="ROS 2 Camera (rosbridge)",
            camera_builder=_build_camera,
            camera_payload=RosCameraPayload,
        ),
    ]


def register_physicalai_studio_plugin(registry: CatalogRegistry) -> None:
    """Register generic ROS 2 robot and camera types with Studio."""
    for definition in _definitions():
        registry.register_robot(definition)
    for definition in _camera_definitions():
        registry.register_camera(definition)
