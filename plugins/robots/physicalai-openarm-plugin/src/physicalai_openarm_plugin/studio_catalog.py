# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: DOC201, RUF029

"""Physical AI Studio catalog definitions for direct OpenArm control."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from physicalai_studio_plugin import (
    CatalogRobotFactory,
    PayloadContainer,
    PortScanner,
    RobotAdapterOptions,
    RobotAsset,
    RobotCatalogDefinition,
    RobotProbe,
    SerialPortInfo,
    robot_field_ui,
)
from pydantic import BaseModel, Field, model_validator

from physicalai_openarm_plugin import get_urdf_path
from physicalai_openarm_plugin.bimanual import BimanualOpenArmFollower, BimanualOpenArmLeader
from physicalai_openarm_plugin.constants import (
    DEFAULT_GRIPPER_POSITION_KP,
    GRIPPER_MAX_OPENING_DEG,
    OPENARM_JOINT_ORDER,
)
from physicalai_openarm_plugin.openarm import OpenArmFollower, OpenArmLeader

if TYPE_CHECKING:
    from typing import Protocol

    from physicalai.robot.interface import Robot as PhysicalAIRobot

    class _RobotCatalogRegistry(Protocol):
        def register_robot(self, definition: RobotCatalogDefinition) -> None: ...


# Canonical joint names in motor order: joint N drives URDF ``openarm_jointN`` (``openarm_<side>_jointN``),
# which Studio sets to ``radians(degrees)``. The gripper drives the URDF's virtual ``gripper_joint`` in motor
# degrees the same way; both fingers mimic it, turning 45 degrees while the motor turns 65 (see the URDF).
_ARM_JOINTS = OPENARM_JOINT_ORDER[:-1]

_SINGLE_JOINT_MAP = {
    **{f"{name}.pos": [f"openarm_joint{index}"] for index, name in enumerate(_ARM_JOINTS, start=1)},
    "gripper.pos": ["openarm_gripper_joint"],
}
_BIMANUAL_JOINT_MAP = {
    f"{side}_{name}.pos": [f"openarm_{side}_joint{index}"]
    for side in ("left", "right")
    for index, name in enumerate(_ARM_JOINTS, start=1)
}
_BIMANUAL_JOINT_MAP.update({f"{side}_gripper.pos": [f"openarm_{side}_gripper_joint"] for side in ("left", "right")})

WRIST_CAMERAS_ENV = "PHYSICALAI_OPENARM_WRIST_CAMERAS"
"""``none`` (default): the stock arms; ``d405``: draw a RealSense D405 on its printed mount on each hand."""


def _urdf_suffix() -> str:
    choice = (os.environ.get(WRIST_CAMERAS_ENV) or "none").strip().lower()
    if choice not in {"d405", "none"}:
        warnings.warn(
            f"{WRIST_CAMERAS_ENV}={choice!r} is neither 'd405' nor 'none'; drawing the stock arms", stacklevel=2
        )
        choice = "none"
    return "_d405" if choice == "d405" else ""


_SUFFIX = _urdf_suffix()
# A single arm is drawn as a right arm: Studio picks one model per robot type, and the left arm is its mirror
# image (``openarm_left.urdf``), with joints 1 and 6 and the gripper turning the other way.
_SINGLE_ASSET = RobotAsset(
    urdf_relative_path=Path(f"openarm/openarm_right{_SUFFIX}.urdf"),
    packages={"openarm": Path("openarm")},
    joint_map=_SINGLE_JOINT_MAP,
    root_resolver=get_urdf_path,
)
_BIMANUAL_ASSET = RobotAsset(
    urdf_relative_path=Path(f"openarm/openarm_bimanual{_SUFFIX}.urdf"),
    packages={"openarm": Path("openarm")},
    joint_map=_BIMANUAL_JOINT_MAP,
    root_resolver=get_urdf_path,
)


class OpenArmPayload(BaseModel):
    """Direct OpenArm SocketCAN or experimental Damiao USB-CAN settings."""

    port: str
    side: Literal["left", "right"] | None = None
    can_adapter: Literal["socketcan", "damiao"] = Field(  # pyrefly: ignore [no-matching-overload]
        default="socketcan",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    dm_serial_baud: int = Field(  # pyrefly: ignore [no-matching-overload]
        default=921_600,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    use_can_fd: bool = Field(  # pyrefly: ignore [no-matching-overload]
        default=True,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    can_bitrate: int = Field(  # pyrefly: ignore [no-matching-overload]
        default=1_000_000,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    can_data_bitrate: int = Field(  # pyrefly: ignore [no-matching-overload]
        default=5_000_000,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    disable_torque_on_disconnect: bool = Field(  # pyrefly: ignore [no-matching-overload]
        default=True,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    max_relative_target: float | None = Field(  # pyrefly: ignore [no-matching-overload]
        default=None,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    gripper_position_kp: float = Field(  # pyrefly: ignore [no-matching-overload]
        default=DEFAULT_GRIPPER_POSITION_KP,
        ge=0.0,
        description="Follower gripper position gain; higher grips harder and heats the gripper motor more.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    gripper_max_opening_deg: float = Field(  # pyrefly: ignore [no-matching-overload]
        default=GRIPPER_MAX_OPENING_DEG,
        gt=0.0,
        le=GRIPPER_MAX_OPENING_DEG,
        description="Widest follower gripper opening in degrees (65 = full range); wider targets are clipped.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )

    @model_validator(mode="after")
    def _validate_follower_configuration(self) -> Self:
        if not self.port:
            msg = "port must be a non-empty SocketCAN interface name"
            raise ValueError(msg)
        return self


class BimanualOpenArmPayload(BaseModel):
    """Direct bimanual OpenArm SocketCAN or experimental Damiao USB-CAN settings."""

    left_port: str
    right_port: str
    can_adapter: Literal["socketcan", "damiao"] = Field(  # pyrefly: ignore [no-matching-overload]
        default="socketcan",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    dm_serial_baud: int = Field(  # pyrefly: ignore [no-matching-overload]
        default=921_600,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    use_can_fd: bool = Field(  # pyrefly: ignore [no-matching-overload]
        default=True,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    can_bitrate: int = Field(  # pyrefly: ignore [no-matching-overload]
        default=1_000_000,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    can_data_bitrate: int = Field(  # pyrefly: ignore [no-matching-overload]
        default=5_000_000,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    disable_torque_on_disconnect: bool = Field(  # pyrefly: ignore [no-matching-overload]
        default=True,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    max_relative_target: float | None = Field(  # pyrefly: ignore [no-matching-overload]
        default=None,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    gripper_position_kp: float = Field(  # pyrefly: ignore [no-matching-overload]
        default=DEFAULT_GRIPPER_POSITION_KP,
        ge=0.0,
        description="Gripper position gain of both arms; higher grips harder and heats the gripper motors more.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    gripper_max_opening_deg: float = Field(  # pyrefly: ignore [no-matching-overload]
        default=GRIPPER_MAX_OPENING_DEG,
        gt=0.0,
        le=GRIPPER_MAX_OPENING_DEG,
        description="Widest gripper opening of both arms in degrees (65 = full range); wider targets are clipped.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )

    @model_validator(mode="after")
    def _validate_ports(self) -> Self:
        if not self.left_port or not self.right_port:
            msg = "left_port and right_port must be non-empty SocketCAN interface names"
            raise ValueError(msg)
        if self.left_port == self.right_port:
            msg = "left_port and right_port must be distinct"
            raise ValueError(msg)
        return self


class KerLeaderPayload(BaseModel):
    """KER exoskeleton leader settings for bimanual OpenArm teleoperation."""

    transport: Literal["usb", "serial"] = "usb"
    port: str = Field(  # pyrefly: ignore [no-matching-overload]
        default="/dev/ttyACM0",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    use_hampel: bool = Field(  # pyrefly: ignore [no-matching-overload]
        default=False,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )


class OpenArmProbe(RobotProbe[OpenArmPayload | BimanualOpenArmPayload | KerLeaderPayload]):
    """SocketCAN cannot be safely auto-discovered through Studio's serial scanner."""

    async def discover(self, manager: PortScanner) -> list[SerialPortInfo]:
        """Return no serial devices for direct SocketCAN hardware."""
        _ = self, manager
        return []

    async def identify(
        self,
        payload: OpenArmPayload | BimanualOpenArmPayload | KerLeaderPayload,
        manager: object | None = None,
        joint: str | None = None,
    ) -> None:
        """Do not send motion commands as a catalog identify action."""
        _ = self, payload, manager, joint

    async def is_online(
        self,
        payload: OpenArmPayload | BimanualOpenArmPayload | KerLeaderPayload,
        manager: object | None = None,
    ) -> bool:
        """Require explicit connection validation rather than probing live motors."""
        _ = self, payload, manager
        return False


_PROBE = OpenArmProbe()


async def _build_single(
    robot: PayloadContainer[OpenArmPayload],
    factory: CatalogRobotFactory,
    *,
    role: Literal["follower", "leader"],
) -> PhysicalAIRobot:
    _ = factory
    payload = OpenArmPayload.model_validate(robot.payload)
    shared = {
        "can_adapter": payload.can_adapter,
        "dm_serial_baud": payload.dm_serial_baud,
        "use_can_fd": payload.use_can_fd,
        "can_bitrate": payload.can_bitrate,
        "can_data_bitrate": payload.can_data_bitrate,
    }
    if role == "leader":
        return OpenArmLeader(payload.port, **shared)
    if payload.side is None:
        msg = "OpenArm follower requires side='left' or side='right' for safety limits"
        raise ValueError(msg)
    return OpenArmFollower(
        payload.port,
        side=payload.side,
        disable_torque_on_disconnect=payload.disable_torque_on_disconnect,
        max_relative_target=payload.max_relative_target,
        gripper_position_kp=payload.gripper_position_kp,
        gripper_max_opening_deg=payload.gripper_max_opening_deg,
        **shared,
    )


async def _build_follower(robot: PayloadContainer[OpenArmPayload], factory: CatalogRobotFactory) -> PhysicalAIRobot:
    return await _build_single(robot, factory, role="follower")


async def _build_leader(robot: PayloadContainer[OpenArmPayload], factory: CatalogRobotFactory) -> PhysicalAIRobot:
    return await _build_single(robot, factory, role="leader")


async def _build_bimanual_follower(
    robot: PayloadContainer[BimanualOpenArmPayload],
    factory: CatalogRobotFactory,
) -> PhysicalAIRobot:
    _ = factory
    payload = BimanualOpenArmPayload.model_validate(robot.payload)
    shared = {
        "can_adapter": payload.can_adapter,
        "dm_serial_baud": payload.dm_serial_baud,
        "use_can_fd": payload.use_can_fd,
        "can_bitrate": payload.can_bitrate,
        "can_data_bitrate": payload.can_data_bitrate,
    }
    return BimanualOpenArmFollower(
        OpenArmFollower(
            payload.left_port,
            side="left",
            disable_torque_on_disconnect=payload.disable_torque_on_disconnect,
            max_relative_target=payload.max_relative_target,
            gripper_position_kp=payload.gripper_position_kp,
            gripper_max_opening_deg=payload.gripper_max_opening_deg,
            **shared,
        ),
        OpenArmFollower(
            payload.right_port,
            side="right",
            disable_torque_on_disconnect=payload.disable_torque_on_disconnect,
            max_relative_target=payload.max_relative_target,
            gripper_position_kp=payload.gripper_position_kp,
            gripper_max_opening_deg=payload.gripper_max_opening_deg,
            **shared,
        ),
    )


async def _build_bimanual_leader(
    robot: PayloadContainer[KerLeaderPayload],
    factory: CatalogRobotFactory,
) -> PhysicalAIRobot:
    _ = factory
    payload = KerLeaderPayload.model_validate(robot.payload)
    return BimanualOpenArmLeader(transport=payload.transport, port=payload.port, use_hampel=payload.use_hampel)


def _definitions() -> list[RobotCatalogDefinition]:
    return [
        RobotCatalogDefinition(
            type="OpenArm_Follower",
            display_name="OpenArm Follower",
            role="follower",
            robot_builder=_build_follower,
            robot_payload=OpenArmPayload,
            asset=_SINGLE_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=True, external_effort_gain=None),
            probe=_PROBE,
        ),
        RobotCatalogDefinition(
            type="OpenArm_Leader",
            display_name="OpenArm Leader",
            role="leader",
            robot_builder=_build_leader,
            robot_payload=OpenArmPayload,
            asset=_SINGLE_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=True, external_effort_gain=None),
            probe=_PROBE,
        ),
        RobotCatalogDefinition(
            type="BimanualOpenArm_Follower",
            display_name="Bimanual OpenArm Follower",
            role="follower",
            robot_builder=_build_bimanual_follower,
            robot_payload=BimanualOpenArmPayload,
            asset=_BIMANUAL_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=True, external_effort_gain=None),
            probe=_PROBE,
        ),
        RobotCatalogDefinition(
            type="BimanualOpenArm_Leader",
            display_name="Bimanual OpenArm Leader",
            role="leader",
            robot_builder=_build_bimanual_leader,
            robot_payload=KerLeaderPayload,
            asset=_BIMANUAL_ASSET,
            # The KER device reports angles only, no joint velocities.
            adapter_options=RobotAdapterOptions(include_velocities=False, external_effort_gain=None),
            probe=_PROBE,
        ),
    ]


def register_physicalai_studio_plugin(registry: _RobotCatalogRegistry) -> None:
    """Register direct OpenArm follower and leader definitions with Studio."""
    for definition in _definitions():
        registry.register_robot(definition)
