# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Studio catalog plugin for Physical AI Studio.

Exposes :func:`register_physicalai_studio_plugin` as the entry-point callable
for the ``physicalai.studio.catalog_plugins`` group.
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from loguru import logger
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
    robot_payload_ui,
)
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

import physicalai_franka_plugin
from physicalai_franka_plugin import (
    BimanualFrankaFR3,
    BimanualGelloLeader,
    FrankaFR3,
    GelloLeader,
    get_urdf_path,
)
from physicalai_franka_plugin.constants import (
    FR3_GRIPPER_WIDTH_RANGE_M,
    FR3_HOME_POSE_DEG,
    FR3_JOINT_ORDER,
    fr3_home_pose_deg,
    fr3_joint_limits_deg,
    validate_auto_home,
)
from physicalai_franka_plugin.gello import validate_gello_ports
from physicalai_franka_plugin.robot import MAX_CPU, unavailable_cpus

if TYPE_CHECKING:
    from typing import Protocol

    from physicalai.robot.interface import Robot as PhysicalAIRobot

    class _RobotCatalogRegistry(Protocol):
        def register_robot(self, definition: RobotCatalogDefinition) -> None: ...


# The control unit's web interface (Desk). FCI listens on TCP 1337, but a status
# check polled by the UI should not open connections on the robot's control port.
_DESK_PORT = 443

_DEFAULT_HOME_POSE = ", ".join(f"{angle:g}" for angle in FR3_HOME_POSE_DEG)
_HOME_POSE_DESCRIPTION = (
    "Joint angles in degrees for joints 1 to 7, separated by commas. Studio moves the arm here when "
    "Auto-home is on and teleoperation is switched off. Leave empty for no home pose."
)
_AUTO_HOME_DESCRIPTION = (
    "Whether Auto-home starts switched on in a session with this robot. It can still be switched "
    "in the session, next to Teleoperate. Needs a home pose."
)
_OPEN_GRIPPER_ON_HOME_DESCRIPTION = (
    "Open the gripper during Send To Home Pose and Auto-home. A held object may drop along the path. "
    "Homing continues if opening fails. "
    "Turn off to keep the last gripper command."
)
_CONTROL_CPU_DESCRIPTION = (
    "CPU affinity for the arm's 1 kHz control loop. Specify a single core (5), "
    "a comma-separated list (5,6,7,8), or a range (5-8). Leave empty for unrestricted scheduling."
)


def _control_cpu_text(value: object) -> object:
    """Read a control CPU saved as a number, or as nothing, as the form's text.

    Returns:
        The number as text, an empty string for ``None``, otherwise the value as it is.
    """
    if value is None:
        return ""
    return str(value) if isinstance(value, int) else value


def _cpu_range(part: str) -> range:
    """Read one entry of the form's control CPUs: a core number, or a range of them like ``5-8``.

    Returns:
        The cores it names.

    Raises:
        ValueError: If it is neither, or names a core beyond ``MAX_CPU``.
    """
    bounds = [bound.strip() for bound in part.split("-")]
    if not all(bound.isascii() and bound.isdecimal() for bound in bounds):
        raise ValueError(part)
    first, *rest = map(int, bounds)
    last = rest[0] if rest else first
    if len(rest) > 1 or first > last or last > MAX_CPU:
        raise ValueError(part)
    return range(first, last + 1)


def _parse_control_cpus(value: str) -> list[int] | None:
    """Read the form's control CPUs; an empty value means the control loop is not pinned.

    Returns:
        The core numbers in ascending order, or ``None``.

    Raises:
        ValueError: If the value is not core numbers and ranges separated by commas.
    """
    if not value.strip():
        return None
    try:
        return sorted({core for part in value.split(",") for core in _cpu_range(part)})
    except ValueError as exc:
        msg = "Control CPU must be core numbers or ranges separated by commas, like '24', '5,6,7,8' or '5-8'"
        raise ValueError(msg) from exc


async def _check_pinnable_cpus(*groups: list[int] | None) -> None:
    """Check all requested cores in one background operation.

    Raises:
        ValueError: If this process may not run on one of them.
    """
    cpus = {cpu for group in groups if group for cpu in group}
    if not cpus:
        return
    unusable = await asyncio.to_thread(unavailable_cpus, cpus)
    if unusable:
        msg = (
            f"The control loop cannot be pinned to CPU {', '.join(map(str, unusable))}: Studio may not run there. "
            "Choose other cores, or leave Control CPU empty."
        )
        raise ValueError(msg)


def _parse_home_pose(value: str) -> list[float] | None:
    """Read the form's home pose; an empty value means the robot has none.

    Returns:
        Seven joint angles in degrees, or ``None``.

    Raises:
        ValueError: If the value is not seven joint angles within the joint limits.
    """
    if not value.strip():
        return None
    try:
        angles = [float(angle) for angle in value.split(",")]
    except ValueError as exc:
        msg = f"The home pose must be joint angles in degrees separated by commas, like {_DEFAULT_HOME_POSE!r}"
        raise ValueError(msg) from exc
    return fr3_home_pose_deg(angles, fr3_joint_limits_deg()).tolist()


_FRANKA_FR3_TO_URDF: dict[str, list[str]] = {
    "fr3_joint1.pos": ["fr3_joint1"],
    "fr3_joint2.pos": ["fr3_joint2"],
    "fr3_joint3.pos": ["fr3_joint3"],
    "fr3_joint4.pos": ["fr3_joint4"],
    "fr3_joint5.pos": ["fr3_joint5"],
    "fr3_joint6.pos": ["fr3_joint6"],
    "fr3_joint7.pos": ["fr3_joint7"],
    "gripper.pos": [],
}

_BIMANUAL_FRANKA_FR3_TO_URDF: dict[str, list[str]] = {
    f"left_{driver_name}": [f"left_{urdf_name}" for urdf_name in urdf_names]
    for driver_name, urdf_names in _FRANKA_FR3_TO_URDF.items()
} | {
    f"right_{driver_name}": [f"right_{urdf_name}" for urdf_name in urdf_names]
    for driver_name, urdf_names in _FRANKA_FR3_TO_URDF.items()
}


def _reject_boolean_factor(value: object) -> object:
    if isinstance(value, bool):
        msg = "dynamics_factor must be a number, not a boolean."
        raise ValueError(msg)  # noqa: TRY004 - Pydantic wraps ValueError, not TypeError.
    return value


_DynamicsFactor = Annotated[float, Field(gt=0.0, le=1.0), BeforeValidator(_reject_boolean_factor)]


def _get_franka_urdf_root() -> Path:
    configured_root = get_urdf_path()
    if configured_root.exists():
        return configured_root
    plugin_package_root = Path(physicalai_franka_plugin.__file__).resolve().parent
    site_packages_urdf_root = plugin_package_root.parent / "urdf"
    if site_packages_urdf_root.exists():
        logger.warning(
            "Franka plugin get_urdf_path() returned missing path={}; falling back to {}",
            configured_root,
            site_packages_urdf_root,
        )
        return site_packages_urdf_root
    return configured_root


_FRANKA_FR3_ASSET = RobotAsset(
    urdf_relative_path=Path("franka_description/urdf/fr3.urdf"),
    packages={"franka_description": Path("franka_description")},
    joint_map=_FRANKA_FR3_TO_URDF,
    root_resolver=_get_franka_urdf_root,
)

_BIMANUAL_FRANKA_FR3_ASSET = RobotAsset(
    urdf_relative_path=Path("franka_description/urdf/fr3_bimanual.urdf"),
    packages={"franka_description": Path("franka_description")},
    joint_map=_BIMANUAL_FRANKA_FR3_TO_URDF,
    root_resolver=_get_franka_urdf_root,
)

_BIMANUAL_GELLO_TO_URDF: dict[str, list[str]] = {
    **{f"left_{name}.pos": [f"left_joint_{index}"] for index, name in enumerate(FR3_JOINT_ORDER)},
    "left_gripper.pos": ["left_gripper"],
    **{f"right_{name}.pos": [f"right_joint_{index}"] for index, name in enumerate(FR3_JOINT_ORDER)},
    "right_gripper.pos": ["right_gripper"],
}

_BIMANUAL_GELLO_ASSET = RobotAsset(
    urdf_relative_path=Path("gello_duo/urdf/gello_duo.urdf"),
    packages={"gello_duo": Path("gello_duo")},
    joint_map=_BIMANUAL_GELLO_TO_URDF,
    root_resolver=_get_franka_urdf_root,
)

_GELLO_TO_URDF: dict[str, list[str]] = {
    **{f"{name}.pos": [f"joint_{index}"] for index, name in enumerate(FR3_JOINT_ORDER)},
    "gripper.pos": ["gripper"],
}

_GELLO_ASSET = RobotAsset(
    urdf_relative_path=Path("gello_fr3/urdf/gello_fr3.urdf"),
    packages={"gello_fr3": Path("gello_fr3")},
    joint_map=_GELLO_TO_URDF,
    root_resolver=_get_franka_urdf_root,
)


class FrankaFR3Payload(BaseModel):
    """Connection payload for a Franka Research 3 follower arm."""

    connection_string: str = Field(
        default="",
        title="Robot host",
        description="IP address or hostname of the Franka Research 3 control unit.",
    )
    gripper_enabled: bool = Field(
        default=True,
        description=(
            "Include the Franka Hand gripper in the action/observation layout. Requires a "
            "Franka Hand to report its width before connection. Disable for arm-only operation."
        ),
    )
    realtime_config: Literal["kEnforce", "kIgnore"] = Field(  # pyrefly: ignore[no-matching-overload]
        default="kEnforce",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    goal_time: float = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.1,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    dynamics_factor: _DynamicsFactor = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.7,
        description=(
            "Fraction of the FR3 velocity, acceleration and jerk limits the arm may use, "
            "above 0 and up to 1. Higher values follow the leader faster."
        ),
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    auto_recover_on_error: bool = Field(  # pyrefly: ignore[no-matching-overload]
        default=True,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    gripper_speed_m_s: float = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.05,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    home_pose: str = Field(  # pyrefly: ignore[no-matching-overload]
        default=_DEFAULT_HOME_POSE,
        description=_HOME_POSE_DESCRIPTION,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    auto_home: bool = Field(  # pyrefly: ignore[no-matching-overload]
        default=False,
        title="Auto-home by default",
        description=_AUTO_HOME_DESCRIPTION,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )
    open_gripper_on_home: bool = Field(  # pyrefly: ignore[no-matching-overload]
        default=True,
        title="Open gripper while homing",
        description=_OPEN_GRIPPER_ON_HOME_DESCRIPTION,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    control_cpu: str = Field(  # pyrefly: ignore[no-matching-overload]
        default="",
        title="Control CPU",
        description=_CONTROL_CPU_DESCRIPTION,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),  # pyrefly: ignore[bad-typed-dict-key]
    )

    model_config = ConfigDict(
        json_schema_extra=robot_payload_ui(  # pyrefly: ignore[bad-argument-type]
            [
                {
                    "kind": "connection",
                    "label": "Robot control unit",
                    "description": "Enter the FCI hostname or IP address of the control unit.",
                    "device_discovery": False,
                    "manual_entry": True,
                    "bind": {"connection": "connection_string"},
                },
            ],
        ),
    )

    @field_validator("home_pose")
    @classmethod
    def _check_home_pose(cls, value: str) -> str:
        _parse_home_pose(value)
        return value

    @field_validator("control_cpu", mode="before")
    @classmethod
    def _read_control_cpu(cls, value: object) -> object:
        return _control_cpu_text(value)

    @field_validator("control_cpu")
    @classmethod
    def _check_control_cpu(cls, value: str) -> str:
        _parse_control_cpus(value)
        return value

    @model_validator(mode="after")
    def _validate_configuration(self) -> Self:
        validate_auto_home(self.auto_home, has_pose=bool(self.home_pose.strip()))
        if not self.connection_string:
            msg = "connection_string (robot host) must be provided"
            raise ValueError(msg)
        return self


class BimanualFrankaFR3Payload(BaseModel):
    """Connection payload for a left/right pair of Franka FR3 followers."""

    left_host: str = Field(..., title="Left robot host")
    right_host: str = Field(..., title="Right robot host")
    gripper_enabled: bool = Field(
        default=True,
        description="Require initial width feedback from both Franka Hands. Disable for arm-only operation.",
    )
    realtime_config: Literal["kEnforce", "kIgnore"] = Field(  # pyrefly: ignore[no-matching-overload]
        default="kEnforce", json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )
    goal_time: float = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.1, json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )
    dynamics_factor: _DynamicsFactor = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.7,
        description=(
            "Fraction of the FR3 velocity, acceleration and jerk limits each arm may use, "
            "above 0 and up to 1. Higher values follow the leader faster."
        ),
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    auto_recover_on_error: bool = Field(  # pyrefly: ignore[no-matching-overload]
        default=True, json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )
    gripper_speed_m_s: float = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.05, json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )
    home_pose: str = Field(  # pyrefly: ignore[no-matching-overload]
        default=_DEFAULT_HOME_POSE,
        description=f"{_HOME_POSE_DESCRIPTION} Both arms use the same pose.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    auto_home: bool = Field(  # pyrefly: ignore[no-matching-overload]
        default=False,
        title="Auto-home by default",
        description=_AUTO_HOME_DESCRIPTION,
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    open_gripper_on_home: bool = Field(  # pyrefly: ignore[no-matching-overload]
        default=True,
        title="Open gripper while homing",
        description=f"{_OPEN_GRIPPER_ON_HOME_DESCRIPTION} Applies to both hands.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    left_control_cpu: str = Field(  # pyrefly: ignore[no-matching-overload]
        default="",
        title="Left control CPU",
        description=f"{_CONTROL_CPU_DESCRIPTION} The two arms must not share a core.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    right_control_cpu: str = Field(  # pyrefly: ignore[no-matching-overload]
        default="",
        title="Right control CPU",
        description=f"{_CONTROL_CPU_DESCRIPTION} The two arms must not share a core.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )

    model_config = ConfigDict(
        json_schema_extra=robot_payload_ui(  # pyrefly: ignore[bad-argument-type]
            [
                {
                    "kind": "connection",
                    "label": "Left robot control unit",
                    "device_discovery": False,
                    "manual_entry": True,
                    "bind": {"connection": "left_host"},
                },
                {
                    "kind": "connection",
                    "label": "Right robot control unit",
                    "device_discovery": False,
                    "manual_entry": True,
                    "bind": {"connection": "right_host"},
                },
            ],
        ),
    )

    @field_validator("home_pose")
    @classmethod
    def _check_home_pose(cls, value: str) -> str:
        _parse_home_pose(value)
        return value

    @field_validator("left_control_cpu", "right_control_cpu", mode="before")
    @classmethod
    def _read_control_cpu(cls, value: object) -> object:
        return _control_cpu_text(value)

    @field_validator("left_control_cpu", "right_control_cpu")
    @classmethod
    def _check_control_cpu(cls, value: str) -> str:
        _parse_control_cpus(value)
        return value

    @model_validator(mode="after")
    def _validate_configuration(self) -> Self:
        validate_auto_home(self.auto_home, has_pose=bool(self.home_pose.strip()))
        if not self.left_host or not self.right_host:
            msg = "Both left_host and right_host must be provided"
            raise ValueError(msg)
        if self.left_host == self.right_host:
            msg = "left_host and right_host must be different"
            raise ValueError(msg)
        left, right = _parse_control_cpus(self.left_control_cpu), _parse_control_cpus(self.right_control_cpu)
        if left and right and set(left) & set(right):
            msg = "left_control_cpu and right_control_cpu must not share a core"
            raise ValueError(msg)
        return self


class BimanualGelloPayload(BaseModel):
    """Serial and calibration configuration for a bimanual GELLO DUO leader."""

    left_port: str = Field(..., title="Left GELLO port")
    right_port: str = Field(..., title="Right GELLO port")
    left_calibration: str | None = Field(  # pyrefly: ignore[no-matching-overload]
        default=None,
        description="Optional GELLO calibration JSON. Leave empty to use the preassembled default.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    right_calibration: str | None = Field(  # pyrefly: ignore[no-matching-overload]
        default=None,
        description="Optional GELLO calibration JSON. Leave empty to use the preassembled default.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    baudrate: int = Field(  # pyrefly: ignore[no-matching-overload]
        default=57_600, json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )
    smoothing: float = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.85, json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )

    model_config = ConfigDict(
        json_schema_extra=robot_payload_ui(  # pyrefly: ignore[bad-argument-type]
            [
                {
                    "kind": "connection",
                    "label": "Left GELLO USB adapter",
                    "device_discovery": True,
                    "manual_entry": True,
                    "bind": {"connection": "left_port"},
                },
                {
                    "kind": "connection",
                    "label": "Right GELLO USB adapter",
                    "device_discovery": True,
                    "manual_entry": True,
                    "bind": {"connection": "right_port"},
                },
            ],
        ),
    )

    @model_validator(mode="after")
    def _require_distinct_ports(self) -> Self:
        validate_gello_ports(self.left_port, self.right_port)
        return self


class GelloPayload(BaseModel):
    """Serial configuration for a preassembled single Franka GELLO leader."""

    port: str = Field(..., title="GELLO USB adapter")
    calibration: str | None = Field(  # pyrefly: ignore[no-matching-overload]
        default=None,
        description="Optional GELLO calibration JSON. Leave empty to use the preassembled default.",
        json_schema_extra=robot_field_ui({"advanced_configuration": True}),
    )
    smoothing: float = Field(  # pyrefly: ignore[no-matching-overload]
        default=0.85, json_schema_extra=robot_field_ui({"advanced_configuration": True})
    )
    model_config = ConfigDict(
        json_schema_extra=robot_payload_ui(  # pyrefly: ignore[bad-argument-type]
            [
                {
                    "kind": "connection",
                    "label": "GELLO USB adapter",
                    "device_discovery": True,
                    "manual_entry": True,
                    "bind": {"connection": "port"},
                },
            ],
        ),
    )


def _desk_reachable(host: str) -> bool:
    if not host:
        return False
    try:
        with socket.create_connection((host, _DESK_PORT), timeout=2.0):
            return True
    except OSError:
        return False


class FrankaFR3Probe(RobotProbe[FrankaFR3Payload | BimanualFrankaFR3Payload]):
    """Check network reachability of single or paired Franka control units."""

    async def discover(self, manager: PortScanner) -> list[SerialPortInfo]:
        """Report no discoverable devices; the FCI is addressed by hostname.

        Returns:
            An empty list — network robot discovery is not supported.
        """
        _ = self, manager
        return []

    async def identify(
        self,
        payload: FrankaFR3Payload | BimanualFrankaFR3Payload,
        manager: PortScanner | None = None,
        joint: str | None = None,
    ) -> None:
        """No visual identify action is supported for the FR3."""
        _ = self, payload, manager, joint

    async def is_online(
        self, payload: FrankaFR3Payload | BimanualFrankaFR3Payload, manager: PortScanner | None = None
    ) -> bool:
        """Report whether all configured control units are reachable on the network.

        This checks the control unit's web interface, not FCI: it does not tell
        whether FCI is activated or the joints are unlocked.

        Returns:
            ``True`` if every host accepts a TCP connection on its web interface port.
        """
        _ = self, manager
        hosts = (
            (payload.left_host, payload.right_host)
            if isinstance(payload, BimanualFrankaFR3Payload)
            else (payload.connection_string,)
        )
        return all(await asyncio.gather(*(asyncio.to_thread(_desk_reachable, host) for host in hosts)))


_FRANKA_FR3_PROBE = FrankaFR3Probe()


def _gello_ports(payload: BimanualGelloPayload | GelloPayload) -> tuple[str, ...]:
    if isinstance(payload, GelloPayload):
        return (payload.port,)
    return (payload.left_port, payload.right_port)


def _device_node(path: str) -> str:
    """Resolve a ``/dev/serial/by-id`` alias to the device node the scanner lists.

    Returns:
        The path with symbolic links resolved.
    """
    return str(Path(path).resolve())


class BimanualGelloProbe(RobotProbe[BimanualGelloPayload | GelloPayload]):
    """Serial-port probe for GELLO and GELLO DUO USB Dynamixel adapters."""

    async def discover(self, manager: PortScanner) -> list[SerialPortInfo]:  # ruff: ignore[PLR6301]
        """Refresh and return available serial adapters.

        Returns:
            Serial devices currently visible to the Studio scanner.
        """
        await manager.find_robots()
        return manager.robots

    async def identify(
        self,
        payload: BimanualGelloPayload | GelloPayload,
        manager: PortScanner | None = None,
        joint: str | None = None,
    ) -> None:
        """GELLO identification is intentionally passive and never moves hardware."""
        _ = self, payload, manager, joint

    async def is_online(  # ruff: ignore[PLR6301]
        self, payload: BimanualGelloPayload | GelloPayload, manager: PortScanner | None = None
    ) -> bool:
        """Report whether every configured serial path is in the current scan.

        Returns:
            ``True`` when every configured path is present in the scanner result.
        """
        if manager is None:
            return False
        ports = {_device_node(port.connection_string) for port in manager.robots if port.connection_string}
        configured = _gello_ports(payload)
        devices = {_device_node(port) for port in configured}
        return len(devices) == len(configured) and devices <= ports


_GELLO_DUO_PROBE = BimanualGelloProbe()


async def _build_franka_fr3_driver(
    robot: PayloadContainer[FrankaFR3Payload],
    factory: CatalogRobotFactory,
) -> PhysicalAIRobot:
    raw = robot.payload
    if isinstance(raw, BaseModel) and type(raw) is not FrankaFR3Payload:
        raw = raw.model_dump()
    validated = raw if isinstance(raw, FrankaFR3Payload) else FrankaFR3Payload.model_validate(raw)
    cpus = _parse_control_cpus(validated.control_cpu)
    await _check_pinnable_cpus(cpus)
    host = validated.connection_string
    resolved = await factory.find_port(SerialPortInfo(connection_string=host, serial_number=None))
    if resolved:
        host = resolved
    return FrankaFR3(
        host=host,
        gripper_enabled=validated.gripper_enabled,
        realtime_config=validated.realtime_config,
        goal_time=validated.goal_time,
        dynamics_factor=validated.dynamics_factor,
        auto_recover_on_error=validated.auto_recover_on_error,
        gripper_speed_m_s=validated.gripper_speed_m_s,
        home_pose_deg=_parse_home_pose(validated.home_pose),
        auto_home=validated.auto_home,
        open_gripper_on_home=validated.open_gripper_on_home,
        cpu=cpus,
    )


async def _build_bimanual_franka_fr3_driver(
    robot: PayloadContainer[BimanualFrankaFR3Payload],
    factory: CatalogRobotFactory,
) -> PhysicalAIRobot:
    raw = robot.payload
    if isinstance(raw, BaseModel) and type(raw) is not BimanualFrankaFR3Payload:
        raw = raw.model_dump()
    validated = raw if isinstance(raw, BimanualFrankaFR3Payload) else BimanualFrankaFR3Payload.model_validate(raw)
    left_cpus = _parse_control_cpus(validated.left_control_cpu)
    right_cpus = _parse_control_cpus(validated.right_control_cpu)
    await _check_pinnable_cpus(left_cpus, right_cpus)
    left_host = await factory.find_port(SerialPortInfo(connection_string=validated.left_host, serial_number=None))
    right_host = await factory.find_port(SerialPortInfo(connection_string=validated.right_host, serial_number=None))
    common_args = {
        "gripper_enabled": validated.gripper_enabled,
        "realtime_config": validated.realtime_config,
        "goal_time": validated.goal_time,
        "dynamics_factor": validated.dynamics_factor,
        "auto_recover_on_error": validated.auto_recover_on_error,
        "gripper_speed_m_s": validated.gripper_speed_m_s,
        "home_pose_deg": _parse_home_pose(validated.home_pose),
        "auto_home": validated.auto_home,
        "open_gripper_on_home": validated.open_gripper_on_home,
    }
    return BimanualFrankaFR3(
        left=FrankaFR3(
            host=left_host or validated.left_host,
            cpu=left_cpus,
            **common_args,
        ),
        right=FrankaFR3(
            host=right_host or validated.right_host,
            cpu=right_cpus,
            **common_args,
        ),
    )


async def _build_bimanual_gello_driver(
    robot: PayloadContainer[BimanualGelloPayload],
    factory: CatalogRobotFactory,
) -> PhysicalAIRobot:
    raw = robot.payload
    if isinstance(raw, BaseModel) and type(raw) is not BimanualGelloPayload:
        raw = raw.model_dump()
    validated = raw if isinstance(raw, BimanualGelloPayload) else BimanualGelloPayload.model_validate(raw)
    left_port = await factory.find_port(SerialPortInfo(connection_string=validated.left_port, serial_number=None))
    right_port = await factory.find_port(SerialPortInfo(connection_string=validated.right_port, serial_number=None))
    return BimanualGelloLeader(
        left_port=left_port or validated.left_port,
        right_port=right_port or validated.right_port,
        left_calibration=validated.left_calibration,
        right_calibration=validated.right_calibration,
        smoothing=validated.smoothing,
        joint_names=[*FR3_JOINT_ORDER, "gripper"],
        gripper_open_width_m=FR3_GRIPPER_WIDTH_RANGE_M[1],
    )


async def _build_gello_driver(robot: PayloadContainer[GelloPayload], factory: CatalogRobotFactory) -> PhysicalAIRobot:
    raw = robot.payload
    validated = raw if isinstance(raw, GelloPayload) else GelloPayload.model_validate(raw)
    port = await factory.find_port(SerialPortInfo(connection_string=validated.port, serial_number=None))
    return GelloLeader(
        port=port or validated.port,
        calibration=validated.calibration,
        smoothing=validated.smoothing,
        joint_names=[*FR3_JOINT_ORDER, "gripper"],
        # Studio sends the leader's values to the follower unchanged, and FrankaFR3 takes a width.
        gripper_open_width_m=FR3_GRIPPER_WIDTH_RANGE_M[1],
    )


def _definitions() -> list[RobotCatalogDefinition]:
    return [
        RobotCatalogDefinition(
            type="GELLO_Leader",
            display_name="GELLO Leader",
            role="leader",
            robot_builder=_build_gello_driver,
            robot_payload=GelloPayload,
            asset=_GELLO_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=False, external_effort_gain=None),
            probe=_GELLO_DUO_PROBE,
        ),
        RobotCatalogDefinition(
            type="Franka_FR3_Follower",
            display_name="Franka FR3 Follower",
            role="follower",
            robot_builder=_build_franka_fr3_driver,
            robot_payload=FrankaFR3Payload,
            asset=_FRANKA_FR3_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=True, external_effort_gain=None),
            probe=_FRANKA_FR3_PROBE,
        ),
        RobotCatalogDefinition(
            type="Bimanual_GELLO_Leader",
            display_name="Bimanual GELLO Leader",
            role="leader",
            robot_builder=_build_bimanual_gello_driver,
            robot_payload=BimanualGelloPayload,
            asset=_BIMANUAL_GELLO_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=False, external_effort_gain=None),
            probe=_GELLO_DUO_PROBE,
        ),
        RobotCatalogDefinition(
            type="Bimanual_Franka_FR3_Follower",
            display_name="Bimanual Franka FR3 Follower",
            role="follower",
            robot_builder=_build_bimanual_franka_fr3_driver,
            robot_payload=BimanualFrankaFR3Payload,
            asset=_BIMANUAL_FRANKA_FR3_ASSET,
            adapter_options=RobotAdapterOptions(include_velocities=True, external_effort_gain=None),
            probe=_FRANKA_FR3_PROBE,
        ),
    ]


def _assert_payload_model_resolvable(model: type[BaseModel]) -> None:
    model.model_rebuild(_types_namespace=globals(), raise_errors=True)


def register_physicalai_studio_plugin(registry: _RobotCatalogRegistry) -> None:
    """Register Franka catalog entries with the Physical AI Studio registry."""
    for definition in _definitions():
        payload_model = definition.robot_payload
        if isinstance(payload_model, type) and issubclass(payload_model, BaseModel):
            _assert_payload_model_resolvable(payload_model)
        registry.register_robot(definition)
