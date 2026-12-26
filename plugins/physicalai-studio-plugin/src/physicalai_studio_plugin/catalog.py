# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Core plugin catalog protocol and definition types."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from physicalai.capture import Camera as PhysicalAICamera
from physicalai.robot.interface import Robot as PhysicalAIRobot

from .factory import CatalogRobotFactory

if TYPE_CHECKING:
    from .assets import RobotAsset
    from .probe import RobotProbe
    from .simulation import SimulationLaunch
    from .zero_calibration import RobotZeroCalibration


@dataclass(frozen=True)
class RobotAdapterOptions:
    """Deprecated compatibility metadata ignored by current Studio integrations.

    Studio no longer applies velocity, action-timing, force-read, or effort-write
    behavior from these values. Existing third-party plugin declarations remain
    accepted so their catalog definitions continue to load.
    """

    include_velocities: bool = False
    goal_time_scale: float = 1.0
    external_effort_gain: float | None = 0.1


_PayloadT = TypeVar("_PayloadT", bound=BaseModel)
_PayloadT_contra = TypeVar("_PayloadT_contra", bound=BaseModel, contravariant=True)
_PayloadModelT = type[_PayloadT]


@dataclass(frozen=True)
class CameraDeviceInfo:
    """A device discovered by a camera catalog probe."""

    fingerprint: dict[str, object]
    hardware_name: str


@dataclass(frozen=True)
class CameraFormat:
    """One supported camera stream profile."""

    width: int
    height: int
    fps: int


class PayloadContainer(Protocol[_PayloadT]):
    """Object with a typed ``payload`` attribute."""

    payload: _PayloadT


class CatalogRobot(PayloadContainer[_PayloadT], Protocol[_PayloadT]):
    """Typed robot descriptor passed to catalog robot builders.

    Studio builds the concrete model dynamically per registered robot type, so
    builders must not narrow on a hand-written model class — match on
    ``payload`` instead.
    """

    type: str


class CatalogCamera(PayloadContainer[_PayloadT], Protocol[_PayloadT]):
    """Typed camera descriptor passed to catalog camera builders.

    Studio builds the concrete model dynamically per registered camera type, so
    builders must consume ``payload`` rather than depend on a Studio-internal
    model class.
    """

    type: str
    fingerprint: dict[str, object]


@runtime_checkable
class CameraProbe(Protocol[_PayloadT_contra]):
    """Discovery and format operations supplied by a camera plugin."""

    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        """Discover devices without capture streams; false includes devices in use."""
        ...

    async def query_formats(
        self,
        fingerprint: dict[str, object],
        payload: _PayloadT_contra | None = None,
    ) -> list[CameraFormat]:
        """Return available stream profiles for one selected device."""
        ...

    async def is_online(self, fingerprint: dict[str, object], payload: _PayloadT_contra) -> bool:
        """Report whether the selected device remains online."""
        ...


_RobotT = TypeVar("_RobotT", bound=CatalogRobot[Any])
_FactoryT = TypeVar("_FactoryT", bound=CatalogRobotFactory)
_CameraT = TypeVar("_CameraT", bound=CatalogCamera[Any])


BuildRobotCallable = Callable[[_RobotT, _FactoryT], Awaitable[PhysicalAIRobot]]
"""Builds a physicalai driver for one robot type.

Return the plain driver (for example ``physicalai.robot.SO101``), not a
``SharedRobot``: Studio wraps it so a single owner process holds the hardware.

The driver's class must therefore be decorated with
``physicalai.config.export_config``, because Studio exports it with
``Config.from_instance()`` to hand the owner a construction recipe. An undecorated class
fails the build with ``ConfigError``.
"""


BuildCameraCallable = Callable[[_CameraT], PhysicalAICamera]
"""Synchronously constructs an unconnected physicalai camera without probing hardware.

Return the plain camera driver (for example ``physicalai.capture.UVCCamera``),
not a ``SharedCamera``. Studio owns the publisher process and wraps the driver
for shared camera transport.

Decorate the driver with ``physicalai.config.export_config`` so Studio can
export its construction recipe with ``Config.from_instance()``.
"""


@dataclass
class RobotCatalogDefinition(Generic[_PayloadT]):
    """Complete definition of a plugin robot type for Studio registration."""

    type: str
    display_name: str
    role: Literal["follower", "leader"]
    robot_builder: BuildRobotCallable | None = None
    robot_payload: _PayloadModelT | None = None
    asset: RobotAsset | None = None

    # Deprecated: Studio ignores this compatibility metadata. New plugins must
    # not set it; the field remains so existing plugin definitions still load.
    adapter_options: RobotAdapterOptions = field(
        default_factory=RobotAdapterOptions,
        metadata={"deprecated": True},
    )
    probe: RobotProbe[_PayloadT] | None = None
    zero_calibration: RobotZeroCalibration[Any] | None = None
    simulation: SimulationLaunch[_PayloadT] | None = None
    """How Studio starts the simulation a simulated robot type attaches to; ``None`` for real robots."""
    has_torque: bool = False
    """Whether the driver implements ``physicalai.robot.TorqueControllable``: its motors can be switched on to
    drive it, a leader too (to bring it to the follower), or off to move it by hand. ``False`` for arms that
    can only be read, and for drivers that do not implement it."""


@dataclass
class CameraCatalogDefinition(Generic[_PayloadT]):
    """Complete definition of a plugin camera type for Studio registration."""

    type: str
    display_name: str
    camera_builder: BuildCameraCallable | None = None
    camera_payload: _PayloadModelT | None = None
    probe: CameraProbe[_PayloadT] | None = None


class RobotCatalogRegistry(Protocol):
    """Registry interface used by plugin entry points to add robot definitions."""

    def register_robot(self, definition: RobotCatalogDefinition) -> None:
        """Register one robot catalog definition with Studio."""
        ...


class CameraCatalogRegistry(Protocol):
    """Registry interface used by plugin entry points to add camera definitions."""

    def register_camera(self, definition: CameraCatalogDefinition) -> None:
        """Register one camera catalog definition with Studio."""
        ...


class CatalogRegistry(RobotCatalogRegistry, CameraCatalogRegistry, Protocol):
    """Full Studio catalog registry exposed to plugins registering both kinds."""
