# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""SO-101 robot arm driver.

Concrete implementation of the :class:`~physicalai.robot.Robot`
protocol for the SO-101 robot arm (6-DOF, Feetech STS3215 servos).

Requires the ``feetech-servo-sdk`` package::

    pip install physicalai-so101-plugin

The driver supports two roles:

* **follower** (default) — torque enabled, used for inference / deployment.
* **leader** — torque disabled, used for teleoperation (read-only).

Calibration data can be loaded from a JSON file so that joint positions are
reported in calibrated normalized units rather than raw servo ticks.

By default, this driver requires calibration and uses ``normalized`` for both
state and action. Normalized values are degree-derived and range-based:
body joints use ``[-100, 100]`` and gripper uses ``[0, 100]``. A dedicated
:meth:`SO101.uncalibrated` factory exists for explicit raw-ticks bringup/debug mode.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from loguru import logger
from scservo_sdk import (
    GroupSyncRead,
    GroupSyncWrite,
    PacketHandler,
    PortHandler,
)

from physicalai.config import export_config
from physicalai.robot import Robot
from physicalai.robot.device_ids import device_id_from_serial_port
from physicalai_so101_plugin._conversion import degrees_to_ticks, ticks_to_degrees, ticks_to_normalized
from physicalai_so101_plugin.calibration import SO101Calibration
from physicalai_so101_plugin.constants import (
    MAX_SPEED_DEG_S,
    POSITION_MODE,
    PROTOCOL_VERSION,
    SO101_JOINT_ORDER,
    TICKS_PER_REVOLUTION,
    VALID_ROLES,
    STS3215Addr,
    STS3215Len,
)

if TYPE_CHECKING:
    from physicalai.capture.frame import Frame
    from physicalai.robot.interface import RobotObservation

SO101Unit = Literal["ticks", "normalized", "degrees"]
_TWO_BYTE_REGISTER = 2


@dataclass(frozen=True)
class _SO101Connection:
    """Active connection state for the SO-101 serial bus."""

    port_handler: Any
    packet_handler: Any
    group_sync_read: Any
    group_sync_write: Any
    group_sync_write_torque: Any


@dataclass
class SO101Observation:
    """Observation from the SO-101 robot arm.

    Attributes:
        joint_positions: Array of shape ``(6,)`` with joint positions in the
               configured :attr:`SO101.unit`.
        timestamp: ``time.monotonic()`` at the moment of capture.
    """

    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None  # no extra sensors available on SO-101
    images: dict[str, Frame] | None = None  # no built-in camera implementation

    @property
    def state(self) -> np.ndarray:
        """State vector: joint positions (6,)."""
        return self.joint_positions


@export_config(class_path="physicalai_so101_plugin.SO101")
class SO101(Robot):
    """Driver for the SO-101 robot arm (6-DOF, Feetech STS3215 servos).

    Args:
        port: Serial port path, e.g. ``"/dev/ttyUSB0"`` or ``"/dev/ttyACM0"``.
        baudrate: Serial baudrate. Defaults to 1 000 000 (STS3215 factory default).
        role: ``"follower"`` (torque enabled, full control) or ``"leader"``
            (torque disabled, read-only for teleoperation).
        calibration: SO-101 calibration object or calibration JSON path.
            This is required for normal operation.
        unit: Joint-space command/observation unit. Defaults to ``"normalized"``.
            Allowed values in calibrated mode: ``"normalized"`` or ``"degrees"``.
            Normalized maps body joints to ``[-100, 100]``. Degrees reports body
            angles relative to each calibrated range midpoint. The gripper uses
            ``[0, 100]`` in both modes. Uncalibrated mode only supports ``"ticks"``.
    """

    JOINT_ORDER: ClassVar[list[str]] = list(SO101_JOINT_ORDER)
    """Canonical joint ordering (index 0 → first element of state vector)."""

    NUM_JOINTS: ClassVar[int] = 6
    """Number of joints / servos on the SO-101."""

    SYNC_READ_ATTEMPTS: ClassVar[int] = 3
    """Total sync-read attempts per observation before a bus failure is raised."""

    SYNC_READ_RETRY_DELAY_S: ClassVar[float] = 0.005
    """Delay between sync-read retries so a busy or corrupt bus can recover."""

    SYNC_TORQUE_SETTLE_S: ClassVar[float] = 0.02
    """Settle time after a torque sync write before the next bus transaction."""

    def __init__(
        self,
        port: str,
        # Defaulted so the required-arg is jsonargparse-loadable when None
        # (uncalibrated export); the guard below still enforces explicit intent.
        calibration: SO101Calibration | str | Path | dict | None = None,
        baudrate: int = 1_000_000,
        role: Literal["leader", "follower"] = "follower",
        unit: SO101Unit = "normalized",
        *,
        allow_uncalibrated: bool = False,
    ) -> None:
        """Initialize the SO-101 driver (does not open the connection).

        ``calibration`` may be:

        * ``SO101Calibration`` — use an already loaded calibration object.
        * ``str | Path`` — load LeRobot calibration JSON from disk.
        * ``None`` — raw-ticks mode; requires ``allow_uncalibrated=True``
          (see :meth:`SO101.uncalibrated`).

        Raises:
            ValueError: If ``role`` is not ``"leader"`` or ``"follower"``.
            ValueError: If resolved servo IDs are invalid.
        """
        if role not in VALID_ROLES:
            msg = f"Invalid role {role!r}. Must be one of {sorted(VALID_ROLES)}."
            raise ValueError(msg)

        self._port = port
        self._baudrate = baudrate
        self._role = role
        self._unit: SO101Unit = unit

        # Calibration -------------------------------------------------------
        if calibration is None and not allow_uncalibrated:
            msg = (
                "calibration is required for SO101. "
                "Pass a calibration object/path, or use SO101.uncalibrated(...) "
                "for explicit raw-ticks bringup mode."
            )
            raise ValueError(msg)

        if isinstance(calibration, (str, Path)):
            calibration = SO101Calibration.from_path(calibration)
        elif isinstance(calibration, dict):
            calibration = SO101Calibration.from_dict(calibration)

        self._calibration: SO101Calibration | None = calibration
        self._uncalibrated_mode = self._calibration is None
        self._validate_unit()
        self._warned_uncalibrated = False
        if self._calibration is not None:
            self.servo_ids = {name: self._calibration.joints[name].id for name in self.JOINT_ORDER}
        else:
            # Explicit uncalibrated mode fallback — assumes canonical 1..6 mapping.
            self.servo_ids = {name: idx for idx, name in enumerate(self.JOINT_ORDER, 1)}

        # Connection state (set during connect()) --------------------------
        self._connection: _SO101Connection | None = None
        # Last torque value written on this connection. ``None`` means unknown,
        # which forces the next ``send_action`` to re-enable torque.
        self._torque_enabled: bool | None = None
        # Torque state requested through ``set_torque``; ``None`` means the role
        # default (on for a follower, off for a leader). ``send_action`` refuses
        # actions while it is off, whatever was last written to the servos.
        self._torque_requested: bool | None = None

        # Torque ON/OFF behavior on disconnect (default: True for follower, False for leader)
        self._torque_on_disconnect: bool = role == "follower"

    @classmethod
    def uncalibrated(
        cls,
        port: str,
        baudrate: int = 1_000_000,
        role: Literal["leader", "follower"] = "follower",
        unit: SO101Unit = "ticks",
    ) -> SO101:
        """Create an SO-101 instance in explicit raw-ticks mode.

        This mode is intended for bringup/debug only. Observations and actions
        use raw servo ticks (0-4095).

        Warning:
            Uncalibrated mode is not suitable for policy inference/deployment.

        Returns:
            Uncalibrated SO101 instance.
        """
        return cls(
            port=port,
            calibration=None,
            baudrate=baudrate,
            role=role,
            unit=unit,
            allow_uncalibrated=True,
        )

    @property
    def joint_names(self) -> list[str]:
        """List of joint names in the order they appear in state/action arrays."""
        return self.JOINT_ORDER

    @property
    def device_ids(self) -> tuple[str, ...]:
        """Symlink-resolved serial device id, e.g. ``("serial:ttyUSB0",)``."""
        return (device_id_from_serial_port(self._port),)

    @property
    def port(self) -> str:
        """Serial port path."""
        return self._port

    @port.setter
    def port(self, value: str) -> None:
        self._port = value

    @property
    def baudrate(self) -> int:
        """Serial baudrate."""
        return self._baudrate

    @baudrate.setter
    def baudrate(self, value: int) -> None:
        if value <= 0:
            msg = f"baudrate must be a positive integer, got {value!r}"
            raise ValueError(msg)
        self._baudrate = value

    @property
    def role(self) -> Literal["leader", "follower"]:
        """Robot role: ``"follower"`` or ``"leader"``."""
        return self._role

    @role.setter
    def role(self, value: Literal["leader", "follower"]) -> None:
        if value not in VALID_ROLES:
            msg = f"Invalid role {value!r}. Must be one of {sorted(VALID_ROLES)}."
            raise ValueError(msg)
        self._role = value

    @property
    def calibrated(self) -> bool:
        """Whether this driver is running with calibration."""
        return self._calibration is not None

    @property
    def unit(self) -> SO101Unit:
        """Current state/action unit."""
        return self._unit

    @unit.setter
    def unit(self, value: SO101Unit) -> None:
        self._unit = value
        self._validate_unit()

    @property
    def max_speed(self) -> float:
        """Maximum joint speed in the configured :attr:`unit`."""
        if self.unit in {"normalized", "degrees"}:
            calibration = self._require_calibration()
            per_joint: list[float] = []
            for name in self.JOINT_ORDER:
                cal = calibration.joints[name]
                rng = cal.range_max - cal.range_min
                if rng <= 0:
                    continue
                normalized_per_tick = 100.0 / rng if name == "gripper" else 200.0 / rng
                if self.unit == "degrees" and name != "gripper":
                    normalized_per_tick = 360.0 / (TICKS_PER_REVOLUTION - 1)
                per_joint.append(MAX_SPEED_DEG_S * TICKS_PER_REVOLUTION / 360.0 * normalized_per_tick)
            return max(per_joint) if per_joint else 0.0
        # Ticks/s based on encoder resolution.
        return float(MAX_SPEED_DEG_S * TICKS_PER_REVOLUTION / 360.0)

    def _validate_unit(self) -> None:
        valid_units = {"ticks", "normalized", "degrees"}
        if self._unit not in valid_units:
            msg = f"Invalid unit {self._unit!r}. Must be one of {sorted(valid_units)}."
            raise ValueError(msg)
        if self._calibration is None and self._unit != "ticks":
            msg = "Uncalibrated mode only supports unit='ticks'."
            raise ValueError(msg)
        if self._calibration is not None and self._unit == "ticks":
            msg = "Calibrated mode does not support unit='ticks'. Use 'normalized'."
            raise ValueError(msg)

    @staticmethod
    def _validate_conversion_unit(unit: SO101Unit) -> None:
        if unit not in {"ticks", "normalized", "degrees"}:
            msg = f"Invalid unit {unit!r}."
            raise ValueError(msg)

    def _resolve_unit(self, unit: SO101Unit | None) -> SO101Unit:
        resolved = self.unit if unit is None else unit
        self._validate_conversion_unit(resolved)
        if self._calibration is None and resolved != "ticks":
            msg = "Uncalibrated mode only supports unit='ticks'."
            raise ValueError(msg)
        if self._calibration is not None and resolved == "ticks":
            msg = "Calibrated mode does not support unit='ticks'. Use 'normalized'."
            raise ValueError(msg)
        return resolved

    def _require_connection(self) -> _SO101Connection:
        """Return the active connection, or raise if disconnected.

        Returns:
            The active connection state.

        Raises:
            ConnectionError: If :meth:`connect` has not been called.
        """
        conn = self._connection
        if conn is None:
            msg = "Robot is not connected. Call connect() first."
            raise ConnectionError(msg)
        return conn

    def _require_calibration(self) -> SO101Calibration:
        """Return calibration data, or raise if running in uncalibrated mode.

        Returns:
            The loaded SO-101 calibration data.

        Raises:
            RuntimeError: If calibration data is unavailable.
        """
        if self._calibration is None:
            msg = (
                "Calibration is required for tick/unit conversion. "
                "Provide calibration or avoid conversion methods in uncalibrated mode."
            )
            raise RuntimeError(msg)
        return self._calibration

    def connect(self) -> None:
        """Open the serial port, ping all servos, and configure torque.

        Idempotent: calling ``connect()`` on an already-connected robot is a
        no-op.

        Raises:
            ConnectionError: If the serial port cannot be opened or a servo
                does not respond to ping.
            OSError: If serial-port setup fails.
            RuntimeError: If hardware setup fails after opening the port.
        """
        if self.is_connected():
            return  # already connected

        self._torque_enabled = None
        self._torque_requested = None

        # Open port ---------------------------------------------------------
        port_handler = PortHandler(self.port)
        if not port_handler.openPort():
            msg = f"Failed to open serial port {self.port}"
            raise ConnectionError(msg)

        # Set a packet timeout so pings/reads don't block forever.
        port_handler.setPacketTimeoutMillis(50.0)

        if not port_handler.setBaudRate(self.baudrate):
            port_handler.closePort()
            msg = f"Failed to set baudrate {self.baudrate} on {self.port}"
            raise ConnectionError(msg)

        packet_handler = PacketHandler(PROTOCOL_VERSION)

        try:
            # Sync read / write groups -----------------------------------------
            group_sync_read = GroupSyncRead(
                port_handler,
                packet_handler,
                STS3215Addr.PRESENT_POSITION,
                STS3215Len.PRESENT_POSITION,
            )
            for servo_id in self.servo_ids.values():
                if not group_sync_read.addParam(servo_id):
                    raise self._sync_read_parameter_error(servo_id)

            group_sync_write = GroupSyncWrite(
                port_handler,
                packet_handler,
                STS3215Addr.GOAL_POSITION,
                STS3215Len.GOAL_POSITION,
            )
            group_sync_write_torque = GroupSyncWrite(
                port_handler,
                packet_handler,
                STS3215Addr.TORQUE_ENABLE,
                STS3215Len.TORQUE_ENABLE,
            )

            self._connection = _SO101Connection(
                port_handler=port_handler,
                packet_handler=packet_handler,
                group_sync_read=group_sync_read,
                group_sync_write=group_sync_write,
                group_sync_write_torque=group_sync_write_torque,
            )

            # Ping all servos ---------------------------------------------------
            self._ping_servos()

            # Configure servo registers (PID, timing, gripper protection) ------
            self._configure_servos()

            # Configure torque based on role ------------------------------------
            self._set_torque(enabled=self.role == "follower")

            # The broadcast torque write returns before the servos apply it.
            # Settle and drop any status bytes so the first read is clean.
            active = self._connection
            if active is not None:
                time.sleep(self.SYNC_TORQUE_SETTLE_S)
                self._clear_input_buffer(active)
        except (OSError, RuntimeError):
            with contextlib.suppress(Exception):
                port_handler.closePort()
            self._connection = None
            self._torque_enabled = None
            raise

        logger.info(f"SO-101 connected on {self.port} (role={self.role}, servos={self.servo_ids})")

    @property
    def torque_on_disconnect(self) -> bool:
        """Whether torque remains enabled after disconnect."""
        return self._torque_on_disconnect

    @torque_on_disconnect.setter
    def torque_on_disconnect(self, value: bool) -> None:
        """Set whether torque should be enabled on disconnect.

        Skips the hold-position safety behavior if torque is disabled.

        Warning:
            The arm will drop under gravity. Only use when the arm is
            in a safe position or manually supported.

        Raises:
            ValueError: if setting torque on for non-follower robot.
        """
        if self.role != "follower" and value:
            msg = "Torque on disconnect can only be enabled for follower arms."
            raise ValueError(msg)
        if not value and self._torque_on_disconnect:
            logger.warning(
                "Disabling torque on disconnect will cause the arm to drop under gravity. Ensure this is intentional.",
            )
        self._torque_on_disconnect = value

    def disconnect(self) -> None:
        """Disconnect from the robot, leaving it in a safe state.

        * With :attr:`torque_on_disconnect` (follower default): the arm holds its position.
        * Otherwise torque is switched off, unless it is known to be off already:
          a leader driven through ``set_torque`` is left free again, and a follower drops.

        Idempotent: calling ``disconnect()`` when not connected is a no-op.
        """
        conn = self._connection
        if conn is None:
            return  # not connected

        try:
            if self._torque_on_disconnect:
                self._hold_position()
            elif self._torque_enabled is not False:
                # Release torque that is on, or whose state is unknown after a failed write.
                self._set_torque(enabled=False)
        except (OSError, RuntimeError):
            logger.exception(
                "Failed to hold position while disconnecting SO-101; proceeding to close port.",
            )
        finally:
            self._connection = None
            self._torque_enabled = None
            self._torque_requested = None
            try:
                conn.port_handler.closePort()
            except (OSError, RuntimeError):
                logger.exception(
                    "Error while closing SO-101 serial port; continuing cleanup.",
                )

        logger.info(f"SO-101 disconnected from {self.port}")

    def get_observation(self) -> RobotObservation:
        """Read current joint positions from all servos.

        Returns:
            :class:`SO101Observation` with:

            - ``joint_positions``: ``np.ndarray`` of shape ``(6,)`` with
                joint positions in the configured :attr:`unit`, or raw ticks in explicit
                uncalibrated mode.
            - ``timestamp``: ``float`` from ``time.monotonic()``.
            - ``sensor_data``: always ``None`` because SO-101 exposes no
                auxiliary sensors through this driver.
            - ``images``: always ``None`` because SO-101 has no built-in
                camera support in this implementation.
        """
        raw_positions = self._read_joint_positions()

        if self._calibration is not None:
            state = self._ticks_to_unit(raw_positions)
        else:
            if not self._warned_uncalibrated:
                logger.warning(
                    "SO101 running in explicit uncalibrated mode. Joint "
                    "positions/actions are raw servo ticks (0-4095). "
                    "Do not use uncalibrated mode for policy inference/deployment.",
                )
                self._warned_uncalibrated = True
            state = raw_positions.astype(np.float32)

        return SO101Observation(
            joint_positions=state,
            timestamp=time.monotonic(),
        )

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        """Send joint position commands to all servos and enable torque.

        Torque is only re-sent when the cached connection state says it is not
        already enabled, so the steady-state control path is one sync write.

        Args:
            action: Array of shape ``(6,)`` with target joint positions in
                the configured :attr:`unit`, or raw ticks in explicit uncalibrated mode.
            goal_time: Optional minimum time (seconds) to reach target.
                SO101 currently ignores this value.

        Raises:
            RuntimeError: If torque is off (a leader by default, or after ``set_torque(enabled=False)``),
                until ``set_torque(enabled=True)``.
            ValueError: If the action shape does not match ``(6,)``.
        """
        _ = goal_time
        if not self.torque_enabled:
            msg = "Cannot send actions with torque off; call set_torque(enabled=True) first."
            raise RuntimeError(msg)

        expected_shape = (self.NUM_JOINTS,)
        if action.shape != expected_shape:
            msg = f"Expected action shape {expected_shape}, got {action.shape}"
            raise ValueError(msg)

        ticks = self._unit_to_ticks(action) if self._calibration is not None else np.round(action).astype(np.int32)
        self._write_joint_positions(ticks)
        # Write the new goal before enabling torque so the arm does not move
        # toward a stale goal. Skip the torque write when it is already on.
        if self._torque_enabled is not True:
            self._set_torque(enabled=True)

    def is_connected(self) -> bool:
        """Check if robot is connected.

        Returns:
            True if the serial connection is active, otherwise False.
        """
        return self._connection is not None

    def _ticks_to_normalized(self, ticks: np.ndarray) -> np.ndarray:
        return ticks_to_normalized(ticks, self._require_calibration())

    def _ticks_to_unit(self, ticks: np.ndarray, *, unit: SO101Unit | None = None) -> np.ndarray:
        resolved = self._resolve_unit(unit)
        if resolved == "normalized":
            return self._ticks_to_normalized(ticks)
        if resolved == "degrees":
            return ticks_to_degrees(ticks, self._require_calibration())
        return ticks.astype(np.float32)

    def _normalized_to_ticks(self, values: np.ndarray) -> np.ndarray:
        calibration = self._require_calibration()
        result = np.empty(self.NUM_JOINTS, dtype=np.int32)
        for i, name in enumerate(self.JOINT_ORDER):
            cal = calibration.joints[name]
            rng = cal.range_max - cal.range_min
            if rng <= 0:
                result[i] = int(np.clip(cal.homing_offset, cal.range_min, cal.range_max))
                continue
            value = float(values[i])
            if name == "gripper":
                clamped = float(np.clip(value, 0.0, 100.0))
                ticks_val = round(cal.range_min + (clamped / 100.0) * rng)
            else:
                clamped = float(np.clip(value, -100.0, 100.0))
                ticks_val = round(cal.range_min + ((clamped + 100.0) / 200.0) * rng)
            result[i] = int(np.clip(ticks_val, cal.range_min, cal.range_max))
        return result

    def _unit_to_ticks(self, values: np.ndarray, *, unit: SO101Unit | None = None) -> np.ndarray:
        resolved = self._resolve_unit(unit)
        if resolved == "normalized":
            return self._normalized_to_ticks(values)
        if resolved == "degrees":
            return degrees_to_ticks(values, self._require_calibration())
        return np.round(values).astype(np.int32)

    def _configure_servos(self) -> None:
        """Write hardware configuration registers to all servos.

        Must be called after ping and before role-based torque configuration.
        Disables torque first because EPROM registers require torque off.

        Writes:
        - Bus timing (Return_Delay_Time, Maximum_Acceleration, Acceleration)
        - Operating mode (position control)
        - PID coefficients (P=16, I=0, D=32)
        - Gripper protection (torque limit, current protection, overload torque)
        """
        conn = self._require_connection()

        self._set_torque(enabled=False)

        for name, servo_id in self.servo_ids.items():
            SO101._write_register(conn, servo_id, STS3215Addr.RETURN_DELAY_TIME, 0)
            SO101._write_register(conn, servo_id, STS3215Addr.MAXIMUM_ACCELERATION, 254)
            SO101._write_register(conn, servo_id, STS3215Addr.ACCELERATION, 254)

            SO101._write_register(conn, servo_id, STS3215Addr.OPERATING_MODE, POSITION_MODE)

            SO101._write_register(conn, servo_id, STS3215Addr.P_COEFFICIENT, 16)
            SO101._write_register(conn, servo_id, STS3215Addr.I_COEFFICIENT, 0)
            SO101._write_register(conn, servo_id, STS3215Addr.D_COEFFICIENT, 32)

            if name == "gripper":
                SO101._write_register(conn, servo_id, STS3215Addr.MAX_TORQUE_LIMIT, 500)
                SO101._write_register(conn, servo_id, STS3215Addr.PROTECTION_CURRENT, 250)
                SO101._write_register(conn, servo_id, STS3215Addr.OVERLOAD_TORQUE, 25)

    @staticmethod
    def _write_register(
        conn: _SO101Connection,
        servo_id: int,
        address: STS3215Addr,
        value: int,
    ) -> None:
        """Write a single register value to a servo.

        The byte width is derived from :class:`STS3215Len` using
        the register's name.

        Raises:
            ValueError: If the register's byte width is not supported.
        """
        byte_width = STS3215Len[address.name]
        if byte_width == 1:
            comm_result, error = conn.packet_handler.write1ByteTxRx(
                conn.port_handler,
                servo_id,
                address,
                value,
            )
        elif byte_width == _TWO_BYTE_REGISTER:
            comm_result, error = conn.packet_handler.write2ByteTxRx(
                conn.port_handler,
                servo_id,
                address,
                value,
            )
        else:
            msg = f"Unsupported byte_width={byte_width} for register write"
            raise ValueError(msg)

        if comm_result != 0:
            logger.warning(f"Register write failed: addr={address} servo={servo_id} comm={comm_result}")
        if error != 0:
            logger.warning(f"Register write error: addr={address} servo={servo_id} err={error}")

    @staticmethod
    def _sync_read_parameter_error(servo_id: int) -> ConnectionError:
        """Build the connection error raised when a servo cannot join the sync-read group.

        Returns:
            Error describing the rejected servo.
        """
        return ConnectionError(f"Failed to add servo {servo_id} to sync read group")

    def _ping_servos(self) -> None:
        """Ping every servo and raise on failure.

        Raises:
            ConnectionError: If a servo does not respond.
        """
        conn = self._require_connection()

        for name, servo_id in self.servo_ids.items():
            _, comm_result, error = conn.packet_handler.ping(conn.port_handler, servo_id)
            if comm_result != 0:
                msg = f"Servo '{name}' (ID {servo_id}) did not respond on {self.port}. Comm result: {comm_result}"
                raise ConnectionError(msg)
            if error != 0:
                logger.warning(f"Servo '{name}' (ID {servo_id}) returned error: {error}")

    @staticmethod
    def _clear_input_buffer(conn: _SO101Connection) -> None:
        """Discard stale status bytes left by a broadcast sync write.

        Broadcast sync writes are fire-and-forget. If a servo emits a status
        packet anyway, the next sync read would parse it as part of its own
        reply and fail with a corrupt-packet error.
        """
        port_handler = getattr(conn, "port_handler", None)
        ser = getattr(port_handler, "ser", None)
        if ser is None:
            return
        with contextlib.suppress(OSError, RuntimeError):
            ser.reset_input_buffer()

    def _set_torque(self, *, enabled: bool) -> None:
        """Enable or disable torque on all servos with one sync write.

        The written state is cached on the connection so that back-to-back
        ``send_action`` calls do not re-send the same torque command. A failed
        write leaves the cache unknown, which forces the next action to retry.
        """
        conn = self._require_connection()

        value = 1 if enabled else 0
        conn.group_sync_write_torque.clearParam()
        failed = False
        for name, servo_id in self.servo_ids.items():
            if not conn.group_sync_write_torque.addParam(servo_id, [value]):
                logger.warning(f"Failed to add servo '{name}' (ID {servo_id}) to torque sync write")
                failed = True
        comm_result = conn.group_sync_write_torque.txPacket()
        if comm_result != 0:
            logger.warning(f"Torque sync write failed with comm result {comm_result}")
            failed = True
        self._torque_enabled = None if failed else enabled

    @property
    def torque_enabled(self) -> bool:
        """Whether torque is requested on, so that :meth:`send_action` is accepted.

        On by default for a follower and off for a leader, until :meth:`set_torque`.
        """
        if self._torque_requested is None:
            return self.role == "follower"
        return self._torque_requested

    def set_torque(self, *, enabled: bool) -> None:
        """Enable torque holding the current position, or disable it on all servos.

        Works in either role: a leader with torque on accepts :meth:`send_action`,
        and a follower with torque off refuses it.

        Raises:
            ConnectionError: If the torque write did not reach every servo.
        """
        if enabled:
            self._hold_position()
        else:
            # Refuse actions from now on, even if the release below fails.
            self._torque_requested = False
            self._set_torque(enabled=False)
        if self._torque_enabled is not enabled:
            state = "on" if enabled else "off"
            msg = f"Failed to switch SO-101 torque {state} on {self.port}."
            raise ConnectionError(msg)
        self._torque_requested = enabled

    def _hold_position(self) -> None:
        """Command all servos to hold their current position.

        Reads the current positions and writes them back as goal positions,
        then ensures torque is enabled.  This prevents the arm from dropping
        under gravity when the connection is closed.
        """
        raw = self._read_joint_positions()
        self._write_joint_positions(raw.astype(np.int32))
        self._set_torque(enabled=True)

    def _read_joint_positions(self) -> np.ndarray:
        """Bulk-read present positions from all servos, retrying transient failures.

        A single dropped or corrupt reply on the servo bus (for example comm
        result ``-6`` timeout or ``-7`` corrupt packet after a supply dip) is
        retried up to :attr:`SYNC_READ_ATTEMPTS` times in total before giving up.

        Returns:
            Int32 array of raw tick positions, shape ``(6,)``.

        Raises:
            ConnectionError: If every sync read attempt fails.
        """  # noqa: DOC502 — raised by the delegated _sync_read_positions_once(), but callers see it here.
        conn = self._require_connection()
        self._clear_input_buffer(conn)
        for attempt in range(1, self.SYNC_READ_ATTEMPTS):
            try:
                return self._sync_read_positions_once(conn)
            except ConnectionError as exc:
                logger.warning(
                    f"SO-101 sync read attempt {attempt}/{self.SYNC_READ_ATTEMPTS} on {self.port} failed: {exc}"
                )
                time.sleep(self.SYNC_READ_RETRY_DELAY_S)
                self._clear_input_buffer(conn)
        return self._sync_read_positions_once(conn)

    def _sync_read_positions_once(self, conn: _SO101Connection) -> np.ndarray:
        """Run one sync-read transaction and decode the present positions.

        Returns:
            Int32 array of raw tick positions, shape ``(6,)``.

        Raises:
            ConnectionError: If the transaction fails or a servo's data is missing.
        """
        comm_result = conn.group_sync_read.txRxPacket()
        if comm_result != 0:
            msg = f"Sync read failed with comm result {comm_result}"
            raise ConnectionError(msg)

        positions = np.empty(self.NUM_JOINTS, dtype=np.int32)
        for i, name in enumerate(self.JOINT_ORDER):
            servo_id = self.servo_ids[name]
            if not conn.group_sync_read.isAvailable(
                servo_id,
                STS3215Addr.PRESENT_POSITION,
                STS3215Len.PRESENT_POSITION,
            ):
                msg = f"Servo '{name}' (ID {servo_id}) data not available in sync read"
                raise ConnectionError(msg)
            positions[i] = conn.group_sync_read.getData(
                servo_id,
                STS3215Addr.PRESENT_POSITION,
                STS3215Len.PRESENT_POSITION,
            )
            if self.unit == "degrees" and positions[i] & 0x8000:
                positions[i] = -(positions[i] & ~0x8000)
        return positions

    def _write_joint_positions(self, ticks: np.ndarray) -> None:
        """Bulk-write goal positions to all servos via sync write.

        Args:
            ticks: Int32 array of goal tick positions, shape ``(6,)``.

        Raises:
            ConnectionError: If sync write fails.
        """
        conn = self._require_connection()

        # Hardware safety clamp — STS3215 valid range is 0..4095
        ticks = np.clip(ticks, 0, TICKS_PER_REVOLUTION - 1)

        conn.group_sync_write.clearParam()

        for i, name in enumerate(self.JOINT_ORDER):
            servo_id = self.servo_ids[name]
            position = int(ticks[i])
            # STS3215 goal position is 2 bytes, little-endian
            param = [position & 0xFF, (position >> 8) & 0xFF]
            if not conn.group_sync_write.addParam(servo_id, param):
                msg = f"Failed to add servo '{name}' (ID {servo_id}) to sync write"
                raise ConnectionError(msg)

        comm_result = conn.group_sync_write.txPacket()
        if comm_result != 0:
            msg = f"Sync write failed with comm result {comm_result}"
            raise ConnectionError(msg)
