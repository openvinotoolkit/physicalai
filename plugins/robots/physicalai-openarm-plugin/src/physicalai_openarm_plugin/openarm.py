# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: DOC501, D107, PLR6301

"""PhysicalAI robot implementations for direct OpenArm control."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np

from physicalai.config import export_config
from physicalai.robot.device_ids import device_id_from_serial_port
from physicalai_openarm_plugin.constants import (
    DEFAULT_GRIPPER_POSITION_KP,
    DEFAULT_POSITION_KD,
    DEFAULT_POSITION_KP,
    GRIPPER_MAX_OPENING_DEG,
    LEFT_JOINT_LIMITS_DEG,
    NUM_OPENARM_JOINTS,
    OPENARM_JOINT_ORDER,
    OPENARM_MOTOR_CONFIG,
    RIGHT_JOINT_LIMITS_DEG,
)
from physicalai_openarm_plugin.damiao import DamiaoSerial, DamiaoSocketCAN

if TYPE_CHECKING:
    from physicalai.capture.frame import Frame
    from physicalai.robot.interface import RobotObservation

OpenArmSide = Literal["left", "right"]

RELEASE_RAMP_S = 0.5
"""Seconds over which a released arm's stiffness comes back, from where it was left."""
RELEASE_MAX_SPEED_DEG_S = 15.0
"""An arm moving faster than this (any arm joint) is not held again: it would be caught mid-motion."""
_ARM_JOINTS = slice(0, 7)
"""The arm joints in ``JOINT_ORDER``; the last joint is the gripper."""
OpenArmCANAdapter = Literal["socketcan", "damiao"]


@dataclass
class OpenArmObservation:
    """OpenArm state in canonical joint order and degrees."""

    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None

    @property
    def state(self) -> np.ndarray:
        """Primary position state vector."""
        return self.joint_positions


class _OpenArmBase:
    JOINT_ORDER: ClassVar[tuple[str, ...]] = OPENARM_JOINT_ORDER
    NUM_JOINTS: ClassVar[int] = NUM_OPENARM_JOINTS

    def __init__(
        self,
        port: str,
        *,
        can_adapter: OpenArmCANAdapter = "socketcan",
        dm_serial_baud: int = 921_600,
        use_can_fd: bool = True,
        can_bitrate: int = 1_000_000,
        can_data_bitrate: int = 5_000_000,
        response_timeout: float = 0.02,
        _transport: DamiaoSocketCAN | DamiaoSerial | None = None,
    ) -> None:
        if not port:
            msg = "port must be a non-empty CAN interface or Damiao USB serial device"
            raise ValueError(msg)
        if can_bitrate <= 0 or can_data_bitrate <= 0 or response_timeout <= 0:
            msg = "CAN bitrates and response_timeout must be positive"
            raise ValueError(msg)
        if can_adapter not in {"socketcan", "damiao"}:
            msg = "can_adapter must be 'socketcan' or 'damiao'"
            raise ValueError(msg)
        self._port = port
        self._can_adapter = can_adapter
        self._transport = _transport or self._make_transport(
            port=port,
            can_adapter=can_adapter,
            dm_serial_baud=dm_serial_baud,
            use_can_fd=use_can_fd,
            can_bitrate=can_bitrate,
            can_data_bitrate=can_data_bitrate,
            response_timeout=response_timeout,
        )
        # Guards every direct call into `self._transport`: a follower's background
        # motion loop (see OpenArmFollower) drives it from its own thread while
        # get_observation() may be called concurrently from the caller's thread.
        self._transport_lock = threading.Lock()

    @staticmethod
    def _make_transport(
        *,
        port: str,
        can_adapter: OpenArmCANAdapter,
        dm_serial_baud: int,
        use_can_fd: bool,
        can_bitrate: int,
        can_data_bitrate: int,
        response_timeout: float,
    ) -> DamiaoSocketCAN | DamiaoSerial:
        if can_adapter == "damiao":
            return DamiaoSerial(port, OPENARM_MOTOR_CONFIG, baud=dm_serial_baud)
        return DamiaoSocketCAN(
            port,
            OPENARM_MOTOR_CONFIG,
            use_can_fd=use_can_fd,
            bitrate=can_bitrate,
            data_bitrate=can_data_bitrate,
            response_timeout=response_timeout,
        )

    @property
    def port(self) -> str:
        """Configured SocketCAN channel or Damiao USB serial device."""
        return self._port

    @property
    def joint_names(self) -> list[str]:
        """Fixed arm-first joint order in degrees."""
        return list(self.JOINT_ORDER)

    @property
    def device_ids(self) -> tuple[str, ...]:
        """Stable identity of the exclusively owned CAN interface or Damiao USB serial device.

        A serial device is named as every serial driver names it (any ``/dev`` symlink resolved),
        so two paths to one adapter share one lock.
        """
        if self._can_adapter == "damiao":
            return (device_id_from_serial_port(self.port),)
        return (f"openarm:socketcan:{self.port}",)

    def is_connected(self) -> bool:
        """Return whether the CAN transport is connected."""
        return self._transport.is_connected

    def _observation(self) -> OpenArmObservation:
        with self._transport_lock:
            states = self._transport.read_states()
        positions = np.array([states[name].position for name in self.JOINT_ORDER], dtype=np.float32)
        velocities = np.array([states[name].velocity for name in self.JOINT_ORDER], dtype=np.float32)
        torques = np.array([states[name].torque for name in self.JOINT_ORDER], dtype=np.float32)
        return OpenArmObservation(positions, time.monotonic(), {"velocities": velocities, "torques": torques})


@export_config(class_path="physicalai_openarm_plugin.OpenArmFollower")
class OpenArmFollower(_OpenArmBase):
    """Direct OpenArm follower with side-specific position safety limits.

    Position targets are not written to the motors synchronously. Instead,
    ``send_action`` hands the clipped target to a background motion loop and
    returns immediately; the loop ramps the commanded position from wherever
    it currently is to the new target over ``goal_time`` seconds, streaming
    interpolated setpoints at ``control_hz``. This keeps the arm from
    jumping at full (motor-PD-limited) speed whenever a caller's targets are
    far apart, without ever blocking the caller.

    ``gripper_position_kp`` sets the gripper's position gain apart from the arm's
    (``position_kp``): the default, 12, closes and holds without overheating the
    gripper motor during a long squeeze.

    ``gripper_max_opening_deg`` caps how far the gripper opens: targets beyond it
    are clipped like any other joint limit (left 0..cap, right -cap..0). The
    default, 65, is the gripper's full range.

    :meth:`set_released` releases the arm for posing by hand ("manual
    release"): every joint, the gripper included, keeps its damping
    (``position_kd``) but loses its stiffness, so a released arm sinks under
    gravity, damped, unless it is supported, and the gripper can be opened or
    closed by hand (it lets go of what it holds). There is no gravity
    compensation. This is not a torque-off: every motor stays enabled.
    """

    def __init__(
        self,
        port: str,
        *,
        side: OpenArmSide,
        can_adapter: OpenArmCANAdapter = "socketcan",
        dm_serial_baud: int = 921_600,
        disable_torque_on_disconnect: bool = True,
        use_can_fd: bool = True,
        can_bitrate: int = 1_000_000,
        can_data_bitrate: int = 5_000_000,
        response_timeout: float = 0.02,
        max_relative_target: float | None = None,
        position_kp: tuple[float, ...] = DEFAULT_POSITION_KP,
        position_kd: tuple[float, ...] = DEFAULT_POSITION_KD,
        gripper_position_kp: float = DEFAULT_GRIPPER_POSITION_KP,
        gripper_max_opening_deg: float = GRIPPER_MAX_OPENING_DEG,
        control_hz: float = 200.0,
        _transport: DamiaoSocketCAN | DamiaoSerial | None = None,
    ) -> None:
        if side not in {"left", "right"}:
            msg = "side must be 'left' or 'right'; OpenArm followers require explicit safety limits"
            raise ValueError(msg)
        if max_relative_target is not None and (not math.isfinite(max_relative_target) or max_relative_target <= 0):
            msg = "max_relative_target must be a finite positive number when provided"
            raise ValueError(msg)
        if len(position_kp) != self.NUM_JOINTS or len(position_kd) != self.NUM_JOINTS:
            msg = f"position_kp and position_kd must each contain {self.NUM_JOINTS} values"
            raise ValueError(msg)
        if not math.isfinite(gripper_position_kp) or gripper_position_kp < 0:
            msg = "gripper_position_kp must be a finite number of at least 0"
            raise ValueError(msg)
        if not math.isfinite(gripper_max_opening_deg) or not 0 < gripper_max_opening_deg <= GRIPPER_MAX_OPENING_DEG:
            msg = f"gripper_max_opening_deg must be above 0 and at most {GRIPPER_MAX_OPENING_DEG:g}"
            raise ValueError(msg)
        if not math.isfinite(control_hz) or control_hz <= 0:
            msg = "control_hz must be a finite positive number"
            raise ValueError(msg)
        super().__init__(
            port,
            can_adapter=can_adapter,
            dm_serial_baud=dm_serial_baud,
            use_can_fd=use_can_fd,
            can_bitrate=can_bitrate,
            can_data_bitrate=can_data_bitrate,
            response_timeout=response_timeout,
            _transport=_transport,
        )
        self.side = side
        self.disable_torque_on_disconnect = disable_torque_on_disconnect
        self.max_relative_target = max_relative_target
        # The gripper's gain is its own setting: it replaces the last entry of ``position_kp``.
        self.position_kp = (*position_kp[:-1], float(gripper_position_kp))
        self.position_kd = position_kd
        self._limits = dict(LEFT_JOINT_LIMITS_DEG if side == "left" else RIGHT_JOINT_LIMITS_DEG)
        cap = float(gripper_max_opening_deg)
        self._limits["gripper"] = (0.0, cap) if side == "left" else (-cap, 0.0)

        self._control_period = 1.0 / control_hz
        self._motion_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._motion_thread: threading.Thread | None = None
        self._motion_error: Exception | None = None
        # All in JOINT_ORDER, degrees. `_commanded` is the loop's current setpoint;
        # `_traj_start`/`_traj_goal`/`_traj_start_time`/`_traj_goal_time` describe the
        # in-flight ramp it is interpolating along.
        self._commanded: np.ndarray | None = None
        self._traj_start: np.ndarray | None = None
        self._traj_goal: np.ndarray | None = None
        self._traj_start_time = 0.0
        self._traj_goal_time = 0.0
        self._released = False
        self._stiff_since: float | None = None
        """When the arm was last held again after a release; its stiffness ramps up from then."""
        self._release_acks = 0
        """Ticks whose zero-stiffness (released) commands every motor acknowledged, so a release returns only
        once the motors surely have it."""
        self._tick_sent = threading.Condition()

    def check_not_released(self) -> None:
        """Raise ``RuntimeError`` while the arm is released for posing by hand."""
        if self._released:
            msg = f"The {self.side} arm is released for posing by hand; hold it again before sending actions"
            raise RuntimeError(msg)

    @property
    def released(self) -> bool:
        """Whether the arm, gripper included, is released for posing by hand."""
        return self._released

    def set_released(self, *, released: bool) -> None:
        """Release the arm joints for posing by hand, or hold them again where they are now.

        Releasing keeps the damping and drops the stiffness of every joint, the gripper's too, so the
        gripper lets go and moves by hand; ``send_action`` raises until the arm is held again. Holding
        again reads the measured position of every joint, the gripper's included, makes it the target,
        and brings the stiffness back over :data:`RELEASE_RAMP_S`, so arm and gripper stay where they
        were left, without a jump.

        Holding again raises ``ValueError`` (from :meth:`still_position`) while an arm joint moves
        faster than :data:`RELEASE_MAX_SPEED_DEG_S` or reads no valid position, and ``ConnectionError``
        unless every motor answers that reading; the arm stays released.

        Raises:
            RuntimeError: Not connected, or the motors did not acknowledge the release in time
                ("release unconfirmed"): actions stay refused, but the arm may still be stiff. The
                experimental Damiao USB serial adapter checks no replies, so it never confirms a release.
        """
        with self._motion_lock:
            if self._commanded is None:
                msg = "OpenArmFollower must be connected before releasing it"
                raise RuntimeError(msg)
        if released:
            with self._motion_lock:
                self._released = True
            # Return once every motor has acknowledged a tick sent with zero stiffness. Actions stay refused either way.
            if not self._await_release_ack():
                msg = (
                    f"The {self.side} arm's release is unconfirmed: its motors did not acknowledge a zero-stiffness "
                    "command, so it may still be stiff"
                )
                raise RuntimeError(msg)
            return
        if not self._released:
            return  # held already: a second hold must not restart the stiffness ramp
        self.hold_at(self.still_position())

    def hold_at(self, positions: np.ndarray) -> None:
        """Hold a released arm at ``positions`` (from :meth:`still_position`), ramping its stiffness up.

        The gripper is held at its measured opening too. Separate from the reading so a pair can check
        both arms before either stiffens.
        """
        if not self._released:
            return
        with self._motion_lock:
            held = np.array(positions, dtype=np.float64)  # the gripper too: held where it was left
            self._commanded = held
            self._traj_start = held.copy()
            self._traj_goal = held.copy()
            self._traj_start_time = time.monotonic()
            self._traj_goal_time = 0.0
            self._stiff_since = time.monotonic()
            self._released = False

    def still_position(self) -> np.ndarray:
        """Read the arm's position now, for holding it there.

        Returns:
            The measured joint positions in ``JOINT_ORDER``, degrees.

        Raises:
            ValueError: A reading is not finite, or an arm joint moves faster than
                :data:`RELEASE_MAX_SPEED_DEG_S` (the arm is still falling or being moved).
            ConnectionError: A motor did not answer this reading (no cached state is used).
        """
        with self._transport_lock:
            try:
                states = self._transport.read_states(fresh=True)
            except ConnectionError as error:
                msg = f"The {self.side} arm did not report a fresh position from every motor: not held again ({error})"
                raise ConnectionError(msg) from error
        positions = np.array([states[name].position for name in self.JOINT_ORDER], dtype=np.float64)
        speeds = np.abs(np.array([states[name].velocity for name in self.JOINT_ORDER[_ARM_JOINTS]], dtype=np.float64))
        if not (np.isfinite(positions).all() and np.isfinite(speeds).all()):
            msg = f"The {self.side} arm reports no valid position: not held again"
            raise ValueError(msg)
        if float(np.max(speeds)) > RELEASE_MAX_SPEED_DEG_S:
            msg = (
                f"The {self.side} arm still moves ({float(np.max(speeds)):.0f} deg/s): "
                "hold it still, then hold it again"
            )
            raise ValueError(msg)
        return positions

    def _await_release_ack(self, timeout: float = 0.5) -> bool:
        """Wait until every motor has acknowledged one more tick sent with zero stiffness.

        Returns:
            Whether they did within ``timeout``.
        """
        with self._tick_sent:
            target = self._release_acks + 1
            return self._tick_sent.wait_for(lambda: self._release_acks >= target, timeout=timeout)

    def connect(self) -> None:
        """Connect, validate all eight motors, and start the motion loop.

        Connecting a connected follower does nothing: a released arm stays released. If the
        start-up fails after the motors were enabled, they are disabled again and the bus closed.
        """
        if self._transport.is_connected:
            return
        self._transport.connect()
        try:
            with self._transport_lock:
                states = self._transport.read_states()
            commanded = np.array([states[name].position for name in self.JOINT_ORDER], dtype=np.float64)
            with self._motion_lock:
                self._commanded = commanded
                self._traj_start = commanded.copy()
                self._traj_goal = commanded.copy()
                self._traj_start_time = time.monotonic()
                self._traj_goal_time = 0.0
                self._motion_error = None
                self._released = False
                self._stiff_since = None
            if self._motion_thread is None or not self._motion_thread.is_alive():
                self._stop_event.clear()
                self._motion_thread = threading.Thread(target=self._motion_loop, daemon=True)
                self._motion_thread.start()
        except BaseException:
            with self._motion_lock:
                self._commanded = None
            with contextlib.suppress(Exception):
                self._transport.disconnect(disable_torque=True)
            raise

    def disconnect(self) -> None:
        """Stop the motion loop and release the CAN transport, disabling torque by default.

        The motion state goes with it: until the next :meth:`connect`, actions and releases are
        refused as before the first one.
        """
        self._stop_event.set()
        if self._motion_thread is not None:
            self._motion_thread.join(timeout=1.0)
            self._motion_thread = None
        with self._motion_lock:
            self._commanded = None
            self._traj_start = None
            self._traj_goal = None
            self._traj_start_time = 0.0
            self._traj_goal_time = 0.0
            self._motion_error = None
            self._released = False
            self._stiff_since = None
        self._transport.disconnect(disable_torque=self.disable_torque_on_disconnect)

    def get_observation(self) -> RobotObservation:
        """Return positions, velocities, and torques from all motors.

        Raises ``RuntimeError`` (:meth:`check_motion`) once the motion loop stopped on a transport error:
        the arm no longer follows commands, so its owner should tear the driver down.
        """
        self.check_motion()
        return self._observation()

    def check_motion(self) -> None:
        """Raise ``RuntimeError`` if the motion loop stopped on a transport error."""
        error = self._motion_error
        if error is not None:
            msg = f"The {self.side} arm's motion loop stopped: {error}"
            raise RuntimeError(msg) from error

    def validate_action(self, action: np.ndarray, goal_time: float) -> None:
        """Raise ``ValueError`` unless ``action`` is a finite 8-element target and ``goal_time`` is valid."""
        if action.shape != (self.NUM_JOINTS,):
            msg = f"Expected action shape ({self.NUM_JOINTS},), got {action.shape}"
            raise ValueError(msg)
        if not np.isfinite(action).all():
            msg = "OpenArm actions must contain only finite values"
            raise ValueError(msg)
        if not math.isfinite(goal_time) or goal_time < 0:
            msg = "goal_time must be a finite, non-negative number"
            raise ValueError(msg)

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        """Clip a full 8-element degree position target and hand it to the motion loop.

        Returns immediately without touching the transport. The background
        motion loop ramps toward ``action`` over ``goal_time`` seconds
        (``0`` requests an immediate jump, matched at the next control tick).
        """
        self.validate_action(action, goal_time)
        if self._motion_error is not None:
            raise self._motion_error
        self.check_not_released()
        with self._motion_lock:
            reference = self._commanded
        if reference is None:
            msg = "OpenArmFollower must be connected before sending actions"
            raise RuntimeError(msg)

        max_relative_target = self.max_relative_target
        target = np.empty(self.NUM_JOINTS, dtype=np.float64)
        for index, name in enumerate(self.JOINT_ORDER):
            lower, upper = self._limits[name]
            value = float(np.clip(action[index], lower, upper))
            if max_relative_target is not None:
                value = float(
                    np.clip(value, reference[index] - max_relative_target, reference[index] + max_relative_target),
                )
            target[index] = value

        with self._motion_lock:
            self._traj_start = self._commanded if self._commanded is not None else reference
            self._traj_goal = target
            self._traj_start_time = time.monotonic()
            self._traj_goal_time = goal_time

    def _motion_loop(self) -> None:
        """Stream interpolated setpoints toward the latest goal at ``control_hz``."""
        while not self._stop_event.is_set():
            tick_start = time.perf_counter()
            with self._motion_lock:
                start, goal = self._traj_start, self._traj_goal
                start_time, goal_time = self._traj_start_time, self._traj_goal_time
                released, stiff_since = self._released, self._stiff_since
                generation = (start_time, released)
            if goal is not None:
                fraction = 1.0 if goal_time <= 0 else min(1.0, (time.monotonic() - start_time) / goal_time)
                commanded = start + fraction * (goal - start)
                stiffness = 0.0 if released else self._stiffness(stiff_since)
                commands = {
                    name: (
                        self.position_kp[index] * stiffness,
                        self.position_kd[index],
                        float(commanded[index]),
                    )
                    for index, name in enumerate(self.JOINT_ORDER)
                }
                try:
                    with self._transport_lock:
                        acknowledged = self._transport.send_positions(commands)
                except Exception as error:  # noqa: BLE001 - surfaced via send_action and get_observation
                    self._motion_error = error
                    with self._tick_sent:
                        self._tick_sent.notify_all()
                    return
                with self._motion_lock:
                    # A hold or a release in between set its own target: this tick's is stale.
                    if (self._traj_start_time, self._released) == generation:
                        self._commanded = commanded
                if released and acknowledged:
                    with self._tick_sent:
                        self._release_acks += 1
                        self._tick_sent.notify_all()
            elapsed = time.perf_counter() - tick_start
            self._stop_event.wait(max(0.0, self._control_period - elapsed))

    @staticmethod
    def _stiffness(stiff_since: float | None) -> float:
        """The share of the arm joints' stiffness to use: ramping up after a release, else all of it.

        Returns:
            A factor from 0 to 1 for the arm joints' ``position_kp``.
        """
        if stiff_since is None:
            return 1.0
        return min(1.0, (time.monotonic() - stiff_since) / RELEASE_RAMP_S)


@export_config(class_path="physicalai_openarm_plugin.OpenArmLeader")
class OpenArmLeader(_OpenArmBase):
    """Direct, read-only OpenArm leader for hand-guided unilateral teleoperation."""

    def __init__(
        self,
        port: str,
        *,
        manual_control: bool = True,
        can_adapter: OpenArmCANAdapter = "socketcan",
        dm_serial_baud: int = 921_600,
        use_can_fd: bool = True,
        can_bitrate: int = 1_000_000,
        can_data_bitrate: int = 5_000_000,
        response_timeout: float = 0.02,
        _transport: DamiaoSocketCAN | DamiaoSerial | None = None,
    ) -> None:
        super().__init__(
            port,
            can_adapter=can_adapter,
            dm_serial_baud=dm_serial_baud,
            use_can_fd=use_can_fd,
            can_bitrate=can_bitrate,
            can_data_bitrate=can_data_bitrate,
            response_timeout=response_timeout,
            _transport=_transport,
        )
        self.manual_control = manual_control

    def connect(self) -> None:
        """Connect and leave torque disabled when configured for hand guidance.

        If disabling the torque fails, the bus is closed (disabling once more on the way) before the error
        is raised, so no motor is left enabled behind a failed connection.
        """
        if self._transport.is_connected:
            return
        self._transport.connect()
        if not self.manual_control:
            return
        try:
            self._transport.disable_torque()
        except BaseException:
            with contextlib.suppress(Exception):
                self._transport.disconnect(disable_torque=True)
            raise

    def disconnect(self) -> None:
        """Release the leader bus and retain its manual-control torque state."""
        self._transport.disconnect(disable_torque=self.manual_control)

    def get_observation(self) -> RobotObservation:
        """Return the leader's current degree positions and measured state."""
        return self._observation()

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        """Ignore runtime writes because OpenArm leader feedback is unsupported."""
        _ = action, goal_time
