# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: DOC201, DOC501, D107, PLR2004

"""Minimal SocketCAN transport for OpenArm's documented Damiao MIT protocol."""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import can
from motorbridge import Controller, Mode

from physicalai_openarm_plugin.constants import (
    CAN_CMD_DISABLE,
    CAN_CMD_ENABLE,
    CAN_CMD_REFRESH,
    CAN_PARAM_ID,
    MOTOR_LIMITS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from motorbridge import Motor

# How long a SocketCAN arm may go silent before it counts as disconnected. Covers a
# bus-off plus the kernel's automatic restart (`ip link set canX type can ... restart-ms 100`).
BUS_RECOVERY_GRACE = 0.5
# Cap on the queued frames discarded before one batch (the drain never waits), so a flooded bus cannot hold it.
_MAX_DRAIN_FRAMES = 1024


@dataclass(frozen=True)
class MotorState:
    """Decoded Damiao motor state using degrees for position and velocity."""

    position: float
    velocity: float
    torque: float
    temp_mos: float
    temp_rotor: float


class DamiaoSocketCAN:
    """Own one SocketCAN interface and the fixed motors attached to it."""

    def __init__(
        self,
        port: str,
        motors: Mapping[str, tuple[int, int, str]],
        *,
        use_can_fd: bool = True,
        bitrate: int = 1_000_000,
        data_bitrate: int = 5_000_000,
        response_timeout: float = 0.02,
    ) -> None:
        self.port = port
        self.motors = dict(motors)
        self.use_can_fd = use_can_fd
        self.bitrate = bitrate
        self.data_bitrate = data_bitrate
        self.response_timeout = response_timeout
        self._bus: can.BusABC | None = None
        self._states: dict[str, MotorState] = {}
        self._healthy_at: float | None = None

    @property
    def is_connected(self) -> bool:
        """Whether the SocketCAN bus is open."""
        return self._bus is not None

    def connect(self) -> None:
        """Open the bus and require one valid response from every configured motor."""
        if self.is_connected:
            return
        try:
            self._open_and_handshake()
        except Exception:
            self.disconnect(disable_torque=True)
            raise

    def _open_and_handshake(self) -> None:
        # A new bus starts without the last session's feedback: the handshake needs fresh replies from every motor.
        self._states = {}
        self._healthy_at = None
        if self.use_can_fd:
            self._bus = can.Bus(
                interface="socketcan",
                channel=self.port,
                bitrate=self.bitrate,
                fd=True,
                data_bitrate=self.data_bitrate,
            )
        else:
            self._bus = can.Bus(interface="socketcan", channel=self.port, bitrate=self.bitrate)
        self.enable_torque()
        self._states = self.read_states(require_all=True)

    def disconnect(self, *, disable_torque: bool) -> None:
        """Optionally disable torque and release the SocketCAN resource."""
        bus = self._bus
        if bus is None:
            return
        try:
            if disable_torque:
                with contextlib.suppress(Exception):
                    self.disable_torque()
        finally:
            self._bus = None
            bus.shutdown()

    def enable_torque(self) -> None:
        """Enable all configured motors and cache any immediate responses."""
        self._send_simple_command(CAN_CMD_ENABLE)

    def disable_torque(self) -> None:
        """Disable all configured motors; raise ``ConnectionError`` unless every motor acknowledges it.

        No recovery grace applies: a motor that did not answer may still hold torque.
        """
        missing = set(self.motors) - set(self._send_simple_command(CAN_CMD_DISABLE))
        if missing:
            msg = f"OpenArm motors did not acknowledge torque disable: {', '.join(sorted(missing))} on {self.port}"
            raise ConnectionError(msg)

    def read_states(self, *, require_all: bool = True, fresh: bool = False) -> dict[str, MotorState]:
        """Refresh all motors in one batch and decode their responses.

        Within ``BUS_RECOVERY_GRACE`` of the last full response, a failed send or
        missing replies return the cached states instead of raising. With ``fresh``,
        every motor must answer this refresh: no cached state is returned.
        """
        sent = self._send_tolerating_bus_off(
            self._message(CAN_PARAM_ID, bytes((send_id, 0, CAN_CMD_REFRESH, 0, 0, 0, 0, 0)))
            for send_id, _, _ in self.motors.values()
        )
        states = self._receive_states() if sent else {}
        self._check_replies(states, require_all=require_all or fresh, grace=not fresh)
        self._states.update(states)
        return {name: self._states[name] for name in self.motors if name in self._states}

    def send_positions(self, commands: Mapping[str, tuple[float, float, float]]) -> bool:
        """Send batch MIT commands of ``(kp, kd, target_degrees)`` to motors.

        A tick lost to a short bus-off, or whose replies are missing, is tolerated for
        ``BUS_RECOVERY_GRACE`` (the motors hold their last setpoint); after that it raises,
        like :meth:`read_states`.

        Returns:
            Whether every motor answered this batch, so it surely has these commands.
        """
        sent = self._send_tolerating_bus_off(
            self._message(self.motors[name][0], self._encode_mit(self.motors[name][2], kp, kd, position_deg))
            for name, (kp, kd, position_deg) in commands.items()
        )
        if not sent:
            return False
        states = self._receive_states()
        complete = self._check_replies(states, require_all=True, grace=True)
        self._states.update(states)
        return complete

    def _check_replies(self, states: Mapping[str, MotorState], *, require_all: bool, grace: bool) -> bool:
        """Note a full set of replies, or raise for missing ones once the grace period (if any) is over.

        Returns:
            Whether every motor replied.
        """
        missing = set(self.motors) - set(states)
        if not missing:
            self._healthy_at = time.monotonic()
            return True
        if require_all and not (grace and self._recently_healthy()):
            msg = f"No state response from OpenArm motors: {', '.join(sorted(missing))} on {self.port}"
            raise ConnectionError(msg)
        return False

    def _recently_healthy(self) -> bool:
        return self._healthy_at is not None and time.monotonic() - self._healthy_at < BUS_RECOVERY_GRACE

    def _send_tolerating_bus_off(self, messages: Iterable[can.Message]) -> bool:
        """Send all messages; return False instead of raising while a bus-off is still recoverable.

        Replies already queued are discarded first (see :meth:`_drain`).
        """
        bus = self._require_bus()
        try:
            self._drain()
            for message in messages:
                bus.send(message)
        except can.CanError:
            if not self._recently_healthy():
                raise
            return False
        return True

    def _send_simple_command(self, command: int) -> dict[str, MotorState]:
        """Send ``command`` to every motor; cache and return the replies."""
        bus = self._require_bus()
        self._drain()
        for send_id, _, _ in self.motors.values():
            bus.send(self._message(send_id, bytes([0xFF] * 7 + [command])))
        states = self._receive_states()
        self._states.update(states)
        return states

    def _receive_states(self) -> dict[str, MotorState]:
        bus = self._require_bus()
        received: dict[str, MotorState] = {}
        recv_ids = {recv_id: (name, motor_type) for name, (_, recv_id, motor_type) in self.motors.items()}
        deadline = time.monotonic() + self.response_timeout
        while len(received) < len(self.motors):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            message = bus.recv(timeout=remaining)
            if message is None or message.arbitration_id not in recv_ids:
                continue
            name, motor_type = recv_ids[message.arbitration_id]
            received[name] = self._decode_state(bytes(message.data), motor_type)
        return received

    def _drain(self) -> None:
        """Discard the replies already queued, without waiting: the receive boundary of the next batch.

        They answer an earlier batch (late, after its timeout, or left by a partial send), so they must
        not count as replies to the next one: confirm a release, or pass for a fresh reading.
        """
        bus = self._require_bus()
        for _ in range(_MAX_DRAIN_FRAMES):
            if bus.recv(timeout=0.0) is None:
                return

    def _require_bus(self) -> can.BusABC:
        if self._bus is None:
            msg = "OpenArm is not connected. Call connect() first."
            raise ConnectionError(msg)
        return self._bus

    def _message(self, arbitration_id: int, data: bytes) -> can.Message:
        return can.Message(arbitration_id=arbitration_id, data=data, is_extended_id=False, is_fd=self.use_can_fd)

    @staticmethod
    def _float_to_uint(value: float, minimum: float, maximum: float, bits: int) -> int:
        value = min(max(value, minimum), maximum)
        return int((value - minimum) * ((1 << bits) - 1) / (maximum - minimum))

    @staticmethod
    def _uint_to_float(value: int, minimum: float, maximum: float, bits: int) -> float:
        return value * (maximum - minimum) / ((1 << bits) - 1) + minimum

    def _encode_mit(self, motor_type: str, kp: float, kd: float, position_deg: float) -> bytes:
        pmax, vmax, tmax = MOTOR_LIMITS[motor_type]
        q = self._float_to_uint(math.radians(position_deg), -pmax, pmax, 16)
        dq = self._float_to_uint(0.0, -vmax, vmax, 12)
        kp_value = self._float_to_uint(kp, 0.0, 500.0, 12)
        kd_value = self._float_to_uint(kd, 0.0, 5.0, 12)
        torque = self._float_to_uint(0.0, -tmax, tmax, 12)
        return bytes((
            q >> 8,
            q & 0xFF,
            dq >> 4,
            ((dq & 0xF) << 4) | (kp_value >> 8),
            kp_value & 0xFF,
            kd_value >> 4,
            ((kd_value & 0xF) << 4) | (torque >> 8),
            torque & 0xFF,
        ))

    def _decode_state(self, data: bytes, motor_type: str) -> MotorState:
        if len(data) < 8:
            msg = f"Invalid Damiao state frame length: {len(data)}"
            raise ValueError(msg)
        pmax, vmax, tmax = MOTOR_LIMITS[motor_type]
        position = self._uint_to_float((data[1] << 8) | data[2], -pmax, pmax, 16)
        velocity = self._uint_to_float((data[3] << 4) | (data[4] >> 4), -vmax, vmax, 12)
        torque = self._uint_to_float(((data[4] & 0xF) << 8) | data[5], -tmax, tmax, 12)
        return MotorState(math.degrees(position), math.degrees(velocity), torque, float(data[6]), float(data[7]))


class DamiaoSerial:
    """Experimental Damiao USB-CAN serial transport backed by ``motorbridge``."""

    def __init__(
        self,
        port: str,
        motors: Mapping[str, tuple[int, int, str]],
        *,
        baud: int = 921_600,
        _controller_factory: Callable[..., Controller] | None = None,
    ) -> None:
        if baud <= 0:
            msg = "baud must be positive"
            raise ValueError(msg)
        self.port = port
        self.motors = dict(motors)
        self.baud = baud
        self._controller: Controller | None = None
        self._motors: dict[str, Motor] = {}
        self._controller_factory = _controller_factory or Controller.from_dm_serial

    @property
    def is_connected(self) -> bool:
        """Whether the Damiao USB-CAN serial controller is open."""
        return self._controller is not None

    def connect(self) -> None:
        """Open, register, validate, and enable all documented OpenArm motors."""
        if self.is_connected:
            return
        try:
            self._controller = self._controller_factory(serial_port=self.port, baud=self.baud)
            self._motors = {
                name: self._controller.add_damiao_motor(send_id, recv_id, motor_type)
                for name, (send_id, recv_id, motor_type) in self.motors.items()
            }
            for motor in self._motors.values():
                motor.ensure_mode(Mode.MIT)
            self._controller.enable_all()
            self.read_states()
        except Exception:
            self.disconnect(disable_torque=True)
            raise

    def disconnect(self, *, disable_torque: bool) -> None:
        """Optionally disable torque, close all motor handles, and release the adapter."""
        controller = self._controller
        if controller is None:
            return
        try:
            if disable_torque:
                with contextlib.suppress(Exception):
                    controller.disable_all()
            for motor in self._motors.values():
                with contextlib.suppress(Exception):
                    motor.close()
        finally:
            self._controller = None
            self._motors = {}
            controller.close()

    def enable_torque(self) -> None:
        """Enable torque for all registered motors."""
        self._require_controller().enable_all()

    def disable_torque(self) -> None:
        """Disable torque for all registered motors."""
        self._require_controller().disable_all()

    def read_states(self, *, fresh: bool = False) -> dict[str, MotorState]:
        """Poll and return states from every configured motor (always a fresh poll; ``fresh`` is accepted)."""
        _ = fresh
        controller = self._require_controller()
        for motor in self._motors.values():
            motor.request_feedback()
        controller.poll_feedback_once()
        states: dict[str, MotorState] = {}
        for name, motor in self._motors.items():
            state = motor.get_state()
            if state is None:
                msg = f"No state response from OpenArm motor {name} on {self.port}"
                raise ConnectionError(msg)
            states[name] = MotorState(
                math.degrees(state.pos),
                math.degrees(state.vel),
                state.torq,
                state.t_mos,
                state.t_rotor,
            )
        return states

    def send_positions(self, commands: Mapping[str, tuple[float, float, float]]) -> bool:
        """Send MIT position targets, converting the degree contract to radians.

        Returns:
            Always ``False``: this adapter checks no per-command replies, so it never confirms
            that the motors have these commands (a follower's release stays unconfirmed).
        """
        for name, (kp, kd, position_deg) in commands.items():
            self._motors[name].send_mit(math.radians(position_deg), 0.0, kp, kd, 0.0)
        return False

    def _require_controller(self) -> Controller:
        if self._controller is None:
            msg = "OpenArm is not connected. Call connect() first."
            raise ConnectionError(msg)
        return self._controller
