from __future__ import annotations

import math

import can
import pytest

from physicalai_openarm_plugin.constants import CAN_CMD_DISABLE
from physicalai_openarm_plugin.damiao import BUS_RECOVERY_GRACE, DamiaoSocketCAN
from physicalai_openarm_plugin.openarm import OpenArmLeader


def test_mit_position_round_trip_and_state_decode() -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    frame = transport._encode_mit("dm8009", 240.0, 5.0, 45.0)  # noqa: SLF001
    assert len(frame) == 8

    state = transport._decode_state(  # noqa: SLF001
        bytes((0, 0x80, 0x00, 0x80, 0x08, 0x00, 30, 31)),
        "dm8009",
    )
    assert math.isclose(state.position, 0.0, abs_tol=0.1)
    assert state.temp_mos == 30.0
    assert state.temp_rotor == 31.0


class _FakeBus:
    """Answers refresh requests for motor 1 until ``down`` simulates a bus-off."""

    def __init__(self) -> None:
        self.down = False
        self.pending: list[can.Message] = []

    def send(self, message: can.Message) -> None:
        if self.down:
            msg = "bus-off"
            raise can.CanOperationError(msg)
        self.pending.append(can.Message(arbitration_id=17, data=bytes((1, 0x80, 0, 0x80, 0x08, 0, 30, 31))))

    def recv(self, timeout: float) -> can.Message | None:
        return self.pending.pop(0) if self.pending else None


def test_read_states_rides_out_a_short_bus_off() -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    bus = _FakeBus()
    transport._bus = bus  # noqa: SLF001

    bus.down = True
    with pytest.raises(can.CanOperationError):  # no healthy poll yet, e.g. during connect
        transport.read_states()

    bus.down = False
    healthy = transport.read_states()
    bus.down = True
    assert transport.read_states() == healthy  # cached during the grace window
    transport.send_positions({"joint_1": (10.0, 1.0, 0.0)})  # dropped tick, no raise

    transport._healthy_at -= BUS_RECOVERY_GRACE  # noqa: SLF001
    with pytest.raises(can.CanOperationError):
        transport.read_states()


class _SilentBus(_FakeBus):
    """Accepts every frame; motor 1 answers only while ``answering``."""

    def __init__(self) -> None:
        super().__init__()
        self.answering = True

    def send(self, message: can.Message) -> None:
        if self.answering:
            super().send(message)

    def shutdown(self) -> None:
        pass


def test_send_positions_fails_once_a_motor_stays_silent_past_the_grace() -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    bus = _SilentBus()
    transport._bus = bus  # noqa: SLF001

    assert transport.send_positions({"joint_1": (10.0, 1.0, 0.0)}) is True
    bus.answering = False
    assert transport.send_positions({"joint_1": (10.0, 1.0, 0.0)}) is False  # within the grace
    transport._healthy_at -= BUS_RECOVERY_GRACE  # noqa: SLF001
    with pytest.raises(ConnectionError, match="joint_1"):
        transport.send_positions({"joint_1": (10.0, 1.0, 0.0)})


def test_fresh_read_ignores_the_cache_during_the_grace() -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    bus = _SilentBus()
    transport._bus = bus  # noqa: SLF001
    transport.read_states()
    bus.answering = False

    assert transport.read_states()  # cached
    with pytest.raises(ConnectionError, match="joint_1"):
        transport.read_states(fresh=True)


def test_reconnect_needs_fresh_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    bus = _SilentBus()
    monkeypatch.setattr(can, "Bus", lambda **_: bus)
    transport.connect()
    transport.disconnect(disable_torque=True)

    bus.answering = False  # the motor lost power between the sessions
    with pytest.raises(ConnectionError, match="joint_1"):
        transport.connect()
    assert not transport.is_connected


class _NoDisableAckBus(_SilentBus):
    """Motor 1 answers everything but torque disable; records the disable commands and the shutdown."""

    def __init__(self) -> None:
        super().__init__()
        self.disables = 0
        self.shut_down = False

    def send(self, message: can.Message) -> None:
        if bytes(message.data) == bytes([0xFF] * 7 + [CAN_CMD_DISABLE]):
            self.disables += 1
            return
        super().send(message)

    def shutdown(self) -> None:
        self.shut_down = True


def test_torque_disable_needs_every_reply_even_within_the_grace() -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    bus = _SilentBus()
    transport._bus = bus  # noqa: SLF001
    transport.disable_torque()
    transport.read_states()  # recently healthy
    bus.answering = False

    with pytest.raises(ConnectionError, match="torque disable: joint_1"):
        transport.disable_torque()


def test_leader_closes_the_bus_when_a_motor_does_not_ack_torque_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = _NoDisableAckBus()
    monkeypatch.setattr(can, "Bus", lambda **_: bus)
    transport = DamiaoSocketCAN("can1", {"joint_1": (1, 17, "dm8009")})
    leader = OpenArmLeader("can1", _transport=transport)

    with pytest.raises(ConnectionError, match="torque disable"):
        leader.connect()

    assert bus.disables == 2  # once for hand guidance, once more on the way out
    assert bus.shut_down
    assert not leader.is_connected()


def _late_reply() -> can.Message:
    return can.Message(arbitration_id=17, data=bytes((1, 0x80, 0, 0x80, 0x08, 0, 30, 31)))


def test_a_reply_queued_before_a_batch_does_not_answer_it() -> None:
    transport = DamiaoSocketCAN("can0", {"joint_1": (1, 17, "dm8009")})
    bus = _SilentBus()
    transport._bus = bus  # noqa: SLF001
    assert transport.send_positions({"joint_1": (0.0, 1.0, 0.0)}) is True
    bus.answering = False

    bus.pending.append(_late_reply())  # answers an earlier batch, after its timeout
    assert transport.send_positions({"joint_1": (0.0, 1.0, 0.0)}) is False  # release not confirmed
    bus.pending.append(_late_reply())
    with pytest.raises(ConnectionError, match="joint_1"):
        transport.read_states(fresh=True)  # not a fresh reading
    bus.pending.append(_late_reply())
    with pytest.raises(ConnectionError, match="torque disable"):
        transport.disable_torque()

    bus.answering = True
    bus.pending.append(_late_reply())
    assert transport.send_positions({"joint_1": (0.0, 1.0, 0.0)}) is True
    assert not bus.pending  # one reply per batch: the stale one was dropped, not left for the next
