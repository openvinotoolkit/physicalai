from __future__ import annotations

import time

import numpy as np
import pytest

from physicalai_openarm_plugin.bimanual import BimanualOpenArmFollower
from physicalai_openarm_plugin.constants import DEFAULT_POSITION_KP, OPENARM_JOINT_ORDER
from physicalai_openarm_plugin.damiao import MotorState
from physicalai_openarm_plugin.openarm import RELEASE_MAX_SPEED_DEG_S, RELEASE_RAMP_S, OpenArmFollower


class FakeTransport:
    def __init__(self) -> None:
        self.is_connected = False
        self.commands: dict[str, tuple[float, float, float]] = {}
        self.states = {name: MotorState(float(index), 1.0, 0.0, 30.0, 31.0) for index, name in enumerate(OPENARM_JOINT_ORDER)}
        self.stale = False
        """Fresh reads fail: a motor answers no refresh (only cached states would be left)."""
        self.acknowledged = True
        self.send_error: Exception | None = None
        self.disconnects: list[bool] = []

    def connect(self) -> None:
        self.is_connected = True

    def disconnect(self, *, disable_torque: bool) -> None:
        self.disconnects.append(disable_torque)
        self.is_connected = False

    def disable_torque(self) -> None:
        pass

    def read_states(self, *, fresh: bool = False) -> dict[str, MotorState]:
        if fresh and self.stale:
            msg = "No state response from OpenArm motors: elbow"
            raise ConnectionError(msg)
        return self.states

    def send_positions(self, commands: dict[str, tuple[float, float, float]]) -> bool:
        if self.send_error is not None:
            raise self.send_error
        self.commands = commands
        return self.acknowledged

    def move(self, offset: float, velocity: float = 1.0) -> None:
        self.states = {
            name: MotorState(float(index) + offset, velocity, 0.0, 30.0, 31.0)
            for index, name in enumerate(OPENARM_JOINT_ORDER)
        }


def _follower(side: str = "right") -> tuple[OpenArmFollower, FakeTransport]:
    transport = FakeTransport()
    follower = OpenArmFollower(f"can-{side}", side=side, control_hz=1000.0, _transport=transport)
    follower.connect()
    return follower, transport


def test_release_drops_stiffness_keeps_damping_and_refuses_actions() -> None:
    follower, transport = _follower()

    follower.set_released(released=True)

    assert follower.released
    for kp, kd, _ in transport.commands.values():
        assert kp == 0.0
        assert kd > 0.0
    with pytest.raises(RuntimeError, match="released"):
        follower.send_action(np.zeros(8, dtype=np.float32))
    follower.disconnect()


def test_hold_again_keeps_the_pose_it_was_left_in_and_ramps_stiffness() -> None:
    follower, transport = _follower()
    follower.set_released(released=True)
    transport.move(10.0)  # posed by hand

    follower.set_released(released=False)
    time.sleep(0.02)

    assert not follower.released
    ramping = transport.commands["shoulder_pitch"]
    assert ramping[2] == pytest.approx(10.0)
    assert 0.0 < ramping[0] < DEFAULT_POSITION_KP[0]
    time.sleep(RELEASE_RAMP_S + 0.05)
    assert transport.commands["shoulder_pitch"][0] == pytest.approx(DEFAULT_POSITION_KP[0])
    assert transport.commands["gripper"][2] == pytest.approx(17.0)
    follower.send_action(np.full(8, 10.0, dtype=np.float32), goal_time=0.01)
    follower.disconnect()


def test_hold_is_refused_while_the_arm_still_moves() -> None:
    follower, transport = _follower()
    follower.set_released(released=True)
    transport.move(5.0, velocity=RELEASE_MAX_SPEED_DEG_S * 2)

    with pytest.raises(ValueError, match="still moves"):
        follower.set_released(released=False)

    assert follower.released
    follower.disconnect()


def test_bimanual_holds_neither_arm_when_one_still_moves() -> None:
    left, left_transport = _follower("left")
    right, right_transport = _follower("right")
    robot = BimanualOpenArmFollower(left, right)
    robot.set_released(released=True)
    right_transport.move(5.0, velocity=RELEASE_MAX_SPEED_DEG_S * 2)

    assert robot.released == ("left", "right")
    with pytest.raises(ValueError, match="still moves"):
        robot.set_released(released=False)
    assert robot.released == ("left", "right")
    with pytest.raises(RuntimeError, match="released"):
        robot.send_action(np.zeros(16, dtype=np.float32))

    right_transport.move(5.0)
    robot.set_released(released=False)
    assert robot.released == ()
    _ = left_transport
    left.disconnect()
    right.disconnect()


def test_gripper_gain_is_its_own_setting() -> None:
    transport = FakeTransport()
    follower = OpenArmFollower("can0", side="left", gripper_position_kp=20.0, control_hz=1000.0, _transport=transport)
    follower.connect()
    time.sleep(0.02)

    assert transport.commands["gripper"][0] == pytest.approx(20.0)
    assert transport.commands["wrist_roll"][0] == pytest.approx(DEFAULT_POSITION_KP[6])
    assert OpenArmFollower("can0", side="left", _transport=FakeTransport()).position_kp[-1] == 12.0
    with pytest.raises(ValueError, match="gripper_position_kp"):
        OpenArmFollower("can0", side="left", gripper_position_kp=-1.0, _transport=FakeTransport())
    follower.disconnect()


def test_release_is_unconfirmed_until_the_motors_acknowledge_it() -> None:
    follower, transport = _follower()
    transport.acknowledged = False  # sends go out, but replies are missing (bus recovering)

    with pytest.raises(RuntimeError, match="unconfirmed"):
        follower.set_released(released=True)

    assert follower.released  # actions stay refused
    with pytest.raises(RuntimeError, match="released"):
        follower.send_action(np.zeros(8, dtype=np.float32))
    transport.acknowledged = True
    follower.set_released(released=True)  # confirmed once replies are back
    follower.disconnect()


def test_hold_needs_a_fresh_reply_from_every_motor() -> None:
    follower, transport = _follower()
    follower.set_released(released=True)
    transport.stale = True

    with pytest.raises(ConnectionError, match="fresh position"):
        follower.set_released(released=False)

    assert follower.released
    for kp, _, _ in transport.commands.values():
        assert kp == 0.0
    follower.disconnect()


def test_connecting_again_keeps_a_released_arm_released() -> None:
    follower, transport = _follower()
    follower.set_released(released=True)

    follower.connect()
    time.sleep(0.02)

    assert follower.released
    for kp, _, _ in transport.commands.values():
        assert kp == 0.0
    follower.disconnect()


def test_failed_start_disables_the_motors_and_closes_the_bus() -> None:
    transport = FakeTransport()

    def fail(*, fresh: bool = False) -> dict[str, MotorState]:
        _ = fresh
        msg = "No state response from OpenArm motors: elbow"
        raise ConnectionError(msg)

    transport.read_states = fail  # type: ignore[method-assign]
    follower = OpenArmFollower("can0", side="left", control_hz=1000.0, _transport=transport)

    with pytest.raises(ConnectionError):
        follower.connect()

    assert transport.disconnects == [True]
    assert not follower.is_connected()
    with pytest.raises(RuntimeError, match="connected"):
        follower.send_action(np.zeros(8, dtype=np.float32))


def test_observation_fails_once_the_motion_loop_stopped() -> None:
    follower, transport = _follower()
    follower.get_observation()

    transport.send_error = ConnectionError("No state response from OpenArm motors: elbow")
    time.sleep(0.05)

    with pytest.raises(RuntimeError, match="motion loop stopped"):
        follower.get_observation()
    follower.disconnect()


@pytest.mark.parametrize("released", [False, True])
def test_disconnected_follower_refuses_actions_as_before_connecting(*, released: bool) -> None:
    follower, _ = _follower()
    follower.send_action(np.full(8, 10.0, dtype=np.float32), goal_time=0.01)
    if released:
        follower.set_released(released=True)

    follower.disconnect()

    assert not follower.released
    with pytest.raises(RuntimeError, match="must be connected before sending actions"):
        follower.send_action(np.zeros(8, dtype=np.float32))
    with pytest.raises(RuntimeError, match="must be connected before releasing"):
        follower.set_released(released=True)


def test_bimanual_refuses_a_partly_invalid_action_before_either_arm_moves() -> None:
    left, left_transport = _follower("left")
    right, _ = _follower("right")
    robot = BimanualOpenArmFollower(left, right)
    time.sleep(0.02)
    before = dict(left_transport.commands)
    action = np.full(16, 10.0, dtype=np.float32)
    action[12] = np.nan  # right arm only

    with pytest.raises(ValueError, match="finite"):
        robot.send_action(action, goal_time=0.0)
    time.sleep(0.02)

    assert left_transport.commands == before
    left.disconnect()
    right.disconnect()
