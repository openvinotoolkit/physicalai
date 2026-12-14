from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from physicalai_openarm_plugin.constants import OPENARM_MOTOR_CONFIG
from physicalai_openarm_plugin.damiao import DamiaoSerial
from physicalai_openarm_plugin.openarm import OpenArmFollower


def test_damiao_serial_registers_openarm_motors_and_sends_mit_targets() -> None:
    controller = MagicMock()
    motors = {name: MagicMock() for name in ("joint_1", "gripper")}
    controller.add_damiao_motor.side_effect = motors.values()
    for motor in motors.values():
        motor.get_state.return_value = MagicMock(pos=0.0, vel=0.0, torq=0.0, t_mos=30.0, t_rotor=31.0)
    factory = MagicMock(return_value=controller)
    transport = DamiaoSerial(
        "/dev/ttyACM0",
        {"joint_1": (1, 17, "dm8009"), "gripper": (8, 24, "dm4310")},
        _controller_factory=factory,
    )

    transport.connect()
    assert transport.send_positions({"joint_1": (240.0, 5.0, 45.0)}) is False  # sent, but unconfirmed
    transport.disconnect(disable_torque=True)

    factory.assert_called_once_with(serial_port="/dev/ttyACM0", baud=921_600)
    assert controller.add_damiao_motor.call_count == 2
    controller.enable_all.assert_called_once()
    motors["joint_1"].send_mit.assert_called_once_with(math.radians(45.0), 0.0, 240.0, 5.0, 0.0)
    controller.disable_all.assert_called_once()
    controller.close.assert_called_once()


def _motor() -> MagicMock:
    motor = MagicMock()
    motor.get_state.return_value = MagicMock(pos=0.0, vel=0.0, torq=0.0, t_mos=30.0, t_rotor=31.0)
    return motor


def test_follower_release_is_unconfirmed_on_the_serial_adapter() -> None:
    controller = MagicMock()
    controller.add_damiao_motor.side_effect = lambda *_: _motor()
    transport = DamiaoSerial("/dev/ttyACM0", OPENARM_MOTOR_CONFIG, _controller_factory=MagicMock(return_value=controller))
    follower = OpenArmFollower("/dev/ttyACM0", side="left", can_adapter="damiao", control_hz=1000.0, _transport=transport)
    follower.connect()

    with pytest.raises(RuntimeError, match="unconfirmed"):
        follower.set_released(released=True)

    assert follower.released  # actions stay refused
    follower.disconnect()
