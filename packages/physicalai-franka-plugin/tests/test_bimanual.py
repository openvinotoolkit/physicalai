from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from physicalai_franka_plugin.bimanual import BimanualFrankaFR3
from physicalai_franka_plugin.robot import FrankaFR3

from physicalai.config import Config
from physicalai.robot import Robot


class _FakeArm:
    def __init__(self, host: str, *, gripper_enabled: bool = False) -> None:
        self.host = host
        self.gripper_enabled = gripper_enabled
        self.cpus = None
        self.connected = False
        self.actions: list[tuple[np.ndarray, float]] = []

    @property
    def joint_names(self) -> list[str]:
        names = [f"fr3_joint{i}" for i in range(1, 8)]
        return [*names, "gripper"] if self.gripper_enabled else names

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ()

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected

    def get_observation(self) -> SimpleNamespace:
        return SimpleNamespace(
            joint_positions=np.arange(len(self.joint_names), dtype=np.float32),
            timestamp=1.0,
            sensor_data={"velocities": np.zeros(len(self.joint_names), dtype=np.float32)},
            images=None,
        )

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        self.actions.append((np.asarray(action), goal_time))


def test_bimanual_protocol_and_joint_order() -> None:
    robot = BimanualFrankaFR3(_FakeArm("left"), _FakeArm("right"))  # type: ignore[arg-type]

    assert isinstance(robot, Robot)
    assert robot.joint_names == [
        *(f"left_fr3_joint{i}" for i in range(1, 8)),
        *(f"right_fr3_joint{i}" for i in range(1, 8)),
    ]
    assert robot.device_ids == ()


def test_bimanual_connect_observe_and_send_action() -> None:
    left = _FakeArm("left")
    right = _FakeArm("right")
    robot = BimanualFrankaFR3(left, right)  # type: ignore[arg-type]

    robot.connect()
    assert robot.is_connected()
    observation = robot.get_observation()
    assert observation.joint_positions.shape == (14,)
    assert observation.sensor_data is not None
    assert observation.sensor_data["velocities"].shape == (14,)

    action = np.arange(14, dtype=np.float32)
    robot.send_action(action, goal_time=0.25)
    np.testing.assert_array_equal(left.actions[0][0], action[:7])
    np.testing.assert_array_equal(right.actions[0][0], action[7:])
    assert left.actions[0][1] == pytest.approx(0.25)
    robot.disconnect()
    assert not robot.is_connected()


def test_bimanual_rejects_mismatched_layout_or_hosts() -> None:
    with pytest.raises(ValueError, match="same gripper_enabled"):
        BimanualFrankaFR3(_FakeArm("left"), _FakeArm("right", gripper_enabled=True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="different FCI hosts"):
        BimanualFrankaFR3(_FakeArm("same"), _FakeArm("same"))  # type: ignore[arg-type]


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux only")
def test_settings_apply_only_when_neither_arm_needs_a_reconnect() -> None:
    def arms(left_cpu: object = None, right_cpu: object = None, **right: float) -> BimanualFrankaFR3:
        return BimanualFrankaFR3(FrankaFR3("left", cpu=left_cpu), FrankaFR3("right", cpu=right_cpu, **right))

    robot = arms()
    assert robot.apply_settings(Config.from_instance(arms(2, [3, 4])).to_dict())
    assert (robot.left.cpus, robot.right.cpus) == ((2,), (3, 4))
    assert not robot.apply_settings(Config.from_instance(arms(4, 5, dynamics_factor=0.5)).to_dict())
    assert (robot.left.cpus, robot.right.cpus) == ((2,), (3, 4))  # the left arm did not move on its own
    with pytest.raises(ValueError, match="different CPUs"):
        arms([2, 3], [3, 4])

    swap = Config.from_instance(arms(3, 2)).to_dict()
    assert not robot.apply_settings(swap)
    swap["init_args"]["right"]["init_args"]["cpu"] = [3, 5]
    with pytest.raises(ValueError, match="different CPUs"):
        robot.apply_settings(swap)
    assert (robot.left.cpus, robot.right.cpus) == ((2,), (3, 4))


def test_bimanual_cpu_handoff_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    masks = {11: {1}, 22: {2}}
    changes = []

    def pin(tid: int, cpus: set[int]) -> None:
        changes.append((tid, cpus))
        if tid == 11:
            raise OSError("denied")
        masks[tid] = cpus

    monkeypatch.setattr(os, "sched_getaffinity", masks.__getitem__, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", pin, raising=False)
    monkeypatch.setattr(Path, "iterdir", lambda self: iter([self / self.parent.name]))
    robot = BimanualFrankaFR3(FrankaFR3("left", cpu=1), FrankaFR3("right", cpu=2))
    monkeypatch.setattr(robot.left, "_arm", Mock(pid=11))
    monkeypatch.setattr(robot.right, "_arm", Mock(pid=22))
    desired = BimanualFrankaFR3(FrankaFR3("left", cpu=2), FrankaFR3("right", cpu=3))
    config = Config.from_instance(desired).to_dict()
    with pytest.raises(OSError, match="denied"):
        robot.apply_settings(config)
    assert changes == [(22, {3}), (11, {2}), (22, {2})]
    assert masks == {11: {1}, 22: {2}}
    assert (robot.left.cpus, robot.right.cpus) == ((1,), (2,))

    monkeypatch.setattr(os, "sched_setaffinity", masks.__setitem__)
    assert robot.apply_settings(config)
    rebuilt = Config.from_instance(robot).instantiate()
    assert (rebuilt.left.cpus, rebuilt.right.cpus) == ((2,), (3,))
