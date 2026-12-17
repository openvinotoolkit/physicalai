# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the FR3 follower: tracker, shared buffer, 1 kHz arm process and FrankaFR3 (fake pylibfranka)."""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import multiprocessing
import os
import queue
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from physicalai_franka_plugin import robot as franka
from physicalai_franka_plugin.constants import (
    FR3_GRIPPER_WIDTH_RANGE_M,
    FR3_HOME_POSE_DEG,
    FR3_JOINT_MAX_ACCELERATION_RAD_S2,
    FR3_JOINT_MAX_EFFORT_NM,
    FR3_JOINT_MAX_JERK_RAD_S3,
    FR3_JOINT_MAX_TORQUE_RATE_NM_S,
    FR3_JOINT_MAX_VELOCITY_RAD_S,
)
from physicalai_franka_plugin.robot import FrankaFR3

from physicalai.config import Config


def _load_fakes():
    # Loaded by path: CI runs pytest with --import-mode=importlib, which keeps tests/ off sys.path.
    spec = importlib.util.spec_from_file_location("_fr3_fakes", Path(__file__).with_name("_fr3_fakes.py"))
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_fakes = _load_fakes()
START = _fakes.START
_fake_pylibfranka = _fakes._fake_pylibfranka
_FakeControl = _fakes._FakeControl
_SlowGripper = _fakes._SlowGripper




class TestFrankaFR3Construction:
    def test_defaults(self) -> None:
        robot = FrankaFR3("172.16.0.2")

        assert robot.host == "172.16.0.2"
        assert robot.gripper_enabled is True
        assert robot.realtime_config == "kEnforce"
        assert robot.goal_time == pytest.approx(0.1)
        assert robot.control_mode == "impedance"
        assert robot.joint_names == [*FrankaFR3.JOINT_ORDER, "gripper"]
        assert robot.device_ids == ()
        assert robot.limits_deg[3, 0] == pytest.approx(np.degrees(-3.0770) + 5.0)  # hardware - 5 deg

    def test_arm_only_joint_layout(self) -> None:
        robot = FrankaFR3("172.16.0.2", gripper_enabled=False)

        assert robot.joint_names == FrankaFR3.JOINT_ORDER

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"host": ""}, "host must be a non-empty"),
            ({"realtime_config": "kSometimes"}, "Invalid realtime_config"),
            ({"goal_time": 0.0}, "goal_time must be positive"),
            ({"control_mode": "velocity"}, "Invalid control_mode"),
            ({"dynamics_factor": 0.0}, "dynamics_factor"),
            ({"dynamics_factor": True}, "dynamics_factor"),
            ({"cpu": []}, "cpu must be"),
            ({"cpu": [2, -1]}, "cpu must be"),
            ({"cpu": True}, "cpu must be"),
            ({"cpu": "12"}, "cpu must be"),
            ({"cpu": [3.9]}, "cpu must be"),
            ({"cpu": [False]}, "cpu must be"),
            ({"cpu": ["4"]}, "cpu must be"),
            ({"gripper_force_n": 0.0}, "gripper_force_n"),
            ({"joint_limits": "nope"}, "joint limits"),
            ({"home_pose_deg": [0.0] * 6}, "7 joint angles"),
            ({"home_pose_deg": [0.0, -45.0, 0.0, 0.0, 0.0, 90.0, 45.0]}, "joint 4"),
            ({"home_pose_deg": [True, *FR3_HOME_POSE_DEG[1:]]}, "not booleans"),
            ({"home_pose_deg": [np.bool_(False), *FR3_HOME_POSE_DEG[1:]]}, "not booleans"),
            ({"auto_home": "false", "home_pose_deg": list(FR3_HOME_POSE_DEG)}, "must be a boolean"),
            ({"auto_home": 0}, "must be a boolean"),
            ({"auto_home": True}, "requires a home pose"),
        ],
    )
    def test_invalid_parameters_raise(self, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            FrankaFR3(**{"host": "172.16.0.2", **kwargs})

    def test_home_pose_does_not_share_the_callers_array(self) -> None:
        angles = np.array(FR3_HOME_POSE_DEG)
        arm = FrankaFR3("172.16.0.2", gripper_enabled=False, home_pose_deg=angles)
        angles[0] = 999
        np.testing.assert_array_equal(arm.home_positions, FR3_HOME_POSE_DEG)
        rebuilt = Config.from_instance(arm).instantiate()
        np.testing.assert_array_equal(rebuilt.home_positions, FR3_HOME_POSE_DEG)

    def test_reported_home_pose_bounds_are_valid_inputs(self) -> None:
        for index in range(len(FR3_HOME_POSE_DEG)):
            pose = list(FR3_HOME_POSE_DEG)
            pose[index] = 999.0
            with pytest.raises(ValueError) as error:
                FrankaFR3("172.16.0.2", home_pose_deg=pose)
            bounds = re.search(r"between (\S+) and (\S+) degrees", str(error.value))
            assert bounds is not None
            for endpoint in bounds.groups():
                pose[index] = float(endpoint)
                FrankaFR3("172.16.0.2", home_pose_deg=pose)

    def test_hold_without_home_preserves_only_the_gripper_commands(self) -> None:
        from physicalai_franka_plugin import BimanualFrankaFR3

        duo = BimanualFrankaFR3(FrankaFR3("left"), FrankaFR3("right"))
        assert duo.home_positions is None
        assert [name for name, keep in zip(duo.joint_names, duo.hold_command_mask, strict=True) if keep] == [
            "left_gripper", "right_gripper"
        ]
        assert FrankaFR3("left", gripper_enabled=False).hold_command_mask == (False,) * 7

    def test_home_pose_follows_the_joint_layout(self) -> None:
        home = [0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0]

        assert FrankaFR3("172.16.0.2").home_positions is None
        arm_only = FrankaFR3("172.16.0.2", gripper_enabled=False, home_pose_deg=home)
        np.testing.assert_array_equal(arm_only.home_positions, home)
        with_hand = FrankaFR3("172.16.0.2", home_pose_deg=home).home_positions
        np.testing.assert_array_equal(with_hand[:7], home)
        assert np.isnan(with_hand[7])  # the trajectory preserves the preparation command
        assert arm_only.pre_home_positions is None
        preparation = FrankaFR3("172.16.0.2", home_pose_deg=home).pre_home_positions
        assert np.isnan(preparation[:7]).all()
        assert preparation[7] == FR3_GRIPPER_WIDTH_RANGE_M[1]

    def test_exports_recipe(self) -> None:
        robot = FrankaFR3("172.16.0.2", gripper_enabled=False)

        assert Config.from_instance(robot)["init_args"] == {
            "host": "172.16.0.2",
            "gripper_enabled": False,
        }

    def test_connect_requires_pylibfranka(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "pylibfranka", None)  # makes the import fail even where installed
        robot = FrankaFR3("172.16.0.2")

        with pytest.raises(ImportError, match="pylibfranka"):
            robot.connect()

    def test_send_action_and_observation_require_a_running_loop(self) -> None:
        robot = FrankaFR3("172.16.0.2", gripper_enabled=False)

        with pytest.raises(ConnectionError, match="not running"):
            robot.get_observation()
        with pytest.raises(ConnectionError, match="not running"):
            robot.send_action(np.zeros(7))
        robot.disconnect()  # no-op without connect


def _simulate(target_fn, seconds: float, factor: float = 0.3):
    dt = 0.001
    tracker = franka.JerkLimitedTracker(
        np.zeros(7),
        factor * np.asarray(FR3_JOINT_MAX_VELOCITY_RAD_S),
        factor * np.asarray(FR3_JOINT_MAX_ACCELERATION_RAD_S2),
        factor * np.asarray(FR3_JOINT_MAX_JERK_RAD_S3),
    )
    positions = np.array([tracker.step(target_fn(k * dt), dt) for k in range(int(seconds / dt))])
    velocity = np.diff(positions, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    jerk = np.diff(acceleration, axis=0) / dt
    return positions, velocity, acceleration, jerk


@pytest.mark.parametrize("factor", [0.3, 1.0])
def test_tracker_respects_limits_for_a_large_step(factor: float) -> None:
    positions, velocity, acceleration, jerk = _simulate(lambda _t: np.full(7, 1.0), 6.0, factor)
    margin = 1.0 + 1e-6
    assert np.all(np.abs(velocity) <= factor * np.asarray(FR3_JOINT_MAX_VELOCITY_RAD_S) * margin)
    assert np.all(np.abs(acceleration) <= factor * np.asarray(FR3_JOINT_MAX_ACCELERATION_RAD_S2) * margin)
    assert np.all(np.abs(jerk) <= factor * np.asarray(FR3_JOINT_MAX_JERK_RAD_S3) * margin)
    assert np.max(positions) < 1.0 + np.radians(0.1)  # no meaningful overshoot
    assert np.allclose(positions[-1], 1.0, atol=1e-4)


def test_tracker_smooths_a_25hz_zero_order_hold_stream() -> None:
    def gello(t: float) -> np.ndarray:  # GELLO sampled at 25 Hz, held between samples
        return np.full(7, 0.3 * np.sin(2 * np.pi * 1.5 * (np.floor(t * 25) / 25)))

    _positions, velocity, acceleration, jerk = _simulate(gello, 4.0)
    assert np.all(np.abs(velocity) <= 0.3 * np.asarray(FR3_JOINT_MAX_VELOCITY_RAD_S) * (1 + 1e-6))
    assert np.all(np.abs(acceleration) <= 0.3 * np.asarray(FR3_JOINT_MAX_ACCELERATION_RAD_S2) * (1 + 1e-6))
    assert np.all(np.abs(jerk) <= 0.3 * np.asarray(FR3_JOINT_MAX_JERK_RAD_S3) * (1 + 1e-6))


def test_tracker_holds_still_at_the_target() -> None:
    tracker = franka.JerkLimitedTracker(np.ones(7), np.ones(7), np.ones(7), np.ones(7) * 100)
    for _ in range(100):
        command = tracker.step(np.ones(7), 0.001)
    assert np.array_equal(command, np.ones(7))


def test_arm_loop_starts_at_q_d_and_moves_within_the_limits() -> None:
    ctx = multiprocessing.get_context("fork")
    control = _FakeControl(START)
    target = franka.SeqBuffer.create(ctx, 7)
    state = franka.SeqBuffer.create(ctx, franka._STATE_SIZE)  # noqa: SLF001
    stop, ready, errors = threading.Event(), threading.Event(), ctx.Queue()
    loop = threading.Thread(
        target=franka._arm_process,  # noqa: SLF001 - run the process body in a thread to inspect it
        args=("10.0.0.2", "kIgnore", 0.3, 80, True, target.raw, state.raw, stop, ready, errors),
        kwargs={"pylibfranka": _fake_pylibfranka(control), "control_mode": "position"},
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(franka.signal, "signal", lambda *a: None)  # only allowed in the main thread
        patch.setattr(franka, "_set_realtime_priority", lambda priority: None)
        patch.setattr(franka, "_isolate_process", lambda cpu: None)
        loop.start()
        assert ready.wait(2.0)
        target.write(START + np.radians(5.0))
        time.sleep(1.5)
        stop.set()
        loop.join(2.0)
    commands = np.array(control.commands)
    assert np.allclose(commands[0], START)  # first command equals the desired pose: no jump
    assert (
        np.max(np.abs(np.diff(commands, axis=0))) <= 0.3 * np.asarray(FR3_JOINT_MAX_VELOCITY_RAD_S).max() * 0.001 * 1.01
    )
    assert np.allclose(commands[-1], START + np.radians(5.0), atol=np.radians(0.5))
    assert state.read()[franka._STATE_ALIVE] == 0.0  # noqa: SLF001 - cleared on exit


def test_arm_loop_impedance_sends_franka_gello_torques_within_limits() -> None:
    ctx = multiprocessing.get_context("fork")
    control = _FakeControl(START)  # the fake robot stays at START, so the error keeps growing
    target = franka.SeqBuffer.create(ctx, 7)
    state = franka.SeqBuffer.create(ctx, franka._STATE_SIZE)  # noqa: SLF001
    stop, ready, errors = threading.Event(), threading.Event(), ctx.Queue()
    loop = threading.Thread(
        target=franka._arm_process,  # noqa: SLF001
        args=("10.0.0.2", "kIgnore", 0.3, 80, True, target.raw, state.raw, stop, ready, errors),
        kwargs={"pylibfranka": _fake_pylibfranka(control), "control_mode": "impedance"},
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(franka.signal, "signal", lambda *a: None)
        patch.setattr(franka, "_set_realtime_priority", lambda priority: None)
        patch.setattr(franka, "_isolate_process", lambda cpu: None)
        loop.start()
        assert ready.wait(2.0)
        goal = START.copy()
        goal[0] += 0.5  # J1 only, far enough that the torque saturates
        target.write(goal)
        deadline = time.monotonic() + 5.0  # the tracker needs ~1.5 s at dynamics_factor 0.3 to saturate J1
        while time.monotonic() < deadline and not (control.torques and control.torques[-1][0] >= 87.0 - 1e-6):
            time.sleep(0.05)
        stop.set()
        loop.join(2.0)
    assert not control.commands  # no joint-position commands in impedance mode
    torques = np.array(control.torques)
    assert np.allclose(torques[0], 0.0)  # starts at the measured pose: no torque jump
    assert np.all(torques[-1, 0] > 0.0) and np.allclose(torques[:, 1:], 0.0)  # pulls J1 the right way only
    assert np.max(np.abs(np.diff(torques, axis=0))) <= FR3_JOINT_MAX_TORQUE_RATE_NM_S * 0.001 + 1e-9
    assert np.all(np.abs(torques) <= np.asarray(FR3_JOINT_MAX_EFFORT_NM) + 1e-9)
    assert torques[-1, 0] == pytest.approx(
        np.asarray(FR3_JOINT_MAX_EFFORT_NM)[0]
    )  # 240 Nm/rad x 0.5 rad, clipped at 87 Nm
    assert gc.isenabled()  # the loop gives garbage collection back on exit


def _process_follower(control: _FakeControl, **kwargs):
    kwargs.setdefault("gripper_enabled", False)
    kwargs.setdefault("control_mode", "position")  # the fake robot only moves under position commands
    follower = franka.FrankaFR3("10.0.0.2", realtime_config="kIgnore", **kwargs)
    follower._mp_context = multiprocessing.get_context("fork")  # noqa: SLF001 - children see the fakes
    follower._pylibfranka = _fake_pylibfranka(control)  # noqa: SLF001
    follower._gripper_factory = _SlowGripper  # noqa: SLF001
    return follower


def test_initial_hold_waits_for_hand_feedback() -> None:
    grasps = multiprocessing.get_context("fork").Value("i", 0)

    class DelayedHand(_SlowGripper):
        def read_once(self):
            time.sleep(0.25)
            return super().read_once()

        def grasp(self, *args: float) -> bool:
            grasps.value += 1
            return super().grasp(*args)

    follower = _process_follower(_FakeControl(START), gripper_enabled=True)
    follower._gripper_factory = DelayedHand
    follower.connect()
    try:
        hold = follower.get_observation().joint_positions
        follower.send_action(hold)
        assert hold[-1] == pytest.approx(0.08)
    finally:
        follower.disconnect()
    assert grasps.value == 0


@pytest.mark.parametrize("timeout", [True, False])
def test_missing_hand_feedback_prevents_arm_startup(monkeypatch: pytest.MonkeyPatch, timeout: bool) -> None:
    class UnavailableHand(_SlowGripper):
        def read_once(self):
            if timeout:
                time.sleep(0.25)
            return SimpleNamespace(width=float("nan"), is_grasped=False)

    follower = _process_follower(_FakeControl(START), gripper_enabled=True)
    follower._gripper_factory = UnavailableHand
    if timeout:
        monkeypatch.setattr(franka, "_ARM_READY_TIMEOUT_S", 0.05)
    with pytest.raises(ConnectionError, match="timed out" if timeout else "Invalid initial"):
        follower.connect()
    assert follower._arm is None
    assert follower._gripper is None


def test_process_follower_tracks_and_drives_the_hand_from_its_own_processes() -> None:
    follower = _process_follower(_FakeControl(START), gripper_enabled=True)
    follower.connect()
    try:
        assert follower.joint_names[-1] == "gripper"
        target_deg = np.degrees(START) + 5.0
        follower.send_action(np.append(target_deg, 0.0))  # grasp: holds the gripper child's GIL
        time.sleep(1.5)
        closed = follower.get_observation().joint_positions
        follower.send_action(np.append(target_deg, FR3_GRIPPER_WIDTH_RANGE_M[1]))
        time.sleep(0.8)
        opened = follower.get_observation().joint_positions
    finally:
        follower.disconnect()
    assert np.allclose(closed[:7], target_deg, atol=0.5)
    assert closed[7] == pytest.approx(0.03)
    assert opened[7] == pytest.approx(FR3_GRIPPER_WIDTH_RANGE_M[1])
    assert not follower.is_connected()


def _run_hand(monkeypatch: pytest.MonkeyPatch, hand: object, *targets: float) -> float:
    commands = Mock()
    commands.get.side_effect = [*targets, None]
    commands.get_nowait.side_effect = queue.Empty
    monkeypatch.setattr(franka.signal, "signal", lambda *args: None)
    width = SimpleNamespace(value=float("nan"))
    franka._gripper_process("10.0.0.2", commands, width, 0.05, 30.0, factory=lambda: hand)  # noqa: SLF001
    return width.value


@pytest.mark.parametrize("holding", [False, True])
@pytest.mark.parametrize("failure", ["rejected", "exception", "unconfirmed", "read_error"])
def test_hand_preserves_confirmed_state_after_failure(
    monkeypatch: pytest.MonkeyPatch, holding: bool, failure: str
) -> None:
    hand = Mock()
    initial = SimpleNamespace(width=0.03 if holding else 0.08, is_grasped=holding)
    confirmed = SimpleNamespace(width=0.08 if holding else 0.03, is_grasped=not holding)
    hand.read_once.side_effect = [initial, confirmed]
    operation = hand.move if holding else hand.grasp
    operation.return_value = True
    if failure == "rejected":
        operation.side_effect = [False, True]
    elif failure == "exception":
        operation.side_effect = [RuntimeError("connection lost"), True]
    else:
        hand.read_once.side_effect = [initial, initial if failure == "unconfirmed" else RuntimeError("read"), confirmed]
    warning = Mock()
    monkeypatch.setattr(franka.logger, "warning", warning)
    targets = (0.06, 0.045, 0.08) if holding else (0.04, 0.02)
    assert _run_hand(monkeypatch, hand, *targets) == confirmed.width
    assert operation.call_count == 2
    warning.assert_called_once()


def test_reconnected_hand_holds_through_release_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    hand = Mock()
    hand.read_once.side_effect = [
        SimpleNamespace(width=0.0479, is_grasped=True),
        SimpleNamespace(width=0.0481, is_grasped=False),
    ]
    _run_hand(monkeypatch, hand, 0.045, 0.048, 0.0481)
    hand.move.assert_called_once_with(0.0481, 0.05)
    hand.grasp.assert_not_called()


def test_echoing_a_wide_grasp_does_not_release_it(monkeypatch: pytest.MonkeyPatch) -> None:
    hand = Mock()
    hand.read_once.return_value = SimpleNamespace(width=0.055, is_grasped=True)
    _run_hand(monkeypatch, hand, 0.055, float(np.float32(0.055)))
    hand.move.assert_not_called()
    hand.grasp.assert_not_called()


def test_gripper_rejects_nonfinite_and_preserves_threshold_crossings(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FrankaFR3("10.0.0.2")
    monkeypatch.setattr(arm, "is_connected", lambda: True)
    target_buffer, commands = Mock(), Mock()
    monkeypatch.setattr(arm, "_target", target_buffer)
    monkeypatch.setattr(arm, "_gripper_queue", commands)
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            arm.send_action(np.append(np.degrees(START), invalid))
    target_buffer.write.assert_not_called()
    for target in (0.0402, 0.0399, 0.0399, 0.0479, np.float32(0.048), 0.0481, 0.0482):
        arm.send_action(np.append(np.degrees(START), target))
    assert [call.args[0] for call in commands.put.call_args_list] == [0.0402, 0.0399, 0.0479, 0.0481]


def test_hand_follows_widths_above_half_open_and_grasps_at_or_below(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, float]] = []

    class _Hand:
        width = 0.08
        is_grasped = False

        def read_once(self) -> SimpleNamespace:
            return SimpleNamespace(width=self.width, is_grasped=self.is_grasped)

        def move(self, width: float, speed: float) -> bool:
            calls.append(("move", width))
            self.width = width
            self.is_grasped = False
            return True

        def grasp(self, width: float, *args: float) -> bool:
            calls.append(("grasp", width))
            self.width = 0.03  # the fingers stop on an object
            self.is_grasped = True
            return True

        def stop(self) -> None:
            pass

    width = _run_hand(monkeypatch, _Hand(), 0.06, 0.0402, 0.04, 0.01, 0.045, 0.048, 0.06)
    assert calls == [("move", 0.06), ("move", 0.0402), ("grasp", 0.0), ("move", 0.06)]
    assert width == 0.06


@pytest.mark.parametrize(
    ("measured", "grasped", "accepted"),
    [
        (0.08, False, True), (0.077, False, True), (0.0765, False, True),
        (0.0764, False, False), (0.077, True, False), (float("nan"), False, False),
    ],
)
def test_home_requires_fresh_hand_feedback_even_if_cached_open(measured: float, grasped: bool, accepted: bool) -> None:
    class _Hand(_SlowGripper):
        def move(self, width: float, speed: float) -> bool:
            self.width = measured
            return True

        def read_once(self) -> SimpleNamespace:
            return SimpleNamespace(width=self.width, is_grasped=grasped)

    follower = _process_follower(_FakeControl(START), gripper_enabled=True)
    follower._gripper_factory = _Hand  # noqa: SLF001
    follower.connect()
    try:
        if not accepted:
            with pytest.raises(RuntimeError, match="did not open fully"):
                asyncio.run(follower.prepare_home())
            assert np.isfinite(follower.get_observation().joint_positions[-1])
        else:
            asyncio.run(follower.prepare_home())
            assert follower.get_observation().joint_positions[-1] == pytest.approx(measured)
    finally:
        follower.disconnect()


def test_commanding_the_measured_width_does_not_release_a_grasp() -> None:
    moves = multiprocessing.get_context("fork").Value("i", 0)

    class _CountingHand(_SlowGripper):
        def move(self, width: float, speed: float) -> bool:
            moves.value += 1
            return super().move(width, speed)

    follower = _process_follower(_FakeControl(START), gripper_enabled=True)
    follower._gripper_factory = _CountingHand  # noqa: SLF001
    follower.connect()
    try:
        follower.send_action(np.append(np.degrees(START), 0.0))  # grasp: the fake hand stops at 0.03 m
        time.sleep(1.0)
        held = follower.get_observation().joint_positions
        follower.send_action(held)  # Studio holds, and goes home, by commanding the measured state
        time.sleep(0.8)
    finally:
        follower.disconnect()
    assert held[7] == pytest.approx(0.03)
    assert moves.value == 0


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux only")
def test_a_running_control_loop_moves_to_a_new_cpu_and_other_settings_need_a_reconnect() -> None:
    allowed = frozenset(os.sched_getaffinity(0))
    cpu = min(allowed)

    def affinities(pid: int) -> set[frozenset[int]]:
        return {frozenset(os.sched_getaffinity(int(task))) for task in os.listdir(f"/proc/{pid}/task")}

    def settings(**changed) -> dict:
        """The config of a driver built like the follower, with some settings changed."""
        return Config.from_instance(_process_follower(_FakeControl(START), **changed)).to_dict()

    follower = _process_follower(_FakeControl(START))
    follower.connect()
    try:
        pid = follower._arm.pid  # noqa: SLF001
        assert affinities(pid) == {allowed}
        assert follower.apply_settings(settings(cpu=cpu))
        assert affinities(pid) == {frozenset({cpu})}  # every thread of the control process
        assert not follower.apply_settings(settings(dynamics_factor=0.5))  # needs a reconnect
        assert follower.cpus == (cpu,)
        assert affinities(pid) == {frozenset({cpu})}
        several = sorted(allowed)[:2]  # the same core again where only one is allowed
        assert follower.apply_settings(settings(cpu=several))
        assert affinities(pid) == {frozenset(several)}
        assert Config.from_instance(follower).instantiate().cpus == tuple(several)
        follower.set_cpu(None)
        assert affinities(pid) == {allowed}
        assert Config.from_instance(follower).instantiate().cpus is None
    finally:
        follower.disconnect()


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux only")
def test_control_cpu_startup_rejects_a_partial_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = min(os.sched_getaffinity(0))
    follower = _process_follower(_FakeControl(START), cpu=[cpu, cpu + 1])
    monkeypatch.setattr(os, "sched_setaffinity", lambda tid, mask: None)
    monkeypatch.setattr(os, "sched_getaffinity", lambda tid: {cpu})
    try:
        with pytest.raises(ConnectionError, match="requested CPUs"):
            follower.connect()
    finally:
        follower.disconnect()


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux only")
def test_cpu_probe_reports_partial_masks_and_restores_the_caller() -> None:
    allowed = os.sched_getaffinity(0)
    unavailable = (os.cpu_count() or 1) + 64
    assert franka.unavailable_cpus({min(allowed), unavailable}) == [unavailable]
    assert franka.unavailable_cpus({unavailable}) == [unavailable]
    assert os.sched_getaffinity(0) == allowed


def test_control_cpu_requires_affinity_support_only_for_explicit_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    arm = FrankaFR3("left")
    arm.set_cpu(None)
    with pytest.raises(ValueError, match="affinity support"):
        arm.set_cpu(1)
    with pytest.raises(ValueError, match="affinity support"):
        FrankaFR3("left", cpu=1)
    assert arm.cpus is None


@pytest.mark.parametrize("rollback_failure", [False, True])
def test_partial_cpu_mask_restores_each_thread_or_reports_rollback_failure(
    monkeypatch: pytest.MonkeyPatch, rollback_failure: bool
) -> None:
    masks = {11: {1}, 12: {2}}

    def pin(tid: int, cores: set[int]) -> None:
        if rollback_failure and cores == {2}:
            raise OSError("restore denied")
        masks[tid] = cores - {4} if tid == 12 else cores

    monkeypatch.setattr(os, "sched_setaffinity", pin, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", masks.__getitem__, raising=False)
    monkeypatch.setattr(Path, "iterdir", lambda self: iter([self / "11", self / "12"]))
    arm = FrankaFR3("left", cpu=[1, 2])
    monkeypatch.setattr(arm, "_arm", Mock(pid=11))
    with pytest.raises(OSError, match="rollback failed.*restore denied" if rollback_failure else "requested CPUs"):
        arm.set_cpu([3, 4])
    assert masks == {11: {1}, 12: {3} if rollback_failure else {2}}
    assert arm.cpus == (1, 2)
    assert Config.from_instance(arm).instantiate().cpus == (1, 2)


def test_process_follower_reports_a_reflex_from_the_arm_process() -> None:
    control = _FakeControl(START)
    control.fail_after = 200  # ~0.2 s, then the fake robot aborts with a reflex
    follower = _process_follower(control)
    follower.connect()
    try:
        time.sleep(0.6)
        with pytest.raises(ConnectionError, match="communication_constraints_violation"):
            follower.get_observation()
        with pytest.raises(ConnectionError):
            follower.send_action(np.degrees(START))
    finally:
        follower.disconnect()


def test_process_follower_connect_failure_raises_with_the_reason() -> None:
    follower = _process_follower(_FakeControl(START))
    follower._pylibfranka = _fake_pylibfranka(_FakeControl(START), fail_connect="Connection to FCI refused")  # noqa: SLF001
    with pytest.raises(ConnectionError, match="FCI refused"):
        follower.connect()
    assert not follower.is_connected()


def test_seq_buffer_round_trips_and_never_returns_a_torn_read() -> None:
    buffer = franka.SeqBuffer.create(multiprocessing.get_context("fork"), 3)
    buffer.write(np.array([1.0, 2.0, 3.0]))
    assert np.array_equal(buffer.read(), [1.0, 2.0, 3.0])
    view = np.frombuffer(buffer.raw, dtype=np.float64)
    view[0] += 1.0  # a writer is mid-update
    assert buffer.read(attempts=5) is None  # the reader gives up instead of blocking or tearing


def _robot_view(missed: set[int], *, coast: bool, ms: int = 3000, factor: float = 0.3) -> np.ndarray:
    """Positions the robot executes each 1 ms when our command packets for ``missed`` cycles are lost.

    Missed cycles are extrapolated by the robot with constant acceleration. Our loop only
    learns about them from the next state's duration (``periods`` > 1).
    """
    tracker = franka.JerkLimitedTracker(
        np.zeros(7),
        factor * np.asarray(FR3_JOINT_MAX_VELOCITY_RAD_S),
        factor * np.asarray(FR3_JOINT_MAX_ACCELERATION_RAD_S2),
        factor * np.asarray(FR3_JOINT_MAX_JERK_RAD_S3),
    )
    target = np.full(7, 0.5)
    executed = [np.zeros(7), np.zeros(7)]
    periods = 1
    for k in range(ms):
        if k in missed:
            q1, q0 = executed[-1], executed[-2]
            velocity = q1 - q0
            acceleration = velocity - (q0 - executed[-3]) if len(executed) > 2 else 0.0  # noqa: PLR2004
            executed.append(q1 + velocity + acceleration)  # constant acceleration
            periods += 1
            continue
        command = tracker.advance(target, periods) if coast else tracker.step(target, periods * 0.001)
        executed.append(command)
        periods = 1
    return np.array(executed)


@pytest.mark.parametrize("coast", [True, False])
def test_missed_packets_keep_the_robots_acceleration_continuous_only_when_coasting(coast: bool) -> None:
    rng = np.random.default_rng(1)
    missed = {int(k) for k in rng.choice(np.arange(100, 2500), size=60, replace=False)} | {300, 301, 302, 303}
    executed = _robot_view(missed, coast=coast)
    acceleration = np.diff(executed, n=2, axis=0) / 1e-6
    jump = np.max(
        np.abs(np.diff(acceleration, axis=0)) / (np.asarray(FR3_JOINT_MAX_JERK_RAD_S3) * 1e-3)
    )  # fraction of FR3 limit
    if coast:
        assert jump < 0.5  # well inside the robot's acceleration-discontinuity check
    else:
        assert jump > 1.0  # the old single big step violates it (the reflex seen on hardware)


def test_prepare_connects_without_starting_control_until_connect() -> None:
    follower = _process_follower(_FakeControl(START))
    follower.prepare()
    try:
        time.sleep(0.3)
        assert not follower.is_connected()  # process and robot connection up, but no 1 kHz loop yet
        assert follower._arm.is_alive()  # noqa: SLF001
        follower.connect()
        assert follower.is_connected()
        assert np.allclose(follower.get_observation().joint_positions, np.degrees(START), atol=1e-3)
    finally:
        follower.disconnect()


def test_loop_overruns_survive_disconnect_and_a_clean_stop_saves_the_last_cycles() -> None:
    follower = _process_follower(_FakeControl(START))
    dump = Path(tempfile.gettempdir()) / f"franka-{follower.host}-last.npz"
    dump.unlink(missing_ok=True)
    follower.connect()
    time.sleep(0.2)
    follower.disconnect()  # the count is reported after this
    history = np.load(dump)["history"]
    assert history.shape == (franka._HISTORY, 23)  # robot dt, command, measured, wall-clock dt, torque
    assert np.isfinite(history[-1]).all()
    published = np.zeros(franka._STATE_SIZE)
    published[franka._STATE_OVERRUNS] = 14
    follower._state.write(published)  # noqa: SLF001
    assert follower.loop_overruns == 14
