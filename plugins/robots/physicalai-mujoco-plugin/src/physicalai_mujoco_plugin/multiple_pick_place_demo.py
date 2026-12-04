# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Contact-driven SO-101 colour matching, in drive or virtual-leader mode."""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from physicalai_mujoco_plugin.conveyor_demo import ARM_JOINTS, GRIPPER, ArmIK, _yaw_distance
from physicalai_mujoco_plugin.multiple_pick_place import HOME

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.multiple_pick_place import MultiplePickPlaceTask

HOME_POSITION_TOL = 0.02
HOME_SPEED_TOL = 0.05


class MultiplePickPlaceDemonstrator:
    """Pick the cube and place it on the circle with the same colour, without moving scene state."""

    def __init__(self, model: object, task: MultiplePickPlaceTask) -> None:
        """Resolve the single SO-101's model and use the conveyor demonstrator's five-joint IK."""
        self.model = model
        self.task = task
        self.ik = ArmIK(model)
        self._cube = model.body("block1").id
        self._actuators = np.array([model.actuator(name).id for name in (*ARM_JOINTS, GRIPPER)])
        self._limits = np.array(model.actuator_ctrlrange[self._actuators])
        self.ik.lower = np.maximum(self.ik.lower, self._limits[:-1, 0])
        self.ik.upper = np.minimum(self.ik.upper, self._limits[:-1, 1])
        home = dict(HOME)
        self._home = np.array([home[name] for name in ARM_JOINTS])
        self.reset()

    @property
    def phase(self) -> str:
        """Current motion or terminal phase."""
        return self._phase

    @property
    def target(self) -> str:
        """The cube being matched."""
        return "block1"

    def reset(self) -> None:
        """Start from the measured arm pose on the next tick."""
        self._phase = "settle"
        self._since = 0.0
        self._q: np.ndarray | None = None
        self._setpoint = np.zeros(3)
        self._grip = 0.5
        self._yaw = 0.0
        self._outcome = "running"
        self._failure: str | None = None
        self._requested = False
        self._reset_ready = False
        self._offset = np.zeros(2)
        self._return_start = self._home.copy()
        self._return_duration = 0.0

    def status(self) -> dict[str, object]:
        """Report the instruction and outcome through the shared autopilot status.

        Returns:
            The task, attempt, outcome, failure reason and clean-attempt flag.
        """
        return {
            "instruction": self.task.instruction,
            "attempt": 1,
            "outcome": self._outcome,
            "failure": self._failure,
            "clean": self._failure is None,
        }

    def take_reset_request(self) -> bool:
        """Request one new scene after a failed attempt outside a Studio-managed episode.

        Returns:
            ``True`` once, after holding the failure long enough for a client to read it.
        """
        if self._reset_ready and not self._requested:
            self._requested = True
            return True
        return False

    def _enter(self, phase: str, now: float) -> None:
        self._phase, self._since = phase, now

    def _fail(self, reason: str, now: float, *, stalled: bool = False) -> None:
        self._outcome = "stalled" if stalled else "failed"
        self._failure = reason
        self._enter(self._outcome, now)

    def _grasp_yaw(self, data: object) -> float | None:
        """Choose a reachable cube face and jaw direction, rejecting tilted or misaligned grasps.

        Returns:
            The best closing-axis yaw, or ``None`` if none clears the floor.
        """
        rotation = data.xmat[self._cube].reshape(3, 3)
        base = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        pos = data.xpos[self._cube] + np.array([0.0, 0.0, 0.005])
        candidates = []
        q_now = self._q if self._q is not None else data.qpos[self.ik.qpos_adr].copy()
        for quarter in range(4):
            yaw = base + quarter * np.pi / 2
            q, error = self.ik.solve(q_now, pos, yaw, iters=60)
            tilt = self.ik.tilt(self.ik.data)
            yaw_error = _yaw_distance(self.ik.gripper_yaw(self.ik.data), yaw)
            if error < 0.002 and tilt < np.radians(7) and yaw_error < np.radians(3):  # noqa: PLR2004
                candidates.append((tilt, float(np.linalg.norm(q - q_now)), yaw))
        return min(candidates)[2] if candidates else None

    def _move(self, goal: np.ndarray, data: object, dt: float, speed: float = 0.12) -> bool:
        step = goal - self._setpoint
        distance = float(np.linalg.norm(step))
        self._setpoint += step * min(1.0, speed * dt / max(distance, 1e-12))
        return bool(distance < 0.002 and np.linalg.norm(self.ik.tcp(data) - goal) < 0.008)  # noqa: PLR2004

    def _start_return(self, now: float) -> None:
        if self._q is None:
            return
        self._return_start = self._q.copy()
        delta = float(np.abs(self._home - self._return_start).max())
        self._return_duration = max(1.5, 1.875 * delta, float(np.sqrt(5.77 * delta / 4.0)))
        self._enter("return", now)

    def _return_home(self, data: object, elapsed: float) -> bool:
        # Reach the actual scene home, not an IK approximation. The gripper stays open and
        # no object pose is changed. Observe arrival so a virtual leader also waits for its follower.
        s = min(1.0, elapsed / self._return_duration)
        ramp = s**3 * (10.0 - 15.0 * s + 6.0 * s * s)
        self._q = self._return_start + ramp * (self._home - self._return_start)
        near = float(np.abs(data.qpos[self.ik.qpos_adr] - self._home).max()) < HOME_POSITION_TOL
        still = float(np.abs(data.qvel[self.ik.dof_adr]).max()) < HOME_SPEED_TOL
        return elapsed >= self._return_duration and near and still

    def step(self, data: object, dt: float, *, apply: bool = True) -> np.ndarray:  # noqa: C901, PLR0912, PLR0915
        """Advance a feedback-gated motion; only actuator controls are written in drive mode.

        Returns:
            Five arm joint targets and the hinged gripper's angle, in model radians.
        """
        now = float(data.time)
        if self._q is None:
            self._q = data.qpos[self.ik.qpos_adr].copy()
            self._setpoint = self.ik.tcp(data).copy()
            self._yaw = self.ik.gripper_yaw(data)
            self._since = now
        elapsed = now - self._since
        cube = data.xpos[self._cube].copy()
        tcp = self.ik.tcp(data)
        if self._outcome == "running" and elapsed > 10.0:  # noqa: PLR2004
            lag = np.max(np.abs(data.qpos[self.ik.qpos_adr] - self._q))
            self._fail(f"The arm did not complete {self._phase}.", now, stalled=bool(lag > 0.3))  # noqa: PLR2004
            elapsed = 0.0
        if self._phase == "settle" and elapsed >= 0.5:  # noqa: PLR2004
            yaw = self._grasp_yaw(data)
            if yaw is None:
                self._fail("No reachable, floor-clearing grasp for this cube pose.", now)
            else:
                self._yaw = yaw
                self._enter("approach", now)
        elif self._phase == "approach":
            if self._move(np.array([cube[0], cube[1], 0.12]), data, dt):
                self._enter("descend", now)
        elif self._phase == "descend":
            if self._move(cube + np.array([0.0, 0.0, 0.005]), data, dt, 0.045):
                self._enter("close", now)
        elif self._phase == "close":
            # Command past contact: the recorded action must squeeze, not copy the measured jaw angle.
            self._grip = -0.15
            if elapsed >= 0.6:  # noqa: PLR2004
                self._enter("lift", now)
        elif self._phase == "lift":
            goal = self._setpoint.copy()
            goal[2] = 0.12
            if self._move(goal, data, dt, 0.08):
                if cube[2] < 0.07 or np.linalg.norm(tcp - cube) > 0.05:  # noqa: PLR2004
                    self._fail("The gripper did not lift the cube.", now)
                else:
                    self._offset = (tcp - cube)[:2]
                    self._enter("carry", now)
        elif self._phase in {"carry", "lower"}:
            if cube[2] < 0.025 and self._phase == "carry":  # noqa: PLR2004
                self._fail("The cube slipped during the carry.", now)
            else:
                target = data.xpos[self.model.body(f"target_{self.task.color}").id]
                height = 0.12 if self._phase == "carry" else 0.04
                goal = np.array([*(target[:2] + self._offset), height])
                if self._move(goal, data, dt, 0.08):
                    self._enter("lower" if self._phase == "carry" else "release", now)
        elif self._phase == "release":
            self._grip = 0.5
            if elapsed >= 0.6:  # noqa: PLR2004
                self._enter("retreat", now)
        elif self._phase == "retreat":
            goal = self._setpoint.copy()
            goal[2] = 0.12
            if self._move(goal, data, dt, 0.08):
                self._start_return(now)
        elif self._phase == "return":
            if self._return_home(data, elapsed):
                self._enter("verify", now)
        elif self._phase == "verify" and elapsed >= 0.5:  # noqa: PLR2004
            if self.task.evaluate(self.model, data).success:
                self._outcome = "success"
                self._enter("done", now)
            elif elapsed > 2.0:  # noqa: PLR2004
                self._fail("The cube did not settle on its matching circle.", now)
        elif self._phase == "failed" and elapsed >= 1.0:
            self._reset_ready = True
        if self._outcome == "running" and self._phase not in {"settle", "return", "verify"}:
            solved, _ = self.ik.solve(self._q, self._setpoint, self._yaw)
            self._q = np.clip(solved, self._q - 2.0 * dt, self._q + 2.0 * dt)
        targets = np.array([*self._q, self._grip], dtype=np.float64)
        targets = np.clip(targets, self._limits[:, 0], self._limits[:, 1])
        if apply:
            data.ctrl[self._actuators] = targets
        return targets
