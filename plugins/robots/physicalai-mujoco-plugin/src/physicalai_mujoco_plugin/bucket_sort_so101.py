# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SO-101-specific grasp geometry for the bucket-sort demonstrator."""

# MuJoCo's C extension supplies model/data attributes and numerical helpers at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from physicalai_mujoco_plugin.bucket_sort_demo import (
    ACCEL_FRACTION,
    CHECK_EVERY,
    MAX_IK_STEP,
    SPEED_FRACTION,
    FrankaIK,
    Planner,
    _checkpoint,
    move_duration,
    wrap_near,
)

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.bucket_sort import Instruction
    from physicalai_mujoco_plugin.bucket_sort_arms import BucketSortArm
    from physicalai_mujoco_plugin.bucket_sort_demo import DemoParams, JointPlan, MotionScript, SceneSnapshot

MAX_RETIME_FACTOR = 4
"""Bound the last-resort joint-path time stretch; never relax the motion budgets."""


class SO101IK(FrankaIK):
    """Five constraints for five joints: TCP position, jaw yaw and radial hand lean.

    A full three-axis orientation overconstrains this arm. The small sideways lean caused by
    its off-axis fixed jaw stays free; the actual hand and held object still pass swept clearance.
    """

    def yaw(self, data: object | None = None) -> float:
        """Return the projected jaw heading, the yaw task solved by this arm."""
        data = self.data if data is None else data
        axis = data.xmat[self.hand].reshape(3, 3) @ np.asarray(self.arm.closing)
        return float(np.arctan2(axis[1], axis[0]))

    def continuous_yaw(self, q: np.ndarray) -> float:
        """Unwrap with the SO-101 wrist's positive heading direction (opposite the Franka).

        Returns:
            The continuous jaw heading in radians.
        """
        _, yaw = self.fk(q)
        return wrap_near(yaw, self.home_yaw - float(q[0] - self.home[0]) + float(q[4] - self.home[4]))

    def _orientation(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rotation = self.data.xmat[self.hand].reshape(3, 3)
        approach = rotation @ np.asarray(self.arm.approach)
        closing = rotation @ np.asarray(self.arm.closing)
        out = np.array([*self.outward(pos), 0.0])
        radial = float(approach @ out)
        vertical = float(approach[2])
        yaw = float(np.arctan2(closing[1], closing[0]))
        tilt = float(np.arctan2(radial, -vertical))
        yaw_jac = np.array([-closing[0] * closing[2], -closing[1] * closing[2], np.sum(closing[:2] ** 2)])
        yaw_jac /= max(1e-8, float(np.sum(closing[:2] ** 2)))
        tilt_jac = -vertical * np.cross(approach, out) + radial * np.cross(approach, [0, 0, 1])
        tilt_jac /= max(1e-8, radial**2 + vertical**2)
        return np.array([yaw, tilt]), np.stack([yaw_jac, tilt_jac])

    def rotation_error(self, pos: np.ndarray, yaw: float, tilt: float) -> float:
        """Measure jaw-heading and lean errors, plus any lean past the arm's limit.

        Returns:
            The largest orientation-task or excess-lean residual in radians.
        """
        angles, _ = self._orientation(pos)
        error = np.array([wrap_near(yaw - angles[0], 0.0), tilt - angles[1]])
        approach = self.hand_axes()[:, 2]
        inclination = float(np.arccos(np.clip(-approach[2], -1, 1)))
        return max(float(np.linalg.norm(error)), inclination - self.arm.max_tilt)

    def solve(
        self,
        q0: np.ndarray,
        pos: np.ndarray,
        yaw: float,
        *,
        iters: int = 6,
        posture: np.ndarray | None = None,
        posture_gain: float = 0.5,
        limit_gain: float = 0.0,
        null_step: float = 0.05,
        tol: float = 2e-5,
        tilt: float = 0.0,
    ) -> tuple[np.ndarray, float, float]:
        """Solve the five-dimensional task without demanding an unattainable roll.

        Returns:
            The joint targets, position error in metres and orientation-task error in radians.
        """
        # Five independent constraints leave no null space for the shared solver's posture terms.
        del posture, posture_gain, limit_gain, null_step
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lower, self.upper)
        mujoco, model, data = self._mujoco, self.model, self.data
        pos_err = rot_err = float(np.inf)
        for iteration in range(max(0, iters) + 1):
            _checkpoint()
            self.set_arm(q)
            mujoco.mj_comPos(model, data)
            point = self.tcp()
            angles, orientation_jac = self._orientation(pos)
            error = np.array([*(pos - point), wrap_near(yaw - angles[0], 0.0), tilt - angles[1]])
            pos_err = float(np.linalg.norm(error[:3]))
            rot_err = self.rotation_error(pos, yaw, tilt)
            if iteration == iters or (pos_err < tol and rot_err < tol * 10):
                break
            mujoco.mj_jac(model, data, self._jacp, self._jacr, point, self.hand)
            jac = np.vstack([self._jacp[:, self.dof_adr], orientation_jac @ self._jacr[:, self.dof_adr]])
            # Metres and radians need different weights; near a joint limit, position remains primary.
            jac[3:] *= 0.12
            error[3:] *= 0.12
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-8 * np.eye(5), error)
            dq *= min(1.0, MAX_IK_STEP / max(1e-12, float(np.abs(dq).max())))
            q = np.clip(q + dq, self.lower, self.upper)
        return q, pos_err, rot_err


class SO101Planner(Planner):
    """Plan with the SO-101's fixed jaw as the grasp reference."""

    def __init__(self, model: object, arm: BucketSortArm, others: tuple[BucketSortArm, ...] = ()) -> None:
        """Keep the shared planner's checks and episode handling, replacing only the IK task."""
        super().__init__(model, arm, others)
        self.ik = SO101IK(model, arm)
        self.clearance.data = self.ik.data
        self.tick_iters = 6

    def predicted_q7(self, yaw: float, xy: np.ndarray) -> float:
        """Estimate wrist roll with the SO-101's yaw sign, for half-turn grasp choices.

        Returns:
            The estimated wrist angle in radians.
        """
        delta = xy - self.ik.base_xy
        pan = float(np.arctan2(delta[1], delta[0]))
        return float(self.ik.home[4] + yaw - self.ik.home_yaw + pan)

    def finalize_attempt(self, plan: JointPlan, snapshot: SceneSnapshot, target: str) -> JointPlan:
        """Time-stretch a geometrically valid path when the short arm exceeds a motion budget.

        Stretch the joint samples, not the Cartesian script: solving the same script more slowly
        can select a different IK branch near the wrist limit. Recheck the interpolated task and
        swept clearances, with the held-object interval stretched by the same factor.

        Returns:
            The checked plan; unfixable reach or collision problems remain failures.
        """
        if not plan.problems or any(not p.startswith(("joint speed ", "joint acceleration ")) for p in plan.problems):
            return plan
        factor = int(np.ceil(max(plan.peak_speed_ratio / SPEED_FRACTION, plan.peak_accel_ratio / ACCEL_FRACTION)))
        if factor > MAX_RETIME_FACTOR:
            return plan
        lift_start = next((k for k, phase in enumerate(plan.phases) if phase == "lift"), None)
        held = None
        if lift_start is not None and plan.hold_until is not None:
            held = ((lift_start + int(np.ceil(0.1 / plan.dt))) * factor, plan.hold_until * factor)
        original = np.arange(len(plan))
        stretched = np.arange((len(plan) - 1) * factor + 1) / factor

        def interpolate(values: np.ndarray) -> np.ndarray:
            return np.stack([np.interp(stretched, original, column) for column in values.T], axis=1)

        plan.q = interpolate(plan.q)
        plan.grip = np.interp(stretched, original, plan.grip)
        plan.cartesian = interpolate(plan.cartesian)
        plan.phases = [plan.phases[int(t)] for t in stretched]
        plan.problems = []
        self.load(snapshot)
        for k in range(0, len(plan), CHECK_EVERY):
            self.ik.set_arm(plan.q[k])
            point, yaw, tilt = plan.cartesian[k, :3], float(plan.cartesian[k, 3]), float(plan.cartesian[k, 5])
            plan.pos_error = max(plan.pos_error, float(np.linalg.norm(point - self.ik.tcp())))
            plan.rot_error = max(plan.rot_error, self.ik.rotation_error(point, yaw, tilt))
        self._check_joints(plan)
        self._check_clearance(plan, target, held)
        self._annotate(plan)
        return plan

    def _add_place(
        self, script: MotionScript, instruction: Instruction, p: DemoParams, yaw: float, offset: np.ndarray
    ) -> float:
        # All three miniatures fit across the opening: retaining the grasp heading avoids a wrist
        # half-turn while carrying and keeps the hinged jaw's contact patch on the object.
        params = replace(
            p,
            reorient=False,
            place_offset=(p.place_offset[0] * 0.5, p.place_offset[1] * 0.5),
            transit_speed=min(p.transit_speed, 0.20),
            held_accel=min(p.held_accel, 0.5),
        )
        return super()._add_place(script, instruction, params, yaw, offset)

    def add_return(self, script: MotionScript, p: DemoParams) -> None:
        """Return to the actual home heading, not its half-turn symmetric parallel-jaw alias."""
        here = script.end[:3]
        up = np.array([here[0], here[1], max(here[2] + 0.045, self.arm.heights.retreat_z)])
        script.add(
            "retreat",
            pos=up,
            tilt=self.tilt_at(up, float(script.end[3])),
            duration=move_duration(float(up[2] - here[2]), p.lift_speed, 0.5),
        )
        home, _ = self.ik.fk(self.ik.home)
        yaw, tilt = self.ik.continuous_yaw(self.ik.home), self.ik.tilt()
        script.add(
            "retreat",
            pos=home,
            yaw=yaw,
            tilt=tilt,
            duration=max(
                move_duration(float(np.linalg.norm(home - up)), p.transit_speed, 0.8),
                move_duration(yaw - script.end[3], p.yaw_speed, 0.8),
            ),
            blend=p.blend,
        )

    def grasp_point(
        self, name: str, position: np.ndarray, rotation: np.ndarray, params: DemoParams, *, yaw: float | None = None
    ) -> np.ndarray:
        """Offset the object from the fixed jaw instead of centring it between symmetric fingers.

        Returns:
            The world TCP position in metres.
        """
        point = super().grasp_point(name, position, rotation, params)
        # The pads sit 8 mm below the TCP. Aim through the object's middle, not its top edge.
        point[2] = max(0.0165, float(position[2]) + 0.008)
        heading = self.grasp_axis_yaw(name, rotation) if yaw is None else yaw
        closing = np.array([np.cos(heading), np.sin(heading), 0.0])
        point += closing * (0.024 - self.grasp_width(name, rotation) / 2)
        return point
