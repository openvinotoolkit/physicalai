# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""reBot B601 kinematics for the honeycomb expert: top-down grasp IK and a clearance checker.

Both work on private copies of the scene, so the simulation they plan for is never touched.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from physicalai_mujoco_plugin.honeycomb import BLOCKS

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
"""The arm's joints, in the driver's channel order (shoulder_pan ... wrist_roll)."""
FINGER_JOINTS = ("joint_left", "joint_right")
"""The two finger slides, coupled 1:1; each opens 0 to 0.05 m."""
TCP_BODY = "link6"
TCP_LOCAL = np.array([0.0, 0.0, 0.163])
"""The point between the finger tips, on the roll axis, as the profile's end effector."""
ROBOT_ROOT = "base_link"

MAX_IK_STEP = 0.2
"""Largest joint change (rad) per IK iteration: a bigger jump can land on another IK branch."""


def down_frame(yaw: float, tilt: float = 0.0, heading: float = 0.0) -> np.ndarray:
    """Return the gripper orientation for a top-down grasp closing along world yaw *yaw*.

    ``link6`` +z (toward the finger tips) points down, and +y (the fingers' sliding axis) along *yaw*.
    A *tilt* then leans the finger tips away from the base, along *heading* (the reach's world yaw):
    far from the base the wrist cannot hold the fingers vertical high above the table.

    Returns:
        The rotation matrix, columns the ``link6`` axes in the world.
    """
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    frame = np.column_stack([np.cross(y, z), y, z])
    return frame if tilt == 0.0 else lean(tilt, heading) @ frame  # noqa: RUF069 - the exact default


def lean(tilt: float, heading: float) -> np.ndarray:
    """Return the rotation that leans a downward axis by *tilt* toward world yaw *heading*.

    Returns:
        The rotation matrix.
    """
    axis = np.array([-np.sin(heading), np.cos(heading), 0.0])
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) - np.sin(tilt) * skew + (1 - np.cos(tilt)) * skew @ skew


def yaw_tilt(rotation: np.ndarray, heading: float) -> tuple[float, float]:
    """Invert :func:`down_frame` for a gripper leaning only toward *heading*.

    Returns:
        The closing yaw and the tilt, radians.
    """
    z = rotation[:, 2]
    tilt = float(np.arccos(np.clip(-z[2], -1.0, 1.0)))
    if np.array([np.cos(heading), np.sin(heading)]) @ z[:2] < 0:
        tilt = -tilt
    upright = lean(tilt, heading).T @ rotation
    return float(np.arctan2(upright[1, 1], upright[0, 1])), tilt


@dataclass(frozen=True)
class IKResult:
    """An IK solution and how far it is from the asked pose."""

    q: np.ndarray
    position_error: float
    """Metres."""
    rotation_error: float
    """Radians."""

    def ok(self, position_tol: float = 1e-3, rotation_tol: float = np.radians(1.0)) -> bool:
        """Return whether the solution reaches the pose within the tolerances."""
        return self.position_error <= position_tol and self.rotation_error <= rotation_tol


class ArmKinematics:
    """Forward kinematics and damped least-squares IK of the arm, on a private ``MjData``."""

    def __init__(self, model: object) -> None:
        """Resolve the arm joints and their ranges in *model* (the composed scene)."""
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        joints = [model.joint(name) for name in ARM_JOINTS]
        self.qpos_adr = np.array([int(j.qposadr[0]) for j in joints])
        self.dof_adr = np.array([int(j.dofadr[0]) for j in joints])
        self.lower = np.array([float(j.range[0]) for j in joints])
        self.upper = np.array([float(j.range[1]) for j in joints])
        self.body = int(model.body(TCP_BODY).id)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the TCP position and the ``link6`` rotation at arm angles *q*."""
        self.data.qpos[self.qpos_adr] = q
        self._mujoco.mj_kinematics(self.model, self.data)
        rot = self.data.xmat[self.body].reshape(3, 3).copy()
        return self.data.xpos[self.body] + rot @ TCP_LOCAL, rot

    def solve(
        self,
        q0: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        *,
        iters: int = 200,
        tol: float = 2e-4,
    ) -> IKResult:
        """Return arm angles that put the TCP at *position* with ``link6`` at *rotation*, starting from *q0*.

        Damped least squares on the full pose, with the joints clipped to their ranges each step.

        Returns:
            The solution and its remaining errors.
        """
        mujoco, model, data = self._mujoco, self.model, self.data
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lower, self.upper)
        quat, e_rot = np.zeros(4), np.zeros(3)
        e_pos = np.full(3, np.inf)
        for _ in range(iters):
            p, rot = self.forward(q)
            e_pos = position - p
            mujoco.mju_mat2Quat(quat, (rotation @ rot.T).ravel())
            mujoco.mju_quat2Vel(e_rot, quat, 1.0)
            if np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < tol * 5:
                break
            mujoco.mj_comPos(model, data)
            mujoco.mj_jac(model, data, self._jacp, self._jacr, p, self.body)
            jac = np.vstack([self._jacp[:, self.dof_adr], 0.2 * self._jacr[:, self.dof_adr]])
            err = np.concatenate([e_pos, 0.2 * e_rot])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), err)
            biggest = float(np.max(np.abs(dq)))
            if biggest > MAX_IK_STEP:
                dq *= MAX_IK_STEP / biggest
            q = np.clip(q + dq, self.lower, self.upper)
        p, rot = self.forward(q)
        mujoco.mju_mat2Quat(quat, (rotation @ rot.T).ravel())
        mujoco.mju_quat2Vel(e_rot, quat, 1.0)
        return IKResult(q, float(np.linalg.norm(position - p)), float(np.linalg.norm(e_rot)))

    def nominal_seed(self, position: np.ndarray) -> np.ndarray:
        """Return a reaching-down posture facing *position*, a seed that converges to the real arm's grasp posture."""
        heading = float(np.arctan2(position[1], position[0]))
        return np.clip(np.array([heading, -2.0, -1.6, 1.15, 0.0, heading]), self.lower, self.upper)

    def solve_down(
        self,
        seeds: Iterable[np.ndarray],
        position: np.ndarray,
        yaw: float,
        *,
        tilts: Iterable[float] = (0.0,),
        prefer_roll: float = 0.0,
    ) -> tuple[IKResult, float] | None:
        """Solve a top-down pose closing along *yaw* or *yaw* + pi (the fingers are symmetric).

        The first of *tilts* (radians) with a solution wins. Every seed is tried for both yaws;
        among the solutions that reach the pose, the one whose wrist roll is nearest *prefer_roll*
        wins, then the one nearest the first seed.

        Returns:
            The best solution and its tilt, or ``None`` if none reaches the pose.
        """
        seeds = [np.asarray(seed, dtype=np.float64) for seed in seeds]
        heading = float(np.arctan2(position[1], position[0]))
        for tilt in tilts:
            best, best_key = None, None
            for flip in (0.0, np.pi):
                rotation = down_frame(yaw + flip, tilt, heading)
                for seed in seeds:
                    result = self.solve(seed, position, rotation)
                    if not result.ok():
                        continue
                    key = (round(abs(result.q[5] - prefer_roll), 2), float(np.linalg.norm(result.q - seeds[0])))
                    if best_key is None or key < best_key:
                        best, best_key = result, key
            if best is not None:
                return best, float(tilt)
        return None


class ClearanceChecker:
    """Report what the arm, the gripper and a held block come within a clearance of, at a given pose.

    Runs on a copy of the model whose robot and block geoms have the clearance as their contact
    margin, so MuJoCo's own collision detection finds every pair closer than it.
    """

    def __init__(self, model: object, clearance: float = 0.002) -> None:
        """Copy *model* and give its robot and block geoms *clearance* (metres) as margin."""
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.clearance = clearance
        self.model = copy.deepcopy(model)
        self.data = mujoco.MjData(self.model)
        self.robot_geoms = robot_geoms(model)
        self.block_geoms = {block: body_geoms(model, block) for block in BLOCKS}
        self.finger_geoms = frozenset(
            g
            for g in self.robot_geoms
            if model.body(int(model.geom_bodyid[g])).name in {"gripper_left", "gripper_right", "gripper_end"}
        )
        for g in self.robot_geoms | frozenset().union(*self.block_geoms.values()):
            self.model.geom_margin[g] = clearance
        self.kin = ArmKinematics(self.model)
        self._finger_adr = [int(self.model.joint(name).qposadr[0]) for name in FINGER_JOINTS]
        self._block_adr = {block: int(self.model.joint(f"{block}:joint").qposadr[0]) for block in BLOCKS}

    def contacts(
        self,
        q: np.ndarray,
        finger: float,
        blocks: Mapping[str, np.ndarray],
        *,
        held: str | None = None,
        ignore: Iterable[str] = (),
    ) -> list[tuple[str, str, float]]:
        """Return the pairs within the clearance at arm angles *q* and finger opening *finger*.

        Args:
            q: Arm angles.
            finger: Each finger's opening, metres.
            blocks: Each block's free-joint pose (position, quaternion), as in ``qpos``.
            held: A block held in the gripper: its contacts with the gripper are expected.
            ignore: Blocks to leave out (one being grasped, say).

        Returns:
            ``(geom, geom, distance)`` for every unexpected pair: the robot against anything not
            itself or a held block, and a held block against anything not the gripper.
        """
        mujoco, model, data = self._mujoco, self.model, self.data
        data.qpos[self.kin.qpos_adr] = q
        for adr in self._finger_adr:
            data.qpos[adr] = finger
        for block, pose in blocks.items():
            data.qpos[self._block_adr[block] : self._block_adr[block] + 7] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        skip = frozenset().union(*(self.block_geoms[b] for b in ignore)) if ignore else frozenset()
        held_geoms = self.block_geoms[held] if held is not None else frozenset()
        found = []
        for contact in data.contact[: data.ncon]:
            if contact.dist >= self.clearance:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 in skip or g2 in skip:
                continue
            robot1, robot2 = g1 in self.robot_geoms, g2 in self.robot_geoms
            held1, held2 = g1 in held_geoms, g2 in held_geoms
            if robot1 and robot2:
                continue  # MuJoCo already filters adjacent links; the rest are the coupled fingers
            if (held1 and g2 in self.finger_geoms) or (held2 and g1 in self.finger_geoms):
                continue
            if robot1 or robot2 or held1 or held2:
                found.append((_geom_label(model, g1), _geom_label(model, g2), float(contact.dist)))
        return found


def robot_geoms(model: object) -> frozenset[int]:
    """Return the geoms of every body under the robot's base."""
    root = int(model.body(ROBOT_ROOT).id)
    bodies = set()
    for body in range(model.nbody):
        walk = body
        while walk > 0 and walk != root:
            walk = int(model.body_parentid[walk])
        if walk == root:
            bodies.add(body)
    return frozenset(g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies)


def body_geoms(model: object, body: str) -> frozenset[int]:
    """Return the geoms of the body named *body*."""
    body_id = int(model.body(body).id)
    return frozenset(g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body_id)


def _geom_label(model: object, geom: int) -> str:
    name = model.geom(geom).name
    return name or f"{model.body(int(model.geom_bodyid[geom])).name}#{geom}"
