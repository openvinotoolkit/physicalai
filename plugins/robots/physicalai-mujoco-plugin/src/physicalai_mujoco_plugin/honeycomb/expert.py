# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scripted expert for honeycomb_two_blocks: pick both blocks in the instruction's order and put them on the key base.

The expert reads privileged simulation state (block poses, the slots, the arm's joints) and writes
joint targets one control tick at a time, like a teleoperator's leader arm. It is a sequence of
phases, each planned when it starts from the state at that moment::

    select_first -> move_to_pregrasp -> descend_to_grasp -> close_gripper -> verify_grasp -> lift
    -> move_to_centre -> descend_to_place -> release -> retract -> select_remaining -> ... (same for
    the second block) ... -> return_to_terminal -> done

Motions are top-down Cartesian lines solved by IK at every few millimetres (descents, lifts and
the carry at transport height) or joint-space moves (out of and back to the folded rest pose),
timed with a minimum-jerk profile under per-joint speed and acceleration limits. Every planned
pose is checked for clearance against the board, the table and the other block, with the held
block carried along. A plan that cannot be solved or kept clear, a grasp that does not hold, or a
block that does not end up where it was put stops the expert with an :class:`ExpertFailure`.

Targets are in model units: six arm angles in radians, then each finger's opening in metres.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from physicalai_mujoco_plugin.honeycomb import BLOCKS, PLACE_SITES, SLOT_SITES, SLOTS, board_yaw, slot_of
from physicalai_mujoco_plugin.honeycomb.kinematics import (
    ARM_JOINTS,
    FINGER_JOINTS,
    TCP_LOCAL,
    ArmKinematics,
    ClearanceChecker,
    IKResult,
    down_frame,
    yaw_tilt,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

PHASES = (
    "select_first",
    "move_to_pregrasp",
    "descend_to_grasp",
    "close_gripper",
    "verify_grasp",
    "lift",
    "move_to_centre",
    "descend_to_place",
    "release",
    "retract",
    "select_remaining",
    "return_to_terminal",
    "done",
)
"""The expert's phases; every phase but the selections and the last two runs once per block."""

WALL_TOP_Z = 0.020
"""Top of the honeycomb's walls above the table."""
GRIPPER_DEG_PER_M = -270.0 / 0.05
"""The driver's gripper degrees per metre of finger travel (``REBOT_B601_GRIPPER_SCALE``)."""
MAX_PATH_JUMP = 0.15
"""Largest arm joint change (rad) between neighbouring IK samples of a line: more means a branch switch."""
FALLBACK_CLEARANCES = (0.006, 0.0045, 0.0035)
"""Smaller finger gaps to try when the configured one would touch a wall."""
FALLBACK_SHIFTS = (0.0015, 0.003)
"""Moves of the grasp toward the slot's centre to try, along the closing axis."""
MIN_FINGER_GAP = 0.0025
"""Smallest gap between an open finger and the block it descends onto."""
PLACE_RAISES = (0.0, 0.003, 0.006, 0.009)
"""Higher releases to try when the fingers would come too close to the block placed first."""
RELEASE_FALLBACKS = (0.004, 0.0025)
"""Smaller openings to release with when the configured one would come too close to the first block."""


class ExpertFailure(Exception):  # noqa: N818 - a failure category, not a programming error
    """The expert gave up: *category* is one of :data:`~physicalai_mujoco_plugin.honeycomb.FAILURE_CATEGORIES`."""

    def __init__(self, category: str, detail: str) -> None:
        """Record the category and a human-readable detail."""
        super().__init__(f"{category}: {detail}")
        self.category = category
        self.detail = detail


@dataclass
class ExpertConfig:
    """How the expert moves (metres, seconds, degrees); :mod:`.randomise` varies it per episode."""

    hover_height: float = 0.070
    """TCP height above the table before descending onto a block."""
    transport_height: float = 0.075
    """TCP height while carrying a block."""
    retract_height: float = 0.070
    """TCP height after releasing a block."""
    grasp_height: float = 0.003
    """TCP height above the block's centre at the grasp: the real grasps close 3 mm above it."""
    release_height: float = 0.009
    """Height of the block's underside above the key base floor when the fingers open; the real operators
    let go with the TCP about 33 mm above the table, a ~10 mm drop."""
    approach_clearance: float = 0.008
    """Each finger's gap to the block while descending onto it."""
    release_clearance: float = 0.006
    """How far each finger opens beyond the block to let it go."""
    squeeze_deg: float = 6.0
    """How far past the block's width the gripper is commanded to close; the real follower holds ~5 deg off."""
    grasp_offset: tuple[float, float] = (0.0, 0.0)
    """TCP offset from the block's centre at the grasp, world x and y."""
    grasp_yaw_offset_deg: float = 0.0
    place_offset: tuple[float, float] = (0.0, 0.0)
    """Block offset from its placement site, world x and y."""
    via_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Offset of a waypoint halfway along each carry, world x, y and z."""
    speed_scale: float = 1.0
    joint_speed_deg: tuple[float, ...] = (40.0, 80.0, 80.0, 80.0, 40.0, 60.0)
    """Peak joint speeds, from the real episodes' 99th percentiles, rounded up."""
    joint_accel_deg: tuple[float, ...] = (300.0, 600.0, 600.0, 600.0, 300.0, 300.0)
    cartesian_speed: float = 0.12
    """Peak TCP speed on the vertical lines."""
    close_time: float = 0.5
    release_time: float = 0.4
    settle_time: float = 0.25
    """Pause before the gripper closes or opens, while the arm catches up with its target."""
    terminal_pose_deg: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    """Where the arm ends: the folded rest pose every real episode starts and ends in."""
    terminal_gripper_deg: float = 0.0
    max_tilt_deg: float = 14.0
    """Largest lean of the gripper away from vertical; the wrist cannot stay vertical high over far slots."""
    clearance: float = 0.002
    """Smallest distance kept between the robot or a held block and anything else."""
    placement_tolerance: float = 0.012
    """Largest distance of a released block from where it was put."""


@dataclass
class _Held:
    block: str
    rel_pos: np.ndarray
    """Block centre in the ``link6`` frame, relative to the TCP."""
    rel_rot: np.ndarray


@dataclass
class _Grasp:
    yaw: float
    tilt: float
    half_width: float
    finger_open: float
    finger_closed: float
    descent: np.ndarray
    descent_length: float


@dataclass
class _Placement:
    yaw: float
    tilt: float
    above: np.ndarray
    """TCP position at transport height over the release pose."""
    descent: np.ndarray
    target: np.ndarray
    """The held block's centre at release."""
    drop: float
    release_finger: float
    retract: np.ndarray


class HoneycombExpert:
    """Script one episode of the two-block task; :meth:`step` returns the next tick's joint targets."""

    def __init__(
        self,
        model: object,
        data: object,
        dt: float,
        config: ExpertConfig | None = None,
        *,
        expected: tuple[str, str] | None = None,
    ) -> None:
        """Bind to a simulation whose blocks are laid out and at rest.

        Args:
            model: The composed honeycomb scene.
            data: Its live state, read at the start of each phase.
            dt: Control period in seconds.
            config: Motion parameters.
            expected: The configuration's slots in pick order; picking otherwise is ``wrong_target``.
        """
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model, self.data, self.dt = model, data, dt
        self.config = config or ExpertConfig()
        self.expected = expected
        self.kin = ArmKinematics(model)
        self.checker = ClearanceChecker(model, self.config.clearance)
        self._finger_adr = [int(model.joint(name).qposadr[0]) for name in FINGER_JOINTS]
        self._block_adr = {block: int(model.joint(f"{block}:joint").qposadr[0]) for block in BLOCKS}
        self._finger_max = float(model.joint(FINGER_JOINTS[0]).range[1])
        scale = self.config.speed_scale
        self._vmax = np.radians(self.config.joint_speed_deg) * scale
        self._amax = np.radians(self.config.joint_accel_deg) * scale * scale
        self.phase = "select_first"
        self.pick = 0
        self.picked: list[tuple[str, str]] = []
        """``(block, slot)`` of each block picked so far."""
        self.failure: ExpertFailure | None = None
        self._held: _Held | None = None
        self._q = data.qpos[self.kin.qpos_adr].copy()
        self._finger = float(data.qpos[self._finger_adr[0]])
        self._script = self._run()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    @property
    def holding(self) -> str | None:
        """The block the expert believes it holds."""
        return self._held.block if self._held is not None else None

    @property
    def finished(self) -> bool:
        """Whether the script ended, done or failed."""
        return self.phase == "done" or self.failure is not None

    def step(self) -> np.ndarray | None:
        """Advance one control tick.

        Returns:
            Seven model-unit targets (six arm angles, the finger opening), or ``None`` once the
            script ended; :attr:`failure` says whether it failed.
        """
        if self.finished:
            return None
        try:
            return next(self._script)
        except StopIteration:
            self.phase = "done"
        except ExpertFailure as failure:
            self.failure = failure
        return None

    # ------------------------------------------------------------------
    # The script
    # ------------------------------------------------------------------

    def _run(self) -> Iterator[np.ndarray]:
        cfg = self.config
        order = self._occupied()
        if self.expected is not None and tuple(slot for _, slot in order) != tuple(self.expected):
            found = "+".join(slot for _, slot in order)
            msg = "wrong_target"
            raise ExpertFailure(msg, f"found blocks in {found}, expected {'+'.join(self.expected)}")
        for index in range(len(BLOCKS)):
            self.pick = index + 1
            if index:
                self.phase = "select_remaining"
                order = self._occupied()
                if len(order) != 1:
                    msg = "planning_failure"
                    raise ExpertFailure(msg, "the remaining block is no longer in an outer slot")
            block, slot = order[0]
            self.picked.append((block, slot))
            yield from self._pick(block)
            yield from self._place(block, PLACE_SITES[index], index)
        self.phase = "return_to_terminal"
        terminal = np.radians(cfg.terminal_pose_deg)
        path = self._joint_path(self._q, terminal, self._finger)
        yield from self._follow(path, finger_to=cfg.terminal_gripper_deg / GRIPPER_DEG_PER_M)

    def _pick(self, block: str) -> Iterator[np.ndarray]:
        cfg = self.config
        self.phase = "move_to_pregrasp"
        grasp = self._plan_grasp(block)
        hover_q = grasp.descent[0]
        yield from self._follow(self._travel(hover_q, grasp.finger_open), finger_to=grasp.finger_open)
        self.phase = "descend_to_grasp"
        yield from self._follow(grasp.descent, cartesian=grasp.descent_length)
        self.phase = "close_gripper"
        yield from self._hold(cfg.settle_time)
        yield from self._ramp_finger(grasp.finger_closed, cfg.close_time)
        yield from self._hold(cfg.settle_time)
        self.phase = "verify_grasp"
        self._verify_grasp(block, grasp.half_width)
        self._held = self._measure_hold(block)
        self.phase = "lift"
        top = self._tcp(self._q)
        top[2] = max(cfg.transport_height, top[2])
        # Straight up: the held block leaves the table it rests on, so only the robot is checked.
        lift = self._line(
            self._q, self._tcp(self._q), top, grasp.yaw, grasp.tilt, grasp.tilt, held=self._held, ignore=(block,)
        )
        yield from self._follow(lift, cartesian=float(top[2] - self._tcp(lift[0])[2]))
        self._verify_extraction(block)

    def _place(self, block: str, site: str, index: int) -> Iterator[np.ndarray]:
        cfg, held = self.config, self._held
        assert held is not None  # noqa: S101 - set by _pick
        self.phase = "move_to_centre"
        plan = self._plan_place(block, site, held)
        start_yaw, start_tilt = self._current_yaw_tilt()
        carry = self._carry(self._q, plan.above, start_yaw, plan.yaw, start_tilt, plan.tilt, held)
        yield from self._follow(carry)
        self._verify_holding(block)
        self.phase = "descend_to_place"
        yield from self._follow(plan.descent, cartesian=plan.drop)
        self.phase = "release"
        yield from self._hold(cfg.settle_time)
        yield from self._ramp_finger(plan.release_finger, cfg.release_time)
        self._held = None
        self.phase = "retract"
        rise = float(self._tcp(plan.retract[-1])[2] - self._tcp(plan.retract[0])[2])
        yield from self._follow(plan.retract, cartesian=rise)
        self._verify_placement(block, plan.target, index)

    # ------------------------------------------------------------------
    # Perception (privileged)
    # ------------------------------------------------------------------

    def _occupied(self) -> list[tuple[str, str]]:
        """Return ``(block, slot)`` for every block still in an outer slot, in pick priority."""
        found = []
        for block in BLOCKS:
            if any(block == picked for picked, _ in self.picked):
                continue
            slot = slot_of(self.data, self.data.body(block).xpos)
            if slot is not None:
                found.append((block, slot))
        return sorted(found, key=lambda item: SLOTS.index(item[1]))

    def _block_pose(self, block: str) -> tuple[np.ndarray, np.ndarray]:
        body = self.data.body(block)
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    def _block_qpos(self) -> dict[str, np.ndarray]:
        return {block: self.data.qpos[adr : adr + 7].copy() for block, adr in self._block_adr.items()}

    def _measured_finger(self) -> float:
        return float(self.data.qpos[self._finger_adr[0]])

    def _measured_tcp(self) -> tuple[np.ndarray, np.ndarray]:
        body = self.data.body("link6")
        rot = body.xmat.reshape(3, 3).copy()
        return body.xpos + rot @ TCP_LOCAL, rot

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _verify_grasp(self, block: str, half_width: float) -> None:
        finger = self._measured_finger()
        tcp, _ = self._measured_tcp()
        pos, _ = self._block_pose(block)
        if finger < half_width - 0.004:
            msg = "grasp_failure"
            raise ExpertFailure(msg, f"the fingers closed to {finger * 1000:.1f} mm: nothing between them")
        if np.hypot(*(pos[:2] - tcp[:2])) > 0.012:  # noqa: PLR2004
            msg = "grasp_failure"
            raise ExpertFailure(msg, "the block is not between the fingers")

    def _verify_extraction(self, block: str) -> None:
        pos, _ = self._block_pose(block)
        half_height = float(self.model.geom_size[self.model.body(block).geomadr[0]][2])
        if pos[2] - half_height < WALL_TOP_Z or not self._near_tcp(pos):
            msg = "extraction_failure"
            raise ExpertFailure(msg, f"the block stayed at {pos[2] * 1000:.0f} mm while lifting")

    def _verify_holding(self, block: str) -> None:
        pos, _ = self._block_pose(block)
        if not self._near_tcp(pos):
            msg = "dropped_object"
            raise ExpertFailure(msg, "the block left the gripper while carried")

    def _verify_placement(self, block: str, target: np.ndarray, index: int) -> None:
        pos, _ = self._block_pose(block)
        half_height = float(self.model.geom_size[self.model.body(block).geomadr[0]][2])
        floor = float(self.data.site(PLACE_SITES[index]).xpos[2])
        off = float(np.hypot(*(pos[:2] - target[:2])))
        if off > self.config.placement_tolerance or abs(pos[2] - half_height - floor) > 0.004:  # noqa: PLR2004
            category = ("first_placement_failure", "second_placement_failure")[index]
            raise ExpertFailure(
                category, f"the block came to rest {off * 1000:.0f} mm off, at z={pos[2] * 1000:.0f} mm"
            )

    def _near_tcp(self, pos: np.ndarray) -> bool:
        tcp, _ = self._measured_tcp()
        return float(np.linalg.norm(pos - tcp)) < 0.03  # noqa: PLR2004

    def _measure_hold(self, block: str) -> _Held:
        tcp, rot = self._measured_tcp()
        pos, block_rot = self._block_pose(block)
        return _Held(block, rot.T @ (pos - tcp), rot.T @ block_rot)

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def _plan_grasp(self, block: str) -> _Grasp:
        """Choose the side to close across and solve the descent onto *block* from hover height.

        Raises:
            ExpertFailure: ``ik_failure`` if no side is reachable, ``planning_failure`` if none stays clear.
        """
        cfg = self.config
        pos, rot = self._block_pose(block)
        size = self.model.geom_size[self.model.body(block).geomadr[0]]
        # Close across the side that needs the least wrist roll, as a teleoperator would: at roll 0
        # the fingers close across the reach (the reach's yaw plus 90 deg).
        neutral = float(np.arctan2(pos[1], pos[0])) + np.pi / 2
        sides = sorted(
            [(rot[:, 1], float(size[1])), (rot[:, 0], float(size[0]))],
            key=lambda side: abs(_wrap_half(float(np.arctan2(side[0][1], side[0][0])) - neutral)),
        )
        grasp = pos.copy()
        grasp[:2] += np.asarray(cfg.grasp_offset)
        grasp[2] += cfg.grasp_height
        slot = slot_of(self.data, pos)
        inward = (self.data.site(SLOT_SITES[slot]).xpos - pos) if slot is not None else np.zeros(3)
        problems = []
        for axis, half_width in sides:
            yaw = float(np.arctan2(axis[1], axis[0])) + np.radians(cfg.grasp_yaw_offset_deg)
            # A block off its slot's centre leaves one finger little room to the wall: open less, and
            # move the gripper toward the slot's centre, keeping MIN_FINGER_GAP on the near side.
            toward = np.sign(float(inward[:2] @ axis[:2])) * axis
            for clearance in dict.fromkeys((cfg.approach_clearance, *FALLBACK_CLEARANCES)):
                if clearance > cfg.approach_clearance:
                    continue
                for shift in (0.0, *(s for s in FALLBACK_SHIFTS if clearance - s >= MIN_FINGER_GAP)):
                    point = grasp + shift * toward
                    point[2] = grasp[2]
                    hover = point.copy()
                    hover[2] = max(cfg.hover_height, point[2])
                    highest = point.copy()
                    highest[2] = max(hover[2], cfg.transport_height)
                    finger_open = min(half_width + clearance, self._finger_max)
                    # One tilt for the descent and the lift: the one the top of the lift needs.
                    top = self._solve(highest, yaw)
                    if top is None:
                        problems.append(f"no IK above {block} closing at {np.degrees(yaw):.0f} deg")
                        break
                    solution, tilt = top
                    line_yaw = self._solved_yaw(solution.q, yaw)
                    try:
                        descent = self._line(
                            solution.q, hover, point, line_yaw, tilt, tilt, held=None, finger=finger_open
                        )
                    except ExpertFailure as failure:
                        problems.append(failure.category + ": " + failure.detail)
                        continue
                    squeeze = cfg.squeeze_deg / abs(GRIPPER_DEG_PER_M)
                    return _Grasp(
                        line_yaw,
                        tilt,
                        half_width,
                        finger_open,
                        max(half_width - squeeze, 0.0),
                        descent,
                        float(hover[2] - point[2]),
                    )
        category = "planning_failure" if any(p.startswith("planning") for p in problems) else "ik_failure"
        raise ExpertFailure(category, f"no grasp of {block}: {problems[-1] if problems else 'no side to close on'}")

    def _plan_place(self, block: str, site: str, held: _Held) -> _Placement:
        """Solve the descent that brings the held block over its placement site, released above the floor.

        Like the real operators, the gripper keeps its wrist roll small, so it closes along the row
        of placed blocks when it can; over the first block the fingers then stay above it, released
        a little higher if needed. Closing across the row is the fallback.

        Returns:
            The placement plan.

        Raises:
            ExpertFailure: ``ik_failure`` if no pose reaches the site, ``planning_failure`` if none stays clear.
        """
        cfg = self.config
        half_height = float(self.model.geom_size[self.model.body(block).geomadr[0]][2])
        site_pos = self.data.site(site).xpos.copy()
        site_pos[:2] += np.asarray(cfg.place_offset)
        heading = float(np.arctan2(site_pos[1], site_pos[0]))
        row = board_yaw(self.data)
        current_yaw, _ = self._current_yaw_tilt()
        neutral = heading + np.pi / 2
        problems = []
        for base in sorted((row, row + np.pi / 2), key=lambda yaw: abs(_wrap_half(yaw - neutral))):
            for yaw in sorted((base, base + np.pi), key=lambda yaw: abs(_wrap(yaw - current_yaw))):
                for raise_by in PLACE_RAISES:
                    target = site_pos.copy()
                    target[2] += half_height + cfg.release_height + raise_by
                    solved = self._solve_holding(target, yaw, held)
                    if solved is None:
                        problems.append(f"ik_failure: no pose puts {block} on {site} closing at {np.degrees(yaw):.0f}")
                        break
                    q, tilt, tcp = solved
                    above = tcp.copy()
                    above[2] = max(cfg.transport_height, self._tcp(self._q)[2])
                    try:
                        descent = self._line(q, above, tcp, yaw, tilt, tilt, held=held)
                        release, retract = self._plan_release(block, descent[-1], tcp, yaw, tilt)
                    except ExpertFailure as failure:
                        problems.append(failure.category + ": " + failure.detail)
                        continue
                    return _Placement(yaw, tilt, above, descent, target, float(above[2] - tcp[2]), release, retract)
        category = "planning_failure" if any(p.startswith("planning") for p in problems) else "ik_failure"
        raise ExpertFailure(category, f"no placement of {block}: {problems[-1] if problems else ''}")

    def _plan_release(
        self, block: str, q: np.ndarray, tcp: np.ndarray, yaw: float, tilt: float
    ) -> tuple[float, np.ndarray]:
        """Choose how far to open at arm angles *q* and solve the retract straight up.

        Next to the first block the fingers open less, so they stay clear of it.

        Returns:
            The finger opening and the retract's arm angles.

        Raises:
            ExpertFailure: ``planning_failure`` if even the smallest opening comes too close.
        """
        cfg = self.config
        grip = self._measured_finger()
        up = tcp.copy()
        up[2] = max(cfg.retract_height, tcp[2])
        failure = None
        for clearance in dict.fromkeys((cfg.release_clearance, *RELEASE_FALLBACKS)):
            if clearance > cfg.release_clearance:
                continue
            finger = min(grip + clearance, self._finger_max)
            try:
                return finger, self._line(q, tcp, up, yaw, tilt, tilt, held=None, finger=finger, ignore=(block,))
            except ExpertFailure as error:
                failure = error
        assert failure is not None  # noqa: S101 - the loop ran at least once
        raise failure

    def _solve_holding(
        self, target: np.ndarray, yaw: float, held: _Held
    ) -> tuple[np.ndarray, float, np.ndarray] | None:
        """Solve the least-tilted gripper pose that puts the held block's centre at *target*.

        Returns:
            The arm angles, the tilt and the TCP position, or ``None`` if no tilt reaches it.
        """
        heading = float(np.arctan2(target[1], target[0]))
        for tilt in self._tilts():
            rotation = down_frame(yaw, tilt, heading)
            tcp = target - rotation @ held.rel_pos
            for seed in (self._q, self.kin.nominal_seed(tcp)):
                result = self.kin.solve(seed, tcp, rotation)
                if result.ok():
                    return result.q, float(tilt), tcp
        return None

    def _solve(
        self, position: np.ndarray, yaw: float, tilts: tuple[float, ...] | None = None
    ) -> tuple[IKResult, float] | None:
        seeds = [self._q, self.kin.nominal_seed(position)]
        return self.kin.solve_down(seeds, position, yaw, tilts=tilts or self._tilts())

    def _tilts(self) -> tuple[float, ...]:
        return tuple(np.radians(np.arange(0.0, self.config.max_tilt_deg + 1e-9, 2.0)))

    def _solved_yaw(self, q: np.ndarray, yaw: float) -> float:
        """Return *yaw* or *yaw* + pi, whichever the gripper at *q* closes along."""
        _, rot = self.kin.forward(q)
        actual = float(np.arctan2(rot[1, 1], rot[0, 1]))
        return yaw if abs(_wrap(actual - yaw)) < np.pi / 2 else yaw + np.pi

    def _current_yaw_tilt(self) -> tuple[float, float]:
        tcp, rot = self.kin.forward(self._q)
        return yaw_tilt(rot, float(np.arctan2(tcp[1], tcp[0])))

    def _tcp(self, q: np.ndarray) -> np.ndarray:
        return self.kin.forward(q)[0]

    def _line(
        self,
        q0: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        yaw: float,
        tilt0: float,
        tilt1: float,
        *,
        held: _Held | None,
        finger: float | None = None,
        ignore: tuple[str, ...] = (),
        yaw1: float | None = None,
        step: float = 0.004,
    ) -> np.ndarray:
        """Solve a straight TCP line from *start* to *end*, the gripper turning from *yaw* to *yaw1*.

        Returns:
            Arm angles along the line, the first for *start*.

        Raises:
            ExpertFailure: ``ik_failure`` if a point is unreachable or the arm would jump,
                ``planning_failure`` if a point is not clear.
        """
        yaw1 = yaw if yaw1 is None else yaw1
        finger = self._finger if finger is None else finger
        turn = max(abs(_wrap(yaw1 - yaw)), abs(tilt1 - tilt0))
        count = max(2, int(np.ceil(max(np.linalg.norm(end - start) / step, turn / np.radians(2.0)))) + 1)
        q = np.asarray(q0, dtype=np.float64).copy()
        path = []
        blocks = self._block_qpos()
        for s in np.linspace(0.0, 1.0, count):
            point = start + s * (end - start)
            tilt = tilt0 + s * (tilt1 - tilt0)
            rotation = down_frame(yaw + s * _wrap(yaw1 - yaw), tilt, float(np.arctan2(point[1], point[0])))
            result = self.kin.solve(q, point, rotation)
            if not result.ok():
                msg = "ik_failure"
                raise ExpertFailure(msg, f"no IK at {np.round(point * 1000)} mm")
            if path and np.max(np.abs(result.q - path[-1])) > MAX_PATH_JUMP:
                msg = "ik_failure"
                raise ExpertFailure(msg, f"the arm would jump at {np.round(point * 1000)} mm")
            q = result.q
            self._check_clear(q, finger, blocks, held, ignore)
            path.append(q)
        return np.array(path)

    def _carry(
        self,
        q0: np.ndarray,
        end: np.ndarray,
        yaw0: float,
        yaw1: float,
        tilt0: float,
        tilt1: float,
        held: _Held,
    ) -> np.ndarray:
        """Solve the carry from the current pose to *end* at transport height, through an optional waypoint.

        Returns:
            Arm angles along the carry.
        """
        start = self._tcp(q0)
        yaw_mid = yaw0 + _wrap(yaw1 - yaw0) / 2
        offset = np.asarray(self.config.via_offset)
        # A raised waypoint over a far slot may need more lean than either end; without one that reaches,
        # drop the raise, then the waypoint.
        for via in ((start + end) / 2 + offset, (start + end) / 2 + offset * [1.0, 1.0, 0.0], (start + end) / 2):
            heading = float(np.arctan2(via[1], via[0]))
            low = (tilt0 + tilt1) / 2
            for tilt_mid in (low, *(t for t in self._tilts() if t > low)):
                if self.kin.solve(q0, via, down_frame(yaw_mid, tilt_mid, heading)).ok():
                    break
            else:
                continue
            first = self._line(q0, start, via, yaw0, tilt0, tilt_mid, held=held, yaw1=yaw_mid, step=0.005)
            second = self._line(first[-1], via, end, yaw_mid, tilt_mid, tilt1, held=held, yaw1=yaw1, step=0.005)
            return np.vstack([first, second[1:]])
        msg = "ik_failure"
        raise ExpertFailure(msg, f"no carry from {np.round(start * 1000)} to {np.round(end * 1000)} mm")

    def _travel(self, goal: np.ndarray, finger_to: float) -> np.ndarray:
        """Plan a move to arm angles *goal* while the gripper opens: joint space, else over the top.

        Returns:
            Arm angles along the move.

        Raises:
            ExpertFailure: ``planning_failure`` if neither way stays clear.
        """
        finger = max(self._finger, finger_to)
        try:
            return self._joint_path(self._q, goal, finger)
        except ExpertFailure:
            pass
        start, end = self._tcp(self._q), self._tcp(goal)
        height = max(self.config.transport_height, start[2], end[2])
        yaw0, tilt0 = self._current_yaw_tilt()
        _, rot = self.kin.forward(goal)
        yaw1, _ = yaw_tilt(rot, float(np.arctan2(end[1], end[0])))
        up = start.copy()
        up[2] = height
        over = end.copy()
        over[2] = height
        legs = [self._line(self._q, start, up, yaw0, tilt0, tilt0, held=None, finger=finger)]
        legs.extend((
            self._line(legs[-1][-1], up, over, yaw0, tilt0, tilt0, held=None, finger=finger, yaw1=yaw1),
            self._joint_path(legs[-1][-1], goal, finger),
        ))
        return np.vstack([legs[0], legs[1][1:], legs[2][1:]])

    def _joint_path(self, q0: np.ndarray, q1: np.ndarray, finger: float) -> np.ndarray:
        """Interpolate arm angles linearly, checking clearance every 0.02 rad.

        Returns:
            Arm angles along the move.
        """
        count = max(2, int(np.ceil(np.max(np.abs(q1 - q0)) / 0.02)) + 1)
        path = np.linspace(q0, q1, count)
        blocks = self._block_qpos()
        for q in path:
            self._check_clear(q, finger, blocks, self._held, ())
        return path

    def _check_clear(
        self,
        q: np.ndarray,
        finger: float,
        blocks: dict[str, np.ndarray],
        held: _Held | None,
        ignore: tuple[str, ...],
    ) -> None:
        if held is not None:
            tcp, rot = self.kin.forward(q)
            pose = np.empty(7)
            pose[:3] = tcp + rot @ held.rel_pos
            self._mujoco.mju_mat2Quat(pose[3:], (rot @ held.rel_rot).ravel())
            blocks = {**blocks, held.block: pose}
        hits = self.checker.contacts(q, finger, blocks, held=None if held is None else held.block, ignore=ignore)
        if hits:
            a, b, dist = hits[0]
            msg = "planning_failure"
            raise ExpertFailure(msg, f"{a} comes {dist * 1000:.1f} mm from {b}")

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _follow(
        self, path: np.ndarray, *, finger_to: float | None = None, cartesian: float = 0.0
    ) -> Iterator[np.ndarray]:
        """Yield targets along *path* on a minimum-jerk profile, the gripper moving to *finger_to* meanwhile."""
        path = np.asarray(path)
        if len(path) and np.max(np.abs(path[0] - self._q)) > 1e-6:
            path = np.vstack([self._q, path])
        finger0 = self._finger
        finger1 = finger0 if finger_to is None else finger_to
        steps = np.abs(np.diff(path, axis=0))
        length = steps.sum(axis=0)
        duration = max(
            0.2,
            float(np.max(1.875 * length / self._vmax)),
            float(np.max(np.sqrt(5.7735 * length / self._amax))),
            1.875 * abs(cartesian) / (self.config.cartesian_speed * self.config.speed_scale),
            abs(finger1 - finger0) / 0.04,
        )
        # Spend the time where the slowest joint has the most to do.
        weights = np.max(steps / self._vmax, axis=1) if len(steps) else np.zeros(0)
        progress = np.concatenate([[0.0], np.cumsum(weights)])
        progress = progress / progress[-1] if progress[-1] > 0 else np.linspace(0.0, 1.0, len(path))
        ticks = max(1, int(np.ceil(duration / self.dt)))
        for i in range(1, ticks + 1):
            s = _min_jerk(i / ticks)
            q = np.array([np.interp(s, progress, path[:, j]) for j in range(path.shape[1])])
            self._q = q
            self._finger = finger0 + s * (finger1 - finger0)
            yield self._target()

    def _ramp_finger(self, finger: float, duration: float) -> Iterator[np.ndarray]:
        start = self._finger
        ticks = max(1, int(np.ceil(duration / self.dt)))
        for i in range(1, ticks + 1):
            self._finger = start + _min_jerk(i / ticks) * (finger - start)
            yield self._target()

    def _hold(self, duration: float) -> Iterator[np.ndarray]:
        for _ in range(max(1, int(np.ceil(duration / self.dt)))):
            yield self._target()

    def _target(self) -> np.ndarray:
        return np.append(self._q, self._finger)


def _min_jerk(s: float) -> float:
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _wrap_half(angle: float) -> float:
    """Wrap an angle between two symmetric jaws (period pi) into [-pi/2, pi/2)."""
    return float((angle + np.pi / 2) % np.pi - np.pi / 2)


__all__ = ["ARM_JOINTS", "PHASES", "ExpertConfig", "ExpertFailure", "HoneycombExpert"]
