# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scripted demonstrator for the ``bucket_sort`` scene across supported robot profiles.

What differs per robot (joint and actuator names, the gripper's command, the home pose, the joint
speed limits) comes from its arms in :mod:`.bucket_sort_arms`; on the Duo, each attempt goes to one
arm while the other holds its home.
The SO-101 uses :mod:`.bucket_sort_so101` for its five-joint task and asymmetric grasp geometry.

It reads privileged simulation state (the instruction, the bucket and object poses) and writes the
arm's joint targets one control tick at a time, so the autopilot (``autopilot.py``) can drive the arm
or publish the targets as a virtual leader. Each episode it:

1. waits a moment for the objects to settle, then plans one attempt: the hand turns its fingers
   across the named object's short horizontal side (of the two symmetric yaws, the one whose plan
   keeps the wrist further from its limits), stops above the object, descends straight down and
   closes;
2. lifts the object, carries it above the rim of the named bucket, lowers it into the opening and
   opens the hand a little;
3. rises and returns home, then waits for the episode's success and the scene's next episode.

Motions are minimum-jerk profiles of the hand's position, yaw and opening, overlapped where one move
blends into the next (as human reaching does), turned into joint targets by damped least-squares
inverse kinematics seeded from the previous tick, so the arm never jumps to another IK branch. A
plan is checked before it runs: IK residual, joint limits with a margin, joint speed, and the
clearance of the swept hand (and of the held object) from the buckets, the other objects and the
table. Every episode draws its heights, speeds, grasp offset, yaw choice and pauses from its own
generator, drawn from the demonstrator's: the same seed repeats the same episodes.

A grasp that does not lift the object, an object that slips out on the way, or one that lands
outside the bucket gets one retry: the hand lets go and returns home, and once the object rests (on
the table, in reach, its long side level) a new attempt with fresh parameters starts from there.
After that the episode is marked ``failed`` and the demonstrator asks for a scene reset
(:meth:`BucketSortDemonstrator.take_reset_request`), so a recorder can discard the episode and the
next one starts. A target object that moves or turns before the grasp re-plans the approach; a target bucket
that moves during the carry or the descent into it, up to the release, re-plans the place. The
buckets are free bodies: their poses are read from the live data on every check and copied, with
the objects', from ``qpos`` into every plan.

In ``leader`` mode nothing but a client sends the targets back. When the arm does not reach a
plan's last target within :data:`CATCH_UP_S`, the demonstrator stops (``stalled``) instead of
failing and resetting episodes that nobody runs.

Planning an attempt takes from a tenth of a second (an FR3) to several seconds (a leaning arm, or
two arms). With ``background_planning`` (as the autopilot runs it), :meth:`BucketSortDemonstrator.step`
plans on a thread of its own, from a copy of the simulation's data, so the control tick never waits
for it: meanwhile the phase reads ``planning`` and the arm brakes to a stop or holds its targets,
and the simulation (with the virtual leader it publishes) keeps ticking.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from itertools import starmap
from typing import TYPE_CHECKING, Literal

import numpy as np
from loguru import logger

from physicalai_mujoco_plugin.bucket_sort import (
    BUCKET_COLORS,
    DEFAULT_LAYOUT,
    OBJECT_Y,
    OBJECTS,
    bucket_containing,
    bucket_interior,
)
from physicalai_mujoco_plugin.bucket_sort_arms import (
    FR3_ARM,
    FRANKA_GRIP_OPEN,
    FRANKA_HEIGHTS,
    BucketSortArm,
    Heights,
)

FrankaArm = BucketSortArm

if TYPE_CHECKING:
    from collections.abc import Callable

    from physicalai_mujoco_plugin.bucket_sort import BucketSortTask, Instruction

ARM_JOINTS = FR3_ARM.joints
ACTUATORS = (*FR3_ARM.actuators, FR3_ARM.gripper)
"""The ``franka_fr3`` channels, in action order: seven arm joints (radians in the model) and the hand's width (m)."""
HAND_BODY = "hand"
TCP_LOCAL = np.array([0.0, 0.0, 0.1034])
"""Franka's TCP in the hand frame: between the finger tips, 103.4 mm from the hand's base."""
HOME_Q = np.array(FR3_ARM.home)
"""Franka's ready pose, the scene's home: the hand 0.49 m above the table, fingers down."""
HOME_YAW = -np.pi / 2
"""World yaw of the closing axis (the hand's y axis) at :data:`HOME_Q`."""
GRIP_OPEN = FRANKA_GRIP_OPEN
"""The hand's full opening, in metres."""

FR3_DQ_MAX = np.array(FR3_ARM.dq_max)
"""FR3 joint velocity limits, rad/s (Franka's FR3 datasheet)."""
FR3_DDQ_MAX = np.array(FR3_ARM.ddq_max)
"""FR3 joint acceleration limits, rad/s^2."""
FR3_DDDQ_MAX = np.full(7, 5000.0)
"""FR3 joint jerk limits, rad/s^3."""
JOINT_MARGIN = float(np.radians(7.0))
"""The IK keeps every joint this far inside the FR3's hardware limits."""
SPEED_FRACTION = 0.5
"""A plan may use at most this fraction of the FR3's joint velocity limits."""
ACCEL_FRACTION = 0.5
"""A plan may use at most this fraction of the FR3's joint acceleration limits."""
START_BLEND_S = 0.5
"""A plan fades in any first-tick IK correction over this long."""
MAX_STRETCH = 3.0
"""A move that is too fast for the joints is stretched to at most this many times its duration."""
MAX_TICK_SPEED = 0.8
"""Joint targets never change faster than this fraction of the limits, even where the IK would jump."""

MIN_TCP_Z = 0.013
"""Lowest grasp: the finger pads reach 9 mm below the TCP, so they stay 4 mm above the table."""
CLEARANCE = {
    "bucket": 0.012,
    "objects": 0.008,
    "table": 0.002,
    "held_bucket": 0.010,
    "held_objects": 0.008,
    "arm": 0.03,
}
"""Smallest planned distance, in metres, from the robot (or the object it holds) to each kind of obstacle.

``arm`` is the working arm's distance from another arm that holds still (the Duo's)."""
IK_POS_TOL = 0.003
IK_ROT_TOL = float(np.radians(2.0))
SHOULDER_SINGULAR_WIDTH = 0.3
SHOULDER_SINGULAR_WEIGHT = 1.0
IK_DAMPING = 0.03
"""Damping of the least-squares step (m, rad): small, the targets stay well inside the workspace."""
MAX_IK_STEP = 0.1
"""Largest joint change, in radians, of one IK iteration."""
CHECK_EVERY = 2
TILT_STEP = float(np.radians(5.0))
"""Steps in which the planner tries leaning the hand further (``FrankaIK.least_tilt``)."""
GRASP_TILT = float(np.radians(15.0))
"""The most the hand leans at the grasp (over the object, down to it, closing): nearly fingers-down."""
"""Clearance is checked every this many ticks of a plan."""
WRIST_PROBE_Z = 0.15
"""TCP height at which a tilted arm's joint 7 is estimated for a yaw over a point (:meth:`Planner.predicted_q7`)."""

LIFT_CHECK_DZ = 0.04
"""The grasp is checked once the hand has risen this far above the grasp height."""
LIFT_CHECK_WAIT_S = 1.0
"""The lift is judged at most this long after its planned tick, however far the arm lags."""
LIFTED_DZ = 0.02
"""A held object has risen at least this far above where it lay."""
HELD_DISTANCE = 0.045
"""A held object's centre stays within this distance of the TCP."""
SETTLE_TIMEOUT_S = 10.0
"""Give up on an object that does not come to rest within this long."""
SETTLE_CHECK_S = 1.2
"""After returning home, wait this long for the placed object to come to rest before judging it."""
CATCH_UP_S = 1.5
"""At the end of a plan, wait at most this long for the arm to reach its last target."""
STALL_ERROR = 0.3
"""A joint further than this (rad) from its target for :data:`CATCH_UP_S` means nobody follows the targets.

The position servos lag up to 0.2 rad at the plan's top speed; a client easing the targets adds
its own delay."""
BRAKE_S = 0.35
"""An abandoned motion slows to a stop over this long."""
FAILURE_HOLD_S = 1.0
"""A failed episode is reported this long, at home, before the reset is requested."""
REPLAN_SHIFT = 0.012
"""Re-plan the approach when the target object moved this far (m) before the grasp."""
REPLAN_TURN = float(np.radians(5.0))
"""Re-plan the approach when the target object's grasp axis turned this far before the grasp."""
RETRY_X = (0.24, 0.52)
RETRY_Y = (OBJECT_Y[0] - 0.02, OBJECT_Y[1] + 0.02)
"""Where a retry picks the object up again: around the spawn area (``bucket_sort.OBJECT_X`` and
``OBJECT_Y``), with room for the nudge a missed grasp gives it."""
MAX_REPLANS = 3
DEFAULT_MAX_ATTEMPTS = 2
"""Attempts per episode, the retry included, unless an autopilot episode asks for others
(``EpisodeOptions.max_attempts``)."""
STUCK_PHASES = frozenset({"carry", "lower", "release"})
"""Where a stuck start puts the hand: on the way to the bucket or over it (``stuck_start``)."""
STUCK_GRIP = (0.0, 0.03)
"""The hand's opening at a stuck start, metres: closed or almost, as if it held the object."""
STUCK_MOVE_S = (1.5, 2.5)
"""How long the move to a stuck start takes, seconds."""
STUCK_TRIES = 8
"""Poses of the planned path tried before a stuck start gives up."""
STILL_SPEED = 0.01
"""With several arms, an arm whose joints are all slower than this (rad/s) is still (``_arms_still``)."""
STILL_S = 0.1
"""How long the arms must be still on their targets before an attempt is planned."""
TARGET_TOLERANCE = 1e-4
"""How close (rad) an arm's actuator targets must be to the ones it holds; a client's degrees round a little."""
OUT_OF_REACH = 0.02
"""With several arms, a best-effort plan whose IK misses by more than this (m), or that comes too close
to an arm holding still, does not run: the episode fails instead (no arm reaches it)."""

PLAN_WAIT_S = 0.02
"""Background planning: how long the tick that starts a plan waits for it before the arm holds.

A plan done by then runs from this tick, exactly as planned in the tick; a longer one runs from the
first tick after it is done."""
PLAN_YIELD_S = 0.0005
"""Background planning: the planner lets the control thread run (releases the GIL) this often."""

Phase = Literal[
    "idle",
    "settle",
    "planning",
    "approach",
    "descend",
    "close",
    "lift",
    "carry",
    "lower",
    "release",
    "retreat",
    "return",
    "done",
    "failed",
    "stalled",
]
Outcome = Literal["running", "success", "failed", "stalled"]
PlanKind = Literal["attempt", "place", "home"]
"""A whole attempt (pick, place, home), the rest of one with the object in the hand, or the way home."""


# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class DemoParams:
    """Motion parameters of one attempt (metres, seconds, radians); :meth:`sample` randomizes them."""

    start_pause_s: float = 0.6
    """Wait after the episode starts, for the objects to settle."""
    transit_speed: float = 0.42
    """Peak hand speed of the long moves (approach, carry, return), m/s."""
    fine_speed: float = 0.12
    """Peak hand speed of the descent onto the object and into the bucket, m/s."""
    lift_speed: float = 0.18
    yaw_speed: float = 1.5
    """Peak turn rate of the hand about the vertical, rad/s."""
    held_accel: float = 1.0
    """Peak hand acceleration with the object in the hand, m/s^2."""
    pregrasp_height: float = 0.10
    """Height of the stop above the grasp."""
    lift_height: float = 0.10
    """Height above the grasp of the vertical lift, before the carry blends in."""
    carry_z: float = 0.23
    """TCP height of the carry: the held object passes 6 cm or more above the 0.12 m rims."""
    release_z: float = 0.14
    """TCP height where the hand opens over the bucket."""
    grasp_offset: float = 0.0
    """Grasp this far (m) from the object's centre along its long side."""
    grasp_dz: float = 0.002
    """Grasp this far above the object's centre (or :data:`MIN_TCP_Z`)."""
    yaw_noise: float = 0.0
    """Turn of the closing axis away from square to the object's short side."""
    open_margin: float = 0.025
    """Opening beyond the object's width on the way down."""
    release_margin: float = 0.02
    """Opening beyond the object's width to let it go."""
    close_s: float = 0.6
    settle_s: float = 0.3
    """Pause with the hand closed before lifting."""
    release_pause_s: float = 0.2
    """Pause over the bucket before opening."""
    after_release_s: float = 0.4
    blend: float = 0.25
    """How much of a move overlaps the next one, as a fraction of its duration (0: stop between moves)."""
    place_offset: tuple[float, float] = (0.0, -0.01)
    """Release point in the bucket frame, from the interior's centre: across, along (+ toward the open end)."""
    reorient: bool = True
    """Turn the object during the carry so its long side runs along the bucket."""
    release_yaw_noise: float = 0.0
    yaw_choice: float = 0.5
    """Uniform draw that picks between two grasp yaws whose plans are about as good."""

    @classmethod
    def for_heights(cls, heights: Heights = FRANKA_HEIGHTS) -> DemoParams:
        """Return the defaults, with the heights in the middle of *heights* for an arm other than a Franka.

        Returns:
            The parameters.
        """
        if heights == FRANKA_HEIGHTS:
            return cls()

        def mid(span: tuple[float, float]) -> float:
            return (span[0] + span[1]) / 2.0

        return cls(
            pregrasp_height=mid(heights.pregrasp_height),
            lift_height=mid(heights.lift_height),
            carry_z=mid(heights.carry_z),
            release_z=mid(heights.release_z),
        )

    @classmethod
    def sample(cls, rng: np.random.Generator, heights: Heights = FRANKA_HEIGHTS) -> DemoParams:
        """Draw a randomized set of parameters, every one inside what the scene allows (and *heights*).

        Returns:
            The parameters.
        """
        u = rng.uniform
        return cls(
            start_pause_s=float(u(0.4, 1.2)),
            transit_speed=float(u(0.30, 0.55)),
            fine_speed=float(u(0.08, 0.16)),
            lift_speed=float(u(0.12, 0.24)),
            yaw_speed=float(u(1.0, 2.0)),
            held_accel=float(u(0.7, 1.2)),
            pregrasp_height=float(u(*heights.pregrasp_height)),
            lift_height=float(u(*heights.lift_height)),
            carry_z=float(u(*heights.carry_z)),
            release_z=float(u(*heights.release_z)),
            grasp_offset=float(u(-0.006, 0.006)),
            grasp_dz=float(u(0.0, 0.004)),
            yaw_noise=float(np.radians(u(-7.0, 7.0))),
            open_margin=float(u(0.018, 0.035)),
            release_margin=float(u(0.012, 0.03)),
            close_s=float(u(0.45, 0.8)),
            settle_s=float(u(0.15, 0.5)),
            release_pause_s=float(u(0.0, 0.4)),
            after_release_s=float(u(0.25, 0.6)),
            blend=float(u(0.1, 0.35)),
            place_offset=(float(u(-0.008, 0.008)), float(u(-0.03, 0.01))),
            reorient=bool(rng.random() < 0.75),  # noqa: PLR2004
            release_yaw_noise=float(np.radians(u(-10.0, 10.0))),
            yaw_choice=float(rng.random()),
        )


# ----------------------------------------------------------------------
# Minimum-jerk motion script
# ----------------------------------------------------------------------


def min_jerk(s: np.ndarray | float) -> np.ndarray:
    """Return the minimum-jerk profile ``10 s^3 - 15 s^4 + 6 s^5`` of a move's progress, clipped to [0, 1]."""
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def move_duration(distance: float, peak_speed: float, minimum: float = 0.3, peak_accel: float | None = None) -> float:
    """Return how long a minimum-jerk move of *distance* takes at a peak speed of *peak_speed*.

    Its peak speed is 1.875 times its mean speed, and its peak acceleration ``5.77 distance / T^2``.

    Returns:
        The duration in seconds, at least *minimum*, and long enough to stay under *peak_accel*.
    """
    duration = max(minimum, 1.875 * abs(distance) / peak_speed)
    if peak_accel is not None:
        duration = max(duration, float(np.sqrt(5.77 * abs(distance) / peak_accel)))
    return duration


@dataclass
class _Move:
    phase: Phase
    t0: float
    duration: float
    delta: np.ndarray
    target: np.ndarray
    """The state ``(x, y, z, yaw, grip, tilt)`` the script reaches once this move (and those before it) end."""
    q_delta: np.ndarray | None = None
    """Change of the joint-space reference posture over this move (see :meth:`Planner.solve`)."""


class MotionScript:
    """A sum of minimum-jerk moves of the state ``(x, y, z, yaw, grip, tilt)``.

    Each move adds its displacement with a minimum-jerk profile; a move may start before the
    previous one ends (``blend``), which rounds the corner between them while keeping the speed,
    acceleration and jerk continuous.
    """

    def __init__(self, start: np.ndarray, slow: dict[str, float] | None = None) -> None:
        """Start at *start*, ``(x, y, z, yaw, grip[, tilt])``; moves of a phase in *slow* take that many times longer.

        The tilt (how far the hand leans outward, :func:`lean`) is in the state only when *start* has it.
        """
        self.slow = dict(slow or {})
        self.start = np.asarray(start, dtype=np.float64).copy()
        self.end = self.start.copy()
        self.moves: list[_Move] = []
        self.t_end = 0.0

    def add(
        self,
        phase: Phase,
        *,
        pos: np.ndarray | None = None,
        yaw: float | None = None,
        grip: float | None = None,
        duration: float,
        blend: float = 0.0,
        tilt: float | None = None,
    ) -> None:
        """Move to the given position, yaw, opening and tilt (the others keep their value) in *duration* seconds.

        Args:
            phase: The phase it reports while it runs.
            pos: TCP position.
            yaw: Closing-axis yaw, unwrapped: the hand turns the way the numbers say.
            grip: Commanded opening.
            duration: Seconds.
            blend: Fraction of the previous move it overlaps.
            tilt: How far the hand leans outward.
        """
        duration = float(duration) * self.slow.get(phase, 1.0)
        target = self.end.copy()
        if pos is not None:
            target[:3] = pos
        if yaw is not None:
            target[3] = yaw
        if grip is not None:
            target[4] = grip
        if tilt is not None:
            target[5] = tilt  # a script of a leaning arm, whose state has the tilt
        last = self.moves[-1] if self.moves else None
        t0 = self.t_end
        if last is not None and blend > 0.0 and np.any(last.delta):
            t0 = max(last.t0, self.t_end - blend * last.duration)
        self.moves.append(_Move(phase, t0, float(duration), target - self.end, target.copy()))
        self.end = target
        self.t_end = max(self.t_end, t0 + float(duration))

    def pause(self, phase: Phase, seconds: float) -> None:
        """Hold still for *seconds*, reporting *phase*."""
        if seconds > 0.0:
            self.moves.append(_Move(phase, self.t_end, float(seconds), np.zeros(len(self.end)), self.end.copy()))
            self.t_end += float(seconds)

    def at(self, t: np.ndarray) -> np.ndarray:
        """Return the state at times *t*, shape ``(len(t), 5)``."""
        t = np.asarray(t, dtype=np.float64)
        state = np.repeat(self.start[None, :], len(t), axis=0)
        for move in self.moves:
            if np.any(move.delta):
                state += min_jerk((t - move.t0) / move.duration)[:, None] * move.delta[None, :]
        return state

    def reference(self, t: np.ndarray, q_start: np.ndarray) -> np.ndarray:
        """Return the joint-space reference posture at times *t*, shape ``(len(t), 7)``.

        It moves like the state, a minimum-jerk profile per move, by each move's ``q_delta``.
        """
        t = np.asarray(t, dtype=np.float64)
        ref = np.repeat(np.asarray(q_start, dtype=np.float64)[None, :], len(t), axis=0)
        for move in self.moves:
            if move.q_delta is not None and np.any(move.q_delta):
                ref += min_jerk((t - move.t0) / move.duration)[:, None] * move.q_delta[None, :]
        return ref

    def phases(self, t: np.ndarray) -> list[Phase]:
        """Return the phase at each time: that of the last move started by then."""
        starts = np.array([move.t0 for move in self.moves])
        out: list[Phase] = []
        for value in np.asarray(t):
            index = int(np.searchsorted(starts, value + 1e-9, side="right")) - 1
            out.append(self.moves[max(index, 0)].phase)
        return out

    @property
    def end_tilt(self) -> float:
        """The tilt the script ends at; 0 for a script without one."""
        return float(self.end[5]) if len(self.end) > 5 else 0.0  # noqa: PLR2004

    def first_time(self, phase: Phase) -> float:
        """Return when the first move of *phase* starts, or the end of the script.

        Returns:
            Seconds from the start.
        """
        return next((move.t0 for move in self.moves if move.phase == phase), self.t_end)


# ----------------------------------------------------------------------
# Kinematics
# ----------------------------------------------------------------------


def hand_rotation(yaw: float) -> np.ndarray:
    """Return the hand's world orientation with the fingers down and the closing axis at *yaw*.

    Returns:
        The 3x3 rotation; its columns are the hand's x, y (closing) and z (finger) axes.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, -1.0]])


def lean(rotation: np.ndarray, outward: np.ndarray, tilt: float) -> np.ndarray:
    """Return *rotation* turned by *tilt* about the level axis across *outward*: the fingers lean outward.

    Args:
        rotation: An orientation, its third column the approach axis (fingers down: straight down).
        outward: The horizontal direction from the arm's base to the hand.
        tilt: The angle, radians; positive turns the approach toward *outward*.

    Returns:
        The turned 3x3 rotation.
    """
    axis = np.array([outward[1], -outward[0], 0.0])
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or abs(tilt) < 1e-12:  # noqa: PLR2004
        return rotation
    axis /= norm
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    turn = np.eye(3) + np.sin(tilt) * cross + (1.0 - np.cos(tilt)) * cross @ cross
    return turn @ rotation


def wrap_near(angle: float, reference: float, period: float = 2.0 * np.pi) -> float:
    """Return *angle* plus a whole number of periods, as close as possible to *reference*.

    Returns:
        The shifted angle.
    """
    return float(angle + period * np.round((reference - angle) / period))


# ----------------------------------------------------------------------
# Planning off the control tick
# ----------------------------------------------------------------------


class PlanCancelledError(Exception):
    """A plan on its own thread was cancelled: the demonstrator was reset while it planned."""


_planning = threading.local()
"""``job``: the :class:`_PlanJob` whose thread this is, on a planning thread."""


def _checkpoint() -> None:
    """On a planning thread, let the control thread run now and then, and stop a cancelled plan.

    The planner calls it in its inner loops. Planning is mostly short Python and NumPy calls that
    hold the GIL; a thread that holds it hands it over only every ``sys.getswitchinterval()``
    (5 ms), and the control tick needs it after each physics step, so without these pauses a tick
    takes ten times as long. Elsewhere it does nothing. A cancelled plan stops here, by
    :class:`PlanCancelledError`.
    """
    job = getattr(_planning, "job", None)
    if job is not None:
        job.checkpoint()


class _PlanJob:
    """One plan on its own thread, which has the demonstrator's state to itself until it ends.

    Meanwhile the control thread only outputs :attr:`hold`, and the demonstrator's
    :meth:`~BucketSortDemonstrator.reset` marks the job :attr:`cancelled` instead of resetting; the
    control thread collects the job once :attr:`done` is set (``BucketSortDemonstrator._finish``).
    """

    def __init__(
        self, work: Callable[[], object], hold: np.ndarray | None, brake_ticks: int, after: _PlanJob | None
    ) -> None:
        self.hold = hold
        """Targets per tick while it plans, model units: where the arm is, then its braking; the last holds.
        ``None``: hold the actuators' targets."""
        self.brake_ticks = brake_ticks
        """Braking ticks in :attr:`hold` (after its first row), which the plan starts with."""
        self.ticks = 0
        """Control ticks since the one that started it."""
        self.cancelled = False
        self.status: dict[str, object] | None = None
        """The demonstrator's status when it started, which it reports meanwhile."""
        self.result: object = None
        self.error: Exception | None = None
        self.done = threading.Event()
        self._work = work
        self._after = after
        self._yielded = 0.0
        self.thread = threading.Thread(target=self._main, name="bucket-sort-planner", daemon=True)

    def start(self) -> None:
        """Start planning."""
        self.thread.start()

    def checkpoint(self) -> None:
        """Release the GIL every :data:`PLAN_YIELD_S`; raise once cancelled.

        Raises:
            PlanCancelledError: When the plan was cancelled.
        """
        if self.cancelled:
            raise PlanCancelledError
        now = time.perf_counter()
        if now - self._yielded >= PLAN_YIELD_S:
            # sleep(0) keeps the GIL on macOS; any real sleep hands it to a waiting thread.
            time.sleep(1e-6)
            self._yielded = time.perf_counter()

    def _main(self) -> None:
        _planning.job = self
        try:
            if self._after is not None:
                self._after.thread.join()  # a cancelled plan still on its way out
            self._yielded = time.perf_counter()
            self.result = self._work()
        except PlanCancelledError:
            self.cancelled = True
        except Exception as exc:  # noqa: BLE001 - handed to the control thread
            self.error = exc
        finally:
            _planning.job = None
            self.done.set()


class FrankaIK:
    """Damped least-squares IK of a Franka arm's TCP: a position, fingers down, the closing axis at a yaw.

    The FR3 has one joint more than the task needs. That redundancy (where the wrist sits on a
    small circle about the hand's vertical axis, with the elbow swinging along) is resolved in the
    task's null space: :meth:`solve` pulls toward a reference posture, and :meth:`optimize` moves
    the arm away from its joint limits, which matters most for the elbow (folded over the near
    objects, nearly straight over the far end of a bucket). Joints stay :data:`JOINT_MARGIN` inside
    the hardware limits; a joint pinned there drops out of the solve (an active set). It runs on a
    private ``MjData``, so the simulation is untouched.

    The arm (:class:`~.bucket_sort_arms.BucketSortArm`) names the joints, the tool and the home pose;
    it defaults to the ``franka_fr3`` profile's FR3. A six-joint arm has no redundancy left. An arm
    with a :attr:`~.bucket_sort_arms.BucketSortArm.max_tilt` may lean the hand outward from the base
    (:func:`lean`) by a *tilt* the planner chooses, and its yaw is the closing axis' with the lean
    taken out.
    """

    def __init__(self, model: object, arm: FrankaArm = FR3_ARM) -> None:
        """Resolve *arm*'s joints and hand on *model*."""
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model = model
        self.arm = arm
        self.data = mujoco.MjData(model)
        joints = [model.joint(arm.name(name)).id for name in arm.joints]
        self.qpos_adr = np.array([int(model.jnt_qposadr[j]) for j in joints])
        self.dof_adr = np.array([int(model.jnt_dofadr[j]) for j in joints])
        self.hard_lower = np.array([float(model.jnt_range[j][0]) for j in joints])
        self.hard_upper = np.array([float(model.jnt_range[j][1]) for j in joints])
        margin = JOINT_MARGIN if arm.joint_margin is None else arm.joint_margin
        self.lower = self.hard_lower + margin
        self.upper = self.hard_upper - margin
        self._centre = (self.hard_lower + self.hard_upper) / 2.0
        self._half = (self.hard_upper - self.hard_lower) / 2.0
        self.finger_adr = np.array([int(model.jnt_qposadr[model.joint(arm.name(name)).id]) for name in arm.fingers])
        site_rotation = np.eye(3)
        if arm.tool_site is not None:
            site = int(model.site(arm.name(arm.tool_site)).id)
            self.hand = int(model.site_bodyid[site])
            self.tcp_local = np.array(model.site_pos[site], dtype=np.float64)
            flat = np.zeros(9)
            mujoco.mju_quat2Mat(flat, model.site_quat[site])
            site_rotation = flat.reshape(3, 3)
        else:
            self.hand = int(model.body(arm.name(arm.tool_body)).id)
            self.tcp_local = np.array(arm.tcp, dtype=np.float64)
        approach = site_rotation @ np.asarray(arm.approach, dtype=np.float64)
        closing = site_rotation @ np.asarray(arm.closing, dtype=np.float64)
        self.tool_axes = np.column_stack([np.cross(closing, approach), closing, approach])
        """The hand's axes in the tool body's frame, as :func:`hand_rotation` orders them: across, closing, approach."""
        self.plain = arm.max_tilt <= 0.0 and np.array_equal(self.tool_axes, np.eye(3))
        """Fingers always down on a Franka Hand: the orientation is the tool body's, unchanged."""
        self.grip_open = float(arm.grip_open)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self.damping = IK_DAMPING
        self.home = np.array(arm.home)
        """The arm's home pose: plans start and end there."""
        mujoco.mj_kinematics(model, self.data)
        base = np.array(self.data.xpos[model.jnt_bodyid[joints[0]]][:2], dtype=np.float64)
        self.base_xy = np.zeros(2) if np.allclose(base, 0.0, atol=1e-12) else base
        """Where the base joint's axis meets the table: the hand leans outward from it."""
        self.home_yaw = float(arm.home_yaw) if arm.home_yaw is not None else self.fk(self.home)[1]
        """World yaw of the closing axis at :attr:`home`."""

    def set_arm(self, q: np.ndarray, grip: float | None = None) -> None:
        """Put the private arm at *q*, set its gripper from opening *grip*, and update kinematics."""
        self.data.qpos[self.qpos_adr] = q
        if grip is not None:
            width = min(max(grip, 0.0), self.grip_open)
            self.data.qpos[self.finger_adr] = self.arm.grip_target(width) if self.arm.hinged_gripper else width / 2.0
        self._mujoco.mj_kinematics(self.model, self.data)

    def tcp(self, data: object | None = None) -> np.ndarray:
        """Return the TCP's world position (of *data*, by default the private one)."""
        data = self.data if data is None else data
        return data.xpos[self.hand] + data.xmat[self.hand].reshape(3, 3) @ self.tcp_local

    def outward(self, pos: np.ndarray) -> np.ndarray:
        """Return the horizontal unit direction from the base's axis to *pos* (zero over the base).

        Returns:
            ``(x, y)``.
        """
        out = np.asarray(pos[:2], dtype=np.float64) - self.base_xy
        norm = float(np.linalg.norm(out))
        return out / norm if norm > 1e-9 else np.zeros(2)  # noqa: PLR2004

    def hand_axes(self, data: object | None = None) -> np.ndarray:
        """Return the hand's world axes in :func:`hand_rotation`'s order: across, closing, approach.

        Returns:
            The 3x3 rotation.
        """
        data = self.data if data is None else data
        return data.xmat[self.hand].reshape(3, 3) @ self.tool_axes

    def tilt(self, data: object | None = None) -> float:
        """Return how far the hand leans outward from fingers-down, radians.

        Returns:
            The angle; 0 for an arm that keeps its fingers down.
        """
        if self.plain:
            return 0.0
        data = self.data if data is None else data
        approach = self.hand_axes(data)[:, 2]
        out = self.outward(self.tcp(data))
        return float(np.arctan2(approach[0] * out[0] + approach[1] * out[1], -approach[2]))

    def target_rotation(self, pos: np.ndarray, yaw: float, tilt: float = 0.0) -> np.ndarray:
        """Return the tool body's world orientation for the hand at *pos*, closing along *yaw*, leaning *tilt*.

        Returns:
            The 3x3 rotation.
        """
        if self.plain:
            return hand_rotation(yaw)
        return lean(hand_rotation(yaw), self.outward(pos), tilt) @ self.tool_axes.T

    def yaw(self, data: object | None = None) -> float:
        """Return the closing axis' world yaw, in ``(-pi, pi]``, with the hand's lean taken out."""
        data = self.data if data is None else data
        if self.plain:
            axis = data.xmat[self.hand].reshape(3, 3)[:, 1]
        else:
            axes = lean(self.hand_axes(data), self.outward(self.tcp(data)), -self.tilt(data))
            axis = axes[:, 1]
        return float(np.arctan2(axis[1], axis[0]))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the TCP position and closing-axis yaw at *q*.

        Returns:
            ``(position, yaw)``; the yaw is wrapped to ``(-pi, pi]``.
        """
        self.set_arm(q)
        return self.tcp(), self.yaw()

    def continuous_yaw(self, q: np.ndarray) -> float:
        """Return the closing-axis yaw at *q* on the branch the planner uses: home is :attr:`home_yaw`.

        Turning the hand about the vertical turns the wrist joint (joint 7 on a Franka arm) the other
        way, and the base joint turns it along, so ``home_yaw + (q1 - q1_home) - (q7 - q7_home)``
        tells which turn of the wrapped yaw is meant. On a tilted base (the Duo's) the base joint
        turns the hand less than that, but far less than the half turn that would pick the wrong branch.

        Returns:
            The yaw in radians.
        """
        _, yaw = self.fk(q)
        w = self.arm.wrist
        return wrap_near(yaw, self.home_yaw + float(q[0] - self.home[0]) - float(q[w] - self.home[w]))

    def limit_gradient(self, q: np.ndarray) -> np.ndarray:
        """Return the descent direction of ``sum(((q - centre) / half range) ** 6)``.

        The cost is flat in the middle of each joint's range and steep near its ends.

        Returns:
            Per joint, unscaled.
        """
        x = (q - self._centre) / self._half
        gradient = -6.0 * x**5 / self._half
        if self.arm.shoulder_singularity:
            # Joint 2 near zero lines joints 1 and 3 up (a shoulder singularity): push it off zero.
            width = SHOULDER_SINGULAR_WIDTH
            gradient[1] += SHOULDER_SINGULAR_WEIGHT * 2.0 * q[1] / width**2 * np.exp(-((q[1] / width) ** 2))
        return gradient

    def margin(self, q: np.ndarray) -> float:
        """Return the smallest distance (rad) of any joint to its hardware limit."""
        return float(min((q - self.hard_lower).min(), (self.hard_upper - q).min()))

    def solve(  # noqa: PLR0914 - one numerical routine; splitting it hides the algorithm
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
        """Return joints near *q0* that put the TCP at *pos*, fingers down (or leaning *tilt*), closing along *yaw*.

        Args:
            q0: Seed.
            pos: TCP target.
            yaw: Closing-axis yaw.
            iters: Gauss-Newton iterations at most.
            posture: Where the null space pulls (each iteration, by *posture_gain* of the gap).
            posture_gain: Fraction of the gap to *posture* closed per iteration.
            limit_gain: Step along :meth:`limit_gradient` per iteration.
            null_step: Largest null-space change per iteration (rad).
            tol: Position tolerance (m) to stop early; rotation uses ten times it in radians.
            tilt: How far the hand leans outward (:func:`lean`).

        Returns:
            ``(q, position error in m, orientation error in rad)``.
        """
        mujoco, model, data = self._mujoco, self.model, self.data
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lower, self.upper)
        r_des = self.target_rotation(pos, yaw, tilt)
        quat, e_rot = np.zeros(4), np.zeros(3)
        n = len(q)
        eye6, eye_n = np.eye(6), np.eye(n)
        pos_err, rot_err = np.inf, np.inf
        for it in range(iters + 1):
            _checkpoint()
            data.qpos[self.qpos_adr] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            p = self.tcp()
            e_pos = pos - p
            mujoco.mju_mat2Quat(quat, (r_des @ data.xmat[self.hand].reshape(3, 3).T).ravel())
            mujoco.mju_quat2Vel(e_rot, quat, 1.0)
            pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            pull = np.zeros(n)
            if posture is not None:
                pull += posture_gain * (posture - q)
            if limit_gain > 0.0:
                pull += limit_gain * self.limit_gradient(q)
            size = float(np.abs(pull).max())
            if size > null_step:
                pull *= null_step / size
            converged = pos_err < tol and rot_err < tol * 10.0 and size < 1e-4  # noqa: PLR2004
            if converged or it == iters:
                break
            mujoco.mj_jac(model, data, self._jacp, self._jacr, p, self.hand)
            jac = np.vstack([self._jacp[:, self.dof_adr], self._jacr[:, self.dof_adr]])
            error = np.concatenate([e_pos, e_rot])
            free = np.ones(n, dtype=bool)
            dq = np.zeros(n)
            for _pass in range(n):
                jf = jac * free
                pinv = jf.T @ np.linalg.inv(jf @ jf.T + self.damping**2 * eye6)
                dq = pinv @ error + (eye_n - pinv @ jf) @ (pull * free)
                dq *= free
                blocked = free & (((q >= self.upper - 1e-9) & (dq > 0)) | ((q <= self.lower + 1e-9) & (dq < 0)))
                if not blocked.any():
                    break
                free &= ~blocked
            biggest = float(np.max(np.abs(dq)))
            if biggest > MAX_IK_STEP:
                dq *= MAX_IK_STEP / biggest
            q = np.clip(q + dq, self.lower, self.upper)
        return q, pos_err, rot_err

    def rotation_error(self, pos: np.ndarray, yaw: float, tilt: float) -> float:
        """Measure the orientation task on the current private kinematics.

        Returns:
            The orientation residual in radians.
        """
        target = self.target_rotation(pos, yaw, tilt)
        rot = self.data.xmat[self.hand].reshape(3, 3) @ target.T
        return float(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)))

    def optimize(
        self, q0: np.ndarray, pos: np.ndarray, yaw: float, iters: int = 80, tilt: float = 0.0
    ) -> tuple[np.ndarray, float, float]:
        """Solve for *pos* and *yaw* (leaning *tilt*), then move along the null space away from the joint limits.

        The result stays on the seed's side of the null space, so consecutive key poses solved from
        each other connect without a jump.

        Returns:
            ``(q, position error in m, orientation error in rad)``.
        """
        q, e_pos, e_rot = self.solve(q0, pos, yaw, iters=30, tilt=tilt)
        return (
            self.solve(q, pos, yaw, iters=iters, limit_gain=0.02, null_step=0.03, tol=1e-6, tilt=tilt)
            if iters
            else (q, e_pos, e_rot)
        )

    def least_tilt(
        self, q0: np.ndarray, pos: np.ndarray, yaw: float, max_tilt: float | None = None
    ) -> tuple[float, np.ndarray] | None:
        """Return the smallest lean, in steps of :data:`TILT_STEP` up to *max_tilt*, that reaches *pos*.

        Args:
            q0: Joints to solve from.
            pos: The TCP's position.
            yaw: The closing yaw.
            max_tilt: The most the hand may lean; ``None`` is the arm's ``max_tilt``.

        The first lean the IK reaches within half its tolerances wins; failing that, the most allowed
        lean if it reaches within them.

        Returns:
            ``(tilt, q)``: the lean and the joints there; ``None`` when no lean up to *max_tilt* reaches.
        """
        limit = self.arm.max_tilt if max_tilt is None else min(max_tilt, self.arm.max_tilt)
        steps = int(np.floor(limit / TILT_STEP + 1e-9)) + 1
        tilt, (q, e_pos, e_rot) = 0.0, (np.asarray(q0, dtype=np.float64), np.inf, np.inf)
        for k in range(steps):
            tilt = k * TILT_STEP
            q, e_pos, e_rot = self.optimize(q0, pos, yaw, iters=0, tilt=tilt)
            if e_pos <= IK_POS_TOL / 2 and e_rot <= IK_ROT_TOL / 2:
                return tilt, q
        if e_pos <= IK_POS_TOL and e_rot <= IK_ROT_TOL:
            return tilt, q
        return None


# ----------------------------------------------------------------------
# Scene geometry
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectShape:
    """An object's collision box in its body frame; the hand closes across its long side."""

    half: np.ndarray
    """Half extents along the body's x, y and z."""

    @property
    def long_axis(self) -> int:
        """The body axis of the longest side."""
        return int(np.argmax(self.half))

    @property
    def half_length(self) -> float:
        """Half the longest side."""
        return float(self.half[self.long_axis])

    def grasp_axes(self, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return how to grasp the object lying with *rotation*: across its long side, horizontally.

        This holds lying flat and also rolled about the long side (the resistor rolls), as long as
        the long side lies roughly level.

        Returns:
            ``(closing axis, long axis, width)``: horizontal unit vectors in the world frame and the
            box's width along the closing axis; ``None`` when the long side is not level.
        """
        along = rotation[:, self.long_axis].copy()
        if abs(float(along[2])) > 0.35:  # noqa: PLR2004 - standing on end, or nearly
            return None
        along[2] = 0.0
        along /= np.linalg.norm(along)
        closing = np.array([-along[1], along[0], 0.0])
        width = float(2.0 * np.sum(self.half * np.abs(rotation.T @ closing)))
        return closing, along, width


def object_shape(model: object, name: str) -> ObjectShape:
    """Measure object *name*'s collision hull in its body frame.

    Returns:
        Its box and grasp axis.
    """
    import mujoco  # noqa: PLC0415

    body = int(model.body(name).id)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    rotation = np.zeros(9)
    for geom in np.flatnonzero(np.asarray(model.geom_bodyid) == body):
        if int(model.geom_contype[geom]) == 0 and int(model.geom_conaffinity[geom]) == 0:
            continue
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        points = model.mesh_vert[start : start + count] @ rotation.reshape(3, 3).T + model.geom_pos[geom]
        lo, hi = np.minimum(lo, points.min(axis=0)), np.maximum(hi, points.max(axis=0))
    return ObjectShape(half=(hi - lo) / 2.0)


class _Clearance:
    """Distances from the hand (and a held object) to the buckets, the other objects and the table.

    With *others*, also from the whole working arm to those arms, which hold still.
    """

    def __init__(
        self, model: object, data: object, arm: FrankaArm = FR3_ARM, others: tuple[FrankaArm, ...] = ()
    ) -> None:
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model = model
        self.data = data

        def collision_geoms(body_names: tuple[str, ...]) -> np.ndarray:
            bodies = [int(model.body(name).id) for name in body_names]
            return np.array([
                g
                for g in range(model.ngeom)
                if int(model.geom_bodyid[g]) in bodies and (model.geom_contype[g] or model.geom_conaffinity[g])
            ])

        hand = tuple(arm.name(body) for body in arm.hand_bodies)
        self.robot = collision_geoms((*hand, *(arm.name(link) for link in reversed(arm.links))))
        self.fingers = collision_geoms(tuple(arm.name(body) for body in arm.finger_bodies))
        # The base (link 0) never moves: its distance from another arm's base is the mount's.
        moving = tuple(arm.name(link) for link in arm.arm_links[1:])
        self.arm = collision_geoms((*hand, *moving)) if others else None
        self.other_arms = (
            collision_geoms(tuple(o.name(b) for o in others for b in (*o.arm_links, *o.hand_bodies)))
            if others
            else None
        )
        self.buckets = collision_geoms(tuple(f"bucket_{color}" for color in BUCKET_COLORS))
        self.objects = {name: collision_geoms((name,)) for name in OBJECTS}
        self.table = np.array([int(model.geom("table_top").id)])
        self._fromto = np.zeros(6)

    def _min_distance(self, group_a: np.ndarray, group_b: np.ndarray, cap: float = 0.05) -> float:
        data, model = self.data, self.model
        pa, pb = data.geom_xpos[group_a], data.geom_xpos[group_b]
        ra, rb = model.geom_rbound[group_a], model.geom_rbound[group_b]
        centre = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
        near = centre - ra[:, None] - rb[None, :] < cap
        best = cap
        for i, j in zip(*np.nonzero(near), strict=True):
            distance = self._mujoco.mj_geomDistance(model, data, int(group_a[i]), int(group_b[j]), cap, self._fromto)
            best = min(best, float(distance))
        return best

    def measure(self, *, target: str, held: bool) -> dict[str, float]:
        """Return the smallest distance to each kind of obstacle at the private data's current pose.

        Args:
            target: The object being picked: the fingers may touch it, and it is the held object.
            held: Whether the hand carries *target* (its pose in the private data must follow the hand).

        Returns:
            Distances in metres by :data:`CLEARANCE` key, capped at 5 cm.
        """
        others = np.concatenate([geoms for name, geoms in self.objects.items() if name != target])
        out = {
            "bucket": self._min_distance(self.robot, self.buckets),
            "objects": self._min_distance(self.robot, others),
            "table": self._min_distance(self.fingers, self.table),
        }
        if held:
            out["held_bucket"] = self._min_distance(self.objects[target], self.buckets)
            out["held_objects"] = self._min_distance(self.objects[target], others)
        if self.arm is not None and self.other_arms is not None:
            out["arm"] = self._min_distance(self.arm, self.other_arms)
        return out


# ----------------------------------------------------------------------
# Plans
# ----------------------------------------------------------------------


@dataclass
class JointPlan:
    """Joint targets for every control tick of one plan, with what was checked about them."""

    kind: PlanKind
    dt: float
    q: np.ndarray
    """Arm targets, ``(ticks, 7)``, radians."""
    grip: np.ndarray
    """Hand opening targets, ``(ticks,)``, metres."""
    phases: list[Phase]
    cartesian: np.ndarray
    """The scripted ``(x, y, z, yaw, grip, tilt)`` per tick."""
    lift_check: int | None = None
    """Tick at which the grasp is checked."""
    hold_until: int | None = None
    """Last tick (exclusive) the object must still be in the hand: the start of the release."""
    carry_start: int | None = None
    """First tick of the carry: from there to the release the bucket's pose is checked every tick."""
    bucket_pose: tuple[np.ndarray, float] | None = None
    """The target bucket's position and yaw the plan was made for."""
    yaw_grasp: float = 0.0
    yaw_release: float = 0.0
    pos_error: float = 0.0
    rot_error: float = 0.0
    clearance: dict[str, float] = field(default_factory=dict)
    limit_margin: float = np.inf
    """Smallest distance (rad) of any joint to its hardware limit."""
    peak_speed_ratio: float = 0.0
    """Largest joint speed as a fraction of the FR3's limit."""
    peak_accel_ratio: float = 0.0
    """Largest joint acceleration as a fraction of the FR3's limit."""
    problems: list[str] = field(default_factory=list)
    unreached: bool = False
    """A pose no allowed lean of the hand reaches (``Planner.tilt_at``): the plan never runs."""
    brake_ticks: int = 0
    """Ticks of braking in front of the plan (:meth:`BucketSortDemonstrator._run`)."""

    @property
    def ok(self) -> bool:
        """Whether every check passed."""
        return not self.problems

    def __len__(self) -> int:
        """Return the number of ticks.

        Returns:
            The plan's length.
        """
        return len(self.q)

    def targets(self, tick: int) -> np.ndarray:
        """Return the targets of *tick*, clamped to the plan's ends.

        Returns:
            The joints (rad), then the opening (m).
        """
        tick = min(max(tick, 0), len(self.q) - 1)
        return np.array([*self.q[tick], self.grip[tick]])


def gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth each column of *values* with a Gaussian of *sigma* samples, holding the end values.

    Returns:
        The smoothed array; the first and last rows are unchanged when the ends are at rest.
    """
    radius = max(1, int(np.ceil(3.0 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([np.repeat(values[:1], radius, axis=0), values, np.repeat(values[-1:], radius, axis=0)])
    return np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(values.shape[1])], axis=1)


def joint_smoothness(q: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """Peak joint speed, acceleration and jerk of a target trajectory, by finite differences.

    Returns:
        ``velocity``, ``acceleration`` and ``jerk``: per-joint peaks (rad/s, rad/s^2, rad/s^3).
    """
    q = np.asarray(q, dtype=np.float64)
    zeros = np.zeros(q.shape[1])
    v = np.diff(q, axis=0) / dt if len(q) > 1 else np.zeros((1, q.shape[1]))
    a = np.diff(v, axis=0) / dt if len(v) > 1 else np.zeros((1, q.shape[1]))
    j = np.diff(a, axis=0) / dt if len(a) > 1 else np.zeros((1, q.shape[1]))
    return {
        "velocity": np.abs(v).max(axis=0) if len(v) else zeros,
        "acceleration": np.abs(a).max(axis=0) if len(a) else zeros,
        "jerk": np.abs(j).max(axis=0) if len(j) else zeros,
    }


@dataclass
class SceneSnapshot:
    """What a plan needs from the simulation: the objects and buckets (free joints, in ``qpos``) as they are now."""

    qpos: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray

    @classmethod
    def take(cls, data: object) -> SceneSnapshot:
        """Copy the poses out of *data*.

        Returns:
            The snapshot.
        """
        return cls(np.array(data.qpos), np.array(data.mocap_pos), np.array(data.mocap_quat))


class Planner:
    """Build and check joint plans of one arm for the bucket_sort scene."""

    def __init__(self, model: object, arm: FrankaArm = FR3_ARM, others: tuple[FrankaArm, ...] = ()) -> None:
        """Bind to the scene model and the *arm* that works; planning runs on private data.

        Args:
            model: The bucket_sort model.
            arm: The arm the plans move.
            others: Arms that hold still meanwhile; the plans keep clear of them.
        """
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model = model
        self.arm = arm
        self.ik = FrankaIK(model, arm)
        self.dq_max = np.array(arm.dq_max)
        self.ddq_max = np.array(arm.ddq_max)
        self.clearance = _Clearance(model, self.ik.data, arm, others)
        self._wrist_probe: tuple[tuple[float, float], float, float] | None = None
        """The last point :meth:`predicted_q7` solved a tilted arm for: the point, joint 7 and the yaw there."""
        self.shapes = {name: object_shape(model, name) for name in OBJECTS}
        self._object_qpos = {name: int(model.jnt_qposadr[model.joint(f"{name}:joint").id]) for name in OBJECTS}
        self._object_body = {name: int(model.body(name).id) for name in OBJECTS}
        self._bucket_body = {color: int(model.body(f"bucket_{color}").id) for color in BUCKET_COLORS}
        self.held_width = 0.04
        """The width the last attempt script grasps; the place re-plan and the clearance use it."""
        self.unreached = False
        """Whether the script being built has a pose no allowed lean reaches (:meth:`tilt_at`)."""
        self.tick_null_step = 0.01
        """Largest null-space change per IK iteration while following the reference posture."""
        self.tick_limit_gain = 0.0
        self.tick_iters = 3
        self.smooth_ticks = 3.0
        """Standard deviation, in ticks, of the Gaussian that smooths the joint targets after the IK."""
        """Step along the joint-limit gradient per tick, so a joint slows before its soft limit."""

    # -- scene readout ----------------------------------------------------

    def load(self, snapshot: SceneSnapshot) -> None:
        """Put the snapshot's objects and buckets into the private data."""
        data = self.ik.data
        data.qpos[:] = snapshot.qpos
        data.mocap_pos[:] = snapshot.mocap_pos
        data.mocap_quat[:] = snapshot.mocap_quat
        self._mujoco.mj_kinematics(self.model, data)

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the object's position and rotation matrix in the private data (after :meth:`load`)."""
        body = self._object_body[name]
        return self.ik.data.xpos[body].copy(), self.ik.data.xmat[body].reshape(3, 3).copy()

    def bucket_pose(self, color: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the bucket's position and rotation matrix in the private data (after :meth:`load`)."""
        body = self._bucket_body[color]
        return self.ik.data.xpos[body].copy(), self.ik.data.xmat[body].reshape(3, 3).copy()

    def carry_held(self, name: str, live: object, q: np.ndarray) -> None:
        """Move object *name* in the private data from the hand in *live* to the hand at *q* (after :meth:`load`).

        The object keeps its pose relative to the hand, so a plan that starts at *q* (where braking
        stops) sees it where the hand will hold it then, not where it is now.
        """
        body, adr = self._object_body[name], self._object_qpos[name]
        hand_rot = live.xmat[self.ik.hand].reshape(3, 3)
        relative_pos = hand_rot.T @ (live.xpos[body] - self.ik.tcp(live))
        relative_rot = hand_rot.T @ live.xmat[body].reshape(3, 3)
        data = self.ik.data
        self.ik.set_arm(q)
        hand_rot = data.xmat[self.ik.hand].reshape(3, 3)
        data.qpos[adr : adr + 3] = self.ik.tcp() + hand_rot @ relative_pos
        quat = np.zeros(4)
        self._mujoco.mju_mat2Quat(quat, (hand_rot @ relative_rot).ravel())
        data.qpos[adr + 3 : adr + 7] = quat
        self._mujoco.mj_kinematics(self.model, data)

    # -- grasp geometry ---------------------------------------------------

    def grasp_axes(self, name: str, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Return the closing axis, the long axis and the width to grasp object *name* across.

        An object whose long side is not level gets its flat-lying axes (and is unlikely to be held).

        Returns:
            Horizontal world unit vectors and the width in metres.
        """
        shape = self.shapes[name]
        axes = shape.grasp_axes(rotation)
        if axes is None:
            axes = shape.grasp_axes(np.eye(3))
        return axes  # type: ignore[return-value]

    def grasp_axis_yaw(self, name: str, rotation: np.ndarray) -> float:
        """Return the world yaw of the closing axis across the object (one of two, pi apart).

        Returns:
            The yaw in radians.
        """
        closing, _, _ = self.grasp_axes(name, rotation)
        return float(np.arctan2(closing[1], closing[0]))

    def grasp_width(self, name: str, rotation: np.ndarray) -> float:
        """Return the width the hand closes on, at most the hand's opening."""
        return min(self.ik.grip_open, self.grasp_axes(name, rotation)[2])

    def grasp_point(
        self, name: str, position: np.ndarray, rotation: np.ndarray, params: DemoParams, *, yaw: float | None = None
    ) -> np.ndarray:
        """Return the TCP's grasp position: the centre, shifted along the long side, at a safe height.

        Returns:
            The position.
        """
        _, along, _ = self.grasp_axes(name, rotation)
        del yaw  # Parallel jaws are centred; asymmetric-gripper planners use the grasp heading.
        # Keep the fingers (2 cm wide) on the object.
        limit = self.shapes[name].half_length - 0.012
        point = position + along * float(np.clip(params.grasp_offset, -limit, limit))
        point[2] = max(float(position[2]), self.arm.min_tcp_z) + params.grasp_dz
        return point

    def predicted_q7(self, yaw: float, xy: np.ndarray) -> float:
        """Estimate joint 7 for the hand at *xy* with closing-axis yaw *yaw* (see :meth:`FrankaIK.continuous_yaw`).

        An upright arm at the origin turns its base toward *xy*. A tilted one (the Duo's) is solved
        for: the hand over *xy* at its home yaw, from home, then joint 7 turns against the rest of the yaw.

        Returns:
            Radians.
        """
        ik, w = self.ik, self.arm.wrist
        if self.arm.upright:
            q1 = float(np.arctan2(xy[1] - ik.base_xy[1], xy[0] - ik.base_xy[0]))
            return float(ik.home[w] + (q1 - ik.home[0]) - (yaw - ik.home_yaw))
        key = (float(xy[0]), float(xy[1]))
        if self._wrist_probe is None or self._wrist_probe[0] != key:
            q, _, _ = ik.solve(ik.home, np.array([*key, WRIST_PROBE_Z]), ik.home_yaw, iters=30)
            self._wrist_probe = (key, float(q[w]), ik.continuous_yaw(q))
        _, q7, solved_yaw = self._wrist_probe
        return float(q7 - (yaw - solved_yaw))

    def yaw_candidates(self, axis_yaw: float, current: float, xy: np.ndarray, *, period: float = np.pi) -> list[float]:
        """Return the closing yaws that line up with *axis_yaw*, nearest to *current* first.

        The hand is symmetric under half a turn, so each axis has a yaw every pi; the candidates are
        the two nearest to *current* whose joint 7 stays inside its range.

        Returns:
            One or two yaws, unwrapped near *current*.
        """
        base = wrap_near(axis_yaw, current, period)
        options = [base + k * period for k in (-2, -1, 0, 1, 2)]
        w = self.arm.wrist
        limit_lo, limit_hi = self.ik.lower[w] + 0.1, self.ik.upper[w] - 0.1
        feasible = [y for y in options if limit_lo <= self.predicted_q7(y, xy) <= limit_hi]
        feasible.sort(key=lambda y: abs(y - current))
        return feasible[:2] if feasible else [base]

    def key_margin(self, q: np.ndarray, instruction: Instruction, params: DemoParams, yaw: float) -> float:
        """Return the joint-limit margin of an attempt's key postures with grasp yaw *yaw* (after :meth:`load`).

        Returns:
            The smallest margin (rad) at the grasp and over the bucket, each solved from the one before.
        """
        name = instruction.object
        position, rotation = self.object_pose(name)
        grasp = self.grasp_point(name, position, rotation, params, yaw=yaw)
        key, _, _ = self.ik.optimize(q, grasp, yaw, iters=40, tilt=self.tilt_at(grasp, yaw, grasp=True) or 0.0)
        margin = self.ik.margin(key)
        bucket_pos, bucket_rot = self.bucket_pose(instruction.bucket)
        across = float(np.arctan2(bucket_rot[1, 0], bucket_rot[0, 0]))
        release_yaw = self.yaw_candidates(across, yaw, bucket_pos[:2])[0] if params.reorient else yaw
        over = np.array([bucket_pos[0], bucket_pos[1], params.release_z])
        tilt = self.tilt_at(over, release_yaw) or 0.0
        key, e_pos, _ = self.ik.optimize(key, over, release_yaw, iters=40, tilt=tilt)
        return min(margin, self.ik.margin(key)) - (1.0 if e_pos > IK_POS_TOL else 0.0)

    def tilt_at(self, pos: np.ndarray, yaw: float, *, grasp: bool = False) -> float | None:
        """Return how far the hand leans at *pos* closing along *yaw*: the least that reaches it.

        At the *grasp* (over the object and down to it) the hand leans :data:`GRASP_TILT` at most.
        When no lean reaches, the script uses the most allowed and :attr:`unreached` marks it, so
        :meth:`checked` fails the plan and it never runs.

        Returns:
            Radians, ``None`` for an arm that keeps its fingers down.
        """
        if self.arm.max_tilt <= 0.0:
            return None
        limit = min(GRASP_TILT, self.arm.max_tilt) if grasp else self.arm.max_tilt
        found = self.ik.least_tilt(self.ik.home, pos, yaw, limit)
        if found is None:
            self.unreached = True
            return limit
        return found[0]

    # -- building ---------------------------------------------------------

    def attempt_script(  # noqa: PLR0914
        self,
        start: np.ndarray,
        instruction: Instruction,
        params: DemoParams,
        *,
        grasp_yaw: float,
        slow: dict[str, float] | None = None,
    ) -> tuple[MotionScript, float]:
        """Script one pick-and-place-and-home attempt from *start* (after :meth:`load`).

        Args:
            start: ``(x, y, z, yaw, grip)`` now.
            instruction: What to move where.
            params: Heights, speeds and pauses.
            grasp_yaw: The closing yaw to grasp with (unwrapped).
            slow: Stretch the moves of these phases by these factors.

        Returns:
            The script and the release yaw.
        """
        p = params
        name = instruction.object
        position, rotation = self.object_pose(name)
        grasp = self.grasp_point(name, position, rotation, p, yaw=grasp_yaw)
        self.held_width = self.grasp_width(name, rotation)
        script = MotionScript(start, slow)
        x0 = start[:3]
        open_width = min(self.ik.grip_open, self.held_width + p.open_margin)
        pre = grasp + np.array([0.0, 0.0, p.pregrasp_height])
        # Get up and clear first when starting low and away from the object (a retry).
        if x0[2] < pre[2] - 0.02 and np.linalg.norm(x0[:2] - grasp[:2]) > 0.03:  # noqa: PLR2004
            up = np.array([x0[0], x0[1], max(pre[2], x0[2] + 0.05)])
            script.add(
                "approach",
                pos=up,
                grip=max(start[4], open_width),
                duration=move_duration(up[2] - x0[2], p.lift_speed, 0.5),
                tilt=self.tilt_at(up, float(script.end[3])),
            )
        here, leaning = script.end[:3], script.end_tilt
        tilt = self.tilt_at(pre, grasp_yaw, grasp=True)
        script.add(
            "approach",
            pos=pre,
            yaw=grasp_yaw,
            grip=open_width,
            duration=max(
                move_duration(float(np.linalg.norm(pre - here)), p.transit_speed, 0.8),
                move_duration(grasp_yaw - script.end[3], p.yaw_speed, 0.8),
                move_duration((tilt or 0.0) - script.end_tilt, p.yaw_speed, 0.8),
            ),
            blend=p.blend,
            tilt=tilt,
        )
        # The descent starts once the approach has leaned the hand to its grasp tilt: blended into
        # a lean that is still changing, it would lean more than GRASP_TILT on the way down.
        script.add(
            "descend",
            pos=grasp,
            duration=move_duration(p.pregrasp_height, p.fine_speed, 0.6),
            blend=0.0 if tilt is not None and abs(tilt - leaning) > 1e-9 else p.blend,  # noqa: PLR2004
            tilt=self.tilt_at(grasp, grasp_yaw, grasp=True),
        )
        squeeze = self.arm.squeeze
        script.add("close", grip=0.0 if squeeze is None else max(0.0, self.held_width - squeeze), duration=p.close_s)
        script.pause("close", p.settle_s)
        lift = grasp + np.array([0.0, 0.0, p.lift_height])
        script.add(
            "lift",
            pos=lift,
            duration=move_duration(p.lift_height, p.lift_speed, 0.6, p.held_accel),
            tilt=self.tilt_at(lift, grasp_yaw),
        )

        yaw_release = self._add_place(script, instruction, params, grasp_yaw, (position - grasp)[:2])
        self.add_return(script, p)
        return script, yaw_release

    def place_script(
        self,
        start: np.ndarray,
        instruction: Instruction,
        params: DemoParams,
        offset: np.ndarray,
        slow: dict[str, float] | None = None,
    ) -> tuple[MotionScript, float]:
        """Script the rest of an attempt from *start* with the object in the hand (after :meth:`load`).

        Args:
            start: ``(x, y, z, yaw, grip)`` now.
            instruction: What to move where.
            params: Heights, speeds and pauses.
            offset: The held object's centre from the TCP, horizontally.
            slow: Stretch the moves of these phases by these factors.

        Returns:
            The script and the release yaw.
        """
        script = MotionScript(start, slow)
        if start[2] < params.carry_z - REPLAN_SHIFT:  # re-planned on the way down into the bucket: rise first
            rise = params.carry_z - float(start[2])
            up = np.array([start[0], start[1], params.carry_z])
            script.add(
                "carry",
                pos=up,
                duration=move_duration(rise, params.lift_speed, 0.5),
                tilt=self.tilt_at(up, float(start[3])),
            )
        yaw_release = self._add_place(script, instruction, params, float(start[3]), np.asarray(offset)[:2])
        self.add_return(script, params)
        return script, yaw_release

    def _add_place(  # noqa: PLR0914
        self, script: MotionScript, instruction: Instruction, p: DemoParams, yaw: float, offset: np.ndarray
    ) -> float:
        """Add the carry over the bucket, the descent into its opening and the release.

        The object's centre, not the TCP, goes over the release point; *offset* (the centre from the
        TCP) turns with the hand.

        Returns:
            The release yaw.
        """
        bucket_pos, bucket_rot = self.bucket_pose(instruction.bucket)
        (x_lo, x_hi), (y_lo, y_hi), _ = bucket_interior(self.model, instruction.bucket)
        local = np.array([(x_lo + x_hi) / 2 + p.place_offset[0], (y_lo + y_hi) / 2 + p.place_offset[1], 0.0])
        place = bucket_pos + bucket_rot @ local
        across = float(np.arctan2(bucket_rot[1, 0], bucket_rot[0, 0]))
        yaw_release = self.yaw_candidates(across + p.release_yaw_noise, yaw, place[:2])[0] if p.reorient else yaw
        turn = yaw_release - yaw
        c, s = np.cos(turn), np.sin(turn)
        offset = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
        over = np.array([place[0] - offset[0], place[1] - offset[1], p.carry_z])
        tilt = self.tilt_at(over, yaw_release)
        script.add(
            "carry",
            pos=over,
            yaw=yaw_release,
            duration=max(
                move_duration(float(np.linalg.norm(over - script.end[:3])), p.transit_speed, 0.8, p.held_accel),
                move_duration(turn, p.yaw_speed, 0.8),
                move_duration((tilt or 0.0) - script.end_tilt, p.yaw_speed, 0.8),
            ),
            blend=p.blend,
            tilt=tilt,
        )
        release = np.array([over[0], over[1], p.release_z])
        script.add(
            "lower",
            pos=release,
            duration=move_duration(p.carry_z - p.release_z, p.fine_speed, 0.5, p.held_accel),
            blend=p.blend,
            tilt=self.tilt_at(release, yaw_release),
        )
        script.pause("release", p.release_pause_s)
        script.add("release", grip=min(self.ik.grip_open, self.held_width + p.release_margin), duration=0.45)
        script.pause("release", p.after_release_s)
        return yaw_release

    def add_return(self, script: MotionScript, p: DemoParams) -> None:
        """Add the retreat straight up; :meth:`solve` adds the joint-space way home after it."""
        here = script.end[:3]
        retreat_z = max(here[2] + 0.06, self.arm.heights.retreat_z)
        up = np.array([here[0], here[1], retreat_z])
        script.add(
            "retreat",
            pos=up,
            duration=move_duration(retreat_z - here[2], p.lift_speed, 0.5),
            tilt=self.tilt_at(up, float(script.end[3])),
        )
        if self.arm.max_tilt > 0.0:
            # Home is low for a six-joint arm: go there in a straight line, over the buckets'
            # rims, not in joint space, which dips the hand. The joint-space way home is then short.
            ik = self.ik
            home, _ = ik.fk(ik.home)
            yaw = wrap_near(ik.continuous_yaw(ik.home), float(script.end[3]), np.pi)
            script.add(
                "retreat",
                pos=home,
                yaw=yaw,
                tilt=ik.tilt(),
                duration=max(
                    move_duration(float(np.linalg.norm(home - up)), p.transit_speed, 0.8),
                    move_duration(yaw - script.end[3], p.yaw_speed, 0.8),
                    move_duration(script.end_tilt, p.yaw_speed, 0.8),
                ),
                blend=p.blend,
            )

    def checked(
        self,
        build: Callable[[dict[str, float]], tuple[MotionScript, float]],
        q: np.ndarray,
        dt: float,
        *,
        kind: PlanKind,
        target: str,
        bucket: str,
        held_from: float | None = None,
    ) -> JointPlan:
        """Build a script, solve it, and stretch the moves that are too fast until the joints keep to the limits.

        Args:
            build: Returns the script and its release yaw for a ``slow`` map (phase to stretch factor).
            q: Joint angles at the start.
            dt: Control period.
            kind: What the plan is for.
            target: The object being picked or held.
            bucket: The bucket it goes to; the plan records its pose.
            held_from: When the hand holds the object; ``None`` from the first ``lift`` move, if any.

        Returns:
            The last plan solved (``problems`` says whether it passed).
        """
        slow: dict[str, float] = {}
        plan: JointPlan | None = None
        bucket_pos, bucket_rot = self.bucket_pose(bucket)
        for _ in range(4):
            self.unreached = False
            script, yaw_release = build(slow)
            start = script.first_time("lift") + 0.1 if held_from is None else held_from
            release = next((m.t0 for m in script.moves if m.phase == "release"), script.t_end)
            plan = self.solve(
                script,
                q,
                dt,
                kind=kind,
                target=target,
                held_from=start if start < release else None,
                held_until=release if start < release else None,
            )
            plan.yaw_release = yaw_release
            velocity = np.diff(plan.q, axis=0) / dt
            speed = (np.abs(velocity) / self.dq_max).max(axis=1)
            accel = (np.abs(np.diff(velocity, axis=0)) / (dt * self.ddq_max)).max(axis=1)
            factors: dict[str, float] = {}
            for k in np.flatnonzero(speed > 0.9 * SPEED_FRACTION):
                ratio = float(speed[k] / (0.85 * SPEED_FRACTION))
                factors[plan.phases[k + 1]] = max(factors.get(plan.phases[k + 1], 1.0), ratio)
            for k in np.flatnonzero(accel > 0.9 * ACCEL_FRACTION):
                ratio = float(np.sqrt(accel[k] / (0.85 * ACCEL_FRACTION)))
                factors[plan.phases[k + 1]] = max(factors.get(plan.phases[k + 1], 1.0), ratio)
            factors.pop("return", None)  # the way home is timed from its own speed limit
            too_fast = plan.peak_speed_ratio > SPEED_FRACTION or plan.peak_accel_ratio > ACCEL_FRACTION
            if not too_fast or not factors:
                break
            for phase, factor in factors.items():
                slow[phase] = min(MAX_STRETCH, slow.get(phase, 1.0) * factor)
        assert plan is not None  # noqa: S101 - the loop runs at least once
        plan.bucket_pose = (bucket_pos, float(np.arctan2(bucket_rot[1, 0], bucket_rot[0, 0])))
        self._annotate(plan)
        if self.unreached:
            plan.unreached = True
            limit = np.degrees(min(GRASP_TILT, self.arm.max_tilt))
            plan.problems.append(
                f"no lean reaches a key pose (at most {limit:.0f} deg at the grasp, "
                f"{np.degrees(self.arm.max_tilt):.0f} deg elsewhere)"
            )
        return plan

    @staticmethod
    def _annotate(plan: JointPlan) -> None:
        """Mark the ticks where the demonstrator checks the grasp, the hold and the bucket."""
        lift_ticks = [k for k, phase in enumerate(plan.phases) if phase == "lift"]
        if lift_ticks:
            z0 = plan.cartesian[lift_ticks[0], 2]
            above = [k for k in lift_ticks if plan.cartesian[k, 2] >= z0 + LIFT_CHECK_DZ]
            plan.lift_check = above[0] if above else lift_ticks[-1]
        release_ticks = [k for k, phase in enumerate(plan.phases) if phase == "release"]
        plan.hold_until = release_ticks[0] if release_ticks else None
        carry_ticks = [k for k, phase in enumerate(plan.phases) if phase == "carry"]
        plan.carry_start = carry_ticks[0] if carry_ticks else None
        if plan.kind == "place":
            plan.lift_check = None

    def solve(  # noqa: PLR0914
        self,
        script: MotionScript,
        q_start: np.ndarray,
        dt: float,
        *,
        kind: PlanKind,
        target: str,
        held_from: float | None = None,
        held_until: float | None = None,
        home_speed: float = 0.3,
        home_blend: float = 0.3,
    ) -> JointPlan:
        """Turn *script* into joint targets every *dt*, then the way home, and check them (after :meth:`load`).

        Args:
            script: The motion.
            q_start: Joint angles at the start (the IK's first seed).
            dt: Control period.
            kind: What the plan is for.
            target: The object being picked (and held from *held_from* to *held_until*, in seconds).
            held_from: When the hand starts carrying the object.
            held_until: When it lets go.
            home_speed: After the script, the arm returns home (:attr:`FrankaIK.home`) in joint space, each
                joint at most this fraction of its speed and acceleration limits.
            home_blend: Fraction of the script's last move that the way home overlaps.

        Returns:
            The plan; ``problems`` lists every check that failed.
        """
        q_start = np.asarray(q_start, dtype=np.float64).copy()
        q_script, pos_error, rot_error = self._follow_script(script, q_start, dt)
        n_script = len(q_script)
        cartesian = script.at(np.arange(n_script) * dt)
        phases = script.phases(np.arange(n_script) * dt)
        # The way home, in joint space: a minimum-jerk move of every joint onto the ready pose,
        # starting while the last move of the script ends.
        delta = self.ik.home - q_script[-1]
        home_s = max(
            1.2,
            1.875 * float(np.max(np.abs(delta) / (home_speed * self.dq_max))),
            float(np.sqrt(5.77 * np.max(np.abs(delta) / (home_speed * self.ddq_max)))),
        )
        last = script.moves[-1] if script.moves else None
        start = script.t_end - (home_blend * last.duration if last is not None and np.any(last.delta) else 0.0)
        ticks = max(n_script, int(np.ceil((start + home_s) / dt)) + 1)
        ramp = min_jerk((np.arange(ticks) * dt - start) / home_s)
        extra = ticks - n_script
        q = np.vstack([q_script, np.repeat(q_script[-1:], extra, axis=0)]) + ramp[:, None] * delta
        cartesian = np.vstack([cartesian, np.repeat(cartesian[-1:], extra, axis=0)])
        grip = cartesian[:, 4] + ramp * (self.ik.grip_open - cartesian[-1, 4])
        home_tick = int(np.ceil(start / dt))
        all_phases: list[Phase] = [*phases, *([phases[-1]] * extra)]
        returning: list[Phase] = ["return"] * (ticks - home_tick)
        all_phases = [*all_phases[:home_tick], *returning]
        plan = JointPlan(
            kind=kind,
            dt=dt,
            q=q,
            grip=grip,
            phases=all_phases,
            cartesian=cartesian,
            pos_error=pos_error,
            rot_error=rot_error,
        )
        self._check_joints(plan)
        held = None
        if held_from is not None and held_until is not None:
            held = (int(np.ceil(held_from / dt)), int(np.floor(held_until / dt)))
        self._check_clearance(plan, target, held)
        return plan

    def _follow_script(  # noqa: PLR0914 - one numerical routine; splitting it hides the algorithm
        self, script: MotionScript, q_start: np.ndarray, dt: float
    ) -> tuple[np.ndarray, float, float]:
        """Solve the IK every tick along *script*, following its reference posture in the null space.

        Key postures come first: at the end of each move, the IK solution furthest from the joint
        limits on the previous key's side of the null space. The reference posture moves between
        them like the hand does. The targets are then smoothed, and any first-tick correction fades in.

        Returns:
            ``(targets (ticks, joints), largest position error, largest orientation error)``.
        """
        ik = self.ik
        key = q_start
        for move in script.moves:
            tilt = float(move.target[5]) if len(move.target) > 5 else 0.0  # noqa: PLR2004
            if not np.any(move.delta[:4]) and not np.any(move.delta[5:]):
                move.q_delta = None
                continue
            new_key, _, _ = ik.optimize(key, move.target[:3], float(move.target[3]), tilt=tilt)
            move.q_delta = new_key - key
            key = new_key
        n_script = max(2, int(np.ceil(script.t_end / dt)) + 1)
        times = np.arange(n_script) * dt
        cartesian = script.at(times)
        tilts = cartesian[:, 5] if cartesian.shape[1] > 5 else np.zeros(n_script)  # noqa: PLR2004
        reference = script.reference(times, q_start)
        q_script = np.zeros((n_script, len(q_start)))
        current = q_start.copy()
        pos_error = rot_error = 0.0
        step_limit = MAX_TICK_SPEED * self.dq_max * dt
        for k in range(n_script):
            solved, e_pos, e_rot = ik.solve(
                current,
                cartesian[k, :3],
                float(cartesian[k, 3]),
                tilt=float(tilts[k]),
                iters=self.tick_iters if k else 30,
                posture=reference[k] if self.tick_null_step > 0.0 else None,
                null_step=self.tick_null_step,
                limit_gain=self.tick_limit_gain,
            )
            # Never faster than MAX_TICK_SPEED of the limits, even where the IK would jump.
            step = np.clip(solved - current, -step_limit, step_limit)
            if np.any(step != solved - current):
                ik.set_arm(current + step)
                e_pos = float(np.linalg.norm(cartesian[k, :3] - ik.tcp()))
            current += step
            q_script[k] = current
            pos_error, rot_error = max(pos_error, e_pos), max(rot_error, e_rot)
        if self.smooth_ticks > 0.0:
            # Round off the kinks a joint limit or the null space leaves.
            q_script = gaussian_smooth(q_script, self.smooth_ticks)
        # The first IK tick snaps a hand that is not quite level (after braking, say) onto the task;
        # fade that correction in over START_BLEND_S instead, so the targets start where the arm is.
        fade = 1.0 - min_jerk(times / START_BLEND_S)
        q_script -= fade[:, None] * (q_script[0] - q_start)[None, :]
        # Measure the task again on the targets as they will run (after the fade-in).
        for k in range(int(np.ceil(START_BLEND_S / dt)), n_script, CHECK_EVERY):
            ik.set_arm(q_script[k])
            pos_error = max(pos_error, float(np.linalg.norm(cartesian[k, :3] - ik.tcp())))
            rot_error = max(rot_error, ik.rotation_error(cartesian[k, :3], float(cartesian[k, 3]), float(tilts[k])))
        return q_script, pos_error, rot_error

    def _check_joints(self, plan: JointPlan) -> None:
        """Record the IK residual, the joint-limit margin and the peak joint speed and acceleration."""
        ik, q = self.ik, plan.q
        if plan.pos_error > IK_POS_TOL or plan.rot_error > IK_ROT_TOL:
            plan.problems.append(f"IK residual {plan.pos_error * 1000:.1f} mm, {np.degrees(plan.rot_error):.1f} deg")
        plan.limit_margin = float(min((q - ik.hard_lower).min(), (ik.hard_upper - q).min()))
        smooth = joint_smoothness(q, plan.dt)
        plan.peak_speed_ratio = float((smooth["velocity"] / self.dq_max).max())
        plan.peak_accel_ratio = float((smooth["acceleration"] / self.ddq_max).max())
        if plan.peak_speed_ratio > SPEED_FRACTION:
            plan.problems.append(f"joint speed {plan.peak_speed_ratio:.0%} of the {self.arm.label} limit")
        if plan.peak_accel_ratio > ACCEL_FRACTION:
            plan.problems.append(f"joint acceleration {plan.peak_accel_ratio:.0%} of the {self.arm.label} limit")

    def finalize_attempt(  # noqa: PLR6301 - subclasses use their bound robot model to validate fallbacks
        self, plan: JointPlan, snapshot: SceneSnapshot, target: str
    ) -> JointPlan:
        """Apply a robot-specific fallback after all normal attempt variants fail.

        Returns:
            The best-effort plan, unchanged for robots without a final fallback.
        """
        del snapshot, target
        return plan

    def arm_clearance(self, q: np.ndarray, snapshot: SceneSnapshot) -> float:
        """Return how close the working arm comes to the arms holding still, at each row of *q* (capped at 5 cm).

        Every row is checked: braking is short. The arms holding still stand as in *snapshot*.

        Returns:
            Metres; infinite without other arms.
        """
        clearance = self.clearance
        if clearance.arm is None or clearance.other_arms is None:
            return float(np.inf)
        self.load(snapshot)
        worst = float(np.inf)
        for row in np.atleast_2d(q):
            _checkpoint()
            self.ik.set_arm(row)
            worst = min(worst, clearance._min_distance(clearance.arm, clearance.other_arms))  # noqa: SLF001
        return worst

    def _check_clearance(self, plan: JointPlan, target: str, held: tuple[int, int] | None) -> None:
        """Sweep the hand (and, between the *held* ticks, the object in it) and record the clearances."""
        ik, data = self.ik, self.ik.data
        adr = self._object_qpos[target]
        position, rotation = self.object_pose(target)
        relative: tuple[np.ndarray, np.ndarray] | None = None
        rest_qpos = np.array(data.qpos[adr : adr + 7])
        worst: dict[str, float] = dict.fromkeys(CLEARANCE, float(np.inf))
        quat = np.zeros(4)
        for k in range(0, len(plan.q), CHECK_EVERY):
            _checkpoint()
            holding = held is not None and held[0] <= k < held[1]
            ik.set_arm(plan.q[k], self.held_width if holding else float(plan.grip[k]))
            if holding:
                hand_pos, hand_rot = ik.tcp(), data.xmat[ik.hand].reshape(3, 3).copy()
                if relative is None:
                    # As grasped: the object sits where it lies now, relative to the closed hand.
                    relative = (hand_rot.T @ (position - hand_pos), hand_rot.T @ rotation)
                data.qpos[adr : adr + 3] = hand_pos + hand_rot @ relative[0]
                self._mujoco.mju_mat2Quat(quat, (hand_rot @ relative[1]).ravel())
                data.qpos[adr + 3 : adr + 7] = quat
            else:
                data.qpos[adr : adr + 7] = rest_qpos
            self._mujoco.mj_kinematics(self.model, data)
            for key, value in self.clearance.measure(target=target, held=holding).items():
                worst[key] = min(worst[key], value)
        data.qpos[adr : adr + 7] = rest_qpos
        plan.clearance = {key: value for key, value in worst.items() if np.isfinite(value)}
        plan.problems += [
            f"{key} clearance {value * 1000:.1f} mm" for key, value in plan.clearance.items() if value < CLEARANCE[key]
        ]


# ----------------------------------------------------------------------
# The demonstrator
# ----------------------------------------------------------------------


def _severity(plan: JointPlan) -> float:
    """Rank failing plans by how far past the budgets they go; IK error and clearance weigh most.

    Returns:
        A score; lower is better.
    """
    return (
        (1e6 if plan.unreached else 0.0)  # after any plan that may run
        + max(0.0, plan.pos_error - IK_POS_TOL) * 1000.0
        + max(0.0, plan.peak_speed_ratio - SPEED_FRACTION)
        + max(0.0, plan.peak_accel_ratio - ACCEL_FRACTION)
        + sum(max(0.0, CLEARANCE[key] - value) * 1000.0 for key, value in plan.clearance.items())
    )


@dataclass(frozen=True)
class StuckStart:
    """The move to a stuck start: targets for every control tick, model units in the channels' order."""

    targets: np.ndarray
    """``(ticks, channels)``: the working arm goes there, the others hold their targets."""
    arm: int
    """The arm that moves, and works the episode's first attempt."""


def smoothstep(s: np.ndarray) -> np.ndarray:
    """Return ``3 s^2 - 2 s^3`` of *s* clipped to [0, 1]: from rest to rest.

    Returns:
        The profile.
    """
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


@dataclass
class DemoStats:
    """Counters over the demonstrator's lifetime."""

    episodes: int = 0
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    retries: int = 0
    replans: int = 0
    plan_problems: int = 0
    """Plans that ran although no candidate passed every check."""


@dataclass
class _Episode:
    serial: int
    instruction: Instruction | None
    rng: np.random.Generator
    params: DemoParams
    start_time: float
    attempt: int = 0
    outcome: Outcome = "running"
    failure: str | None = None
    replans: int = 0
    reasons: list[str] = field(default_factory=list)
    """Why each attempt ended early, in order."""
    retry_pending: bool = False
    """Back home after a failed attempt, the next one starts once the object rests."""
    reset_requested: bool = False


class BucketSortDemonstrator:
    """Put the instructed object in the instructed bucket, one control tick at a time.

    With several arms (the Duo's), one works an attempt while the others hold their targets: each
    attempt goes to the arm that reaches both the object and the bucket, the nearer one first, and
    its plans keep clear of the arms that hold still.

    With *background_planning*, a plan that :meth:`step` starts (an attempt, a re-plan, the way
    home) runs on a thread of its own, from a copy of the data (``mujoco.mj_copyData``); the live
    data stays the control thread's. Until it is done, :attr:`phase` reads ``planning`` and
    :meth:`step` outputs where the arm was, then the braking the plan starts with, then holds; the
    plan then runs from the tick it is done, past the braking already output. A plan done within
    :data:`PLAN_WAIT_S` runs from the tick that started it, as without a thread. :meth:`reset`
    while it plans discards it. :meth:`stuck_start` has :meth:`begin_stuck_start` for the same.
    Called directly, the other methods plan in the calling thread.
    """

    def __init__(  # noqa: PLR0915 - one field per piece of state, each documented
        self,
        model: object,
        task: BucketSortTask,
        *,
        arms: tuple[FrankaArm, ...] = (FR3_ARM,),
        rng: np.random.Generator | None = None,
        randomize: bool = True,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        reset_on_failure: bool = True,
        background_planning: bool = False,
    ) -> None:
        """Bind to the scene model and its task.

        Args:
            model: The bucket_sort model.
            task: The scene's task (``Sim.on_reset``): the instruction and the success test.
            arms: The robot's arms in channel order (:data:`~.bucket_sort_arms.BUCKET_SORT_ARMS`);
                the default is the ``franka_fr3`` profile's FR3.
            rng: Draws each episode's own generator; the same seed repeats the same episodes.
            randomize: Draw each attempt's parameters (:meth:`DemoParams.sample`); otherwise the defaults.
            max_attempts: Attempts per episode, the retry included.
            reset_on_failure: Ask for a scene reset after a failed episode (:meth:`take_reset_request`).
            background_planning: Plan on a thread of its own, so :meth:`step` returns at once.
        """
        from physicalai_mujoco_plugin.profiles.derive import control_kind  # noqa: PLC0415

        self.model = model
        self.task = task
        self.arms = tuple(arms)
        from physicalai_mujoco_plugin.bucket_sort_so101 import SO101Planner  # noqa: PLC0415

        self.planners = tuple(
            (SO101Planner if arm.hinged_gripper else Planner)(model, arm, tuple(o for o in self.arms if o is not arm))
            for arm in self.arms
        )
        self._active = 0
        self.stats = DemoStats()
        self.randomize = randomize
        self.max_attempts = int(max_attempts)
        self.reset_on_failure = reset_on_failure
        self._rng = rng if rng is not None else np.random.default_rng()
        self._actuators = np.array([
            int(model.actuator(arm.name(name)).id) for arm in self.arms for name in (*arm.actuators, arm.gripper)
        ])
        """Every arm's actuators, in output order: seven joints, then the hand, arm by arm."""
        # ctrl per model-unit target: 1 for the FR3, 6375 for the Panda's finger tendon (255 per 0.04 m).
        self._ctrl_per_unit = np.array([
            control_kind(model, int(a))[1] * float(model.actuator_gear[a, 0]) for a in self._actuators
        ])
        self._rows: list[tuple[int, int]] = []
        """Each arm's first output and joint count: its joints, then its gripper."""
        for arm in self.arms:
            start = self._rows[-1][0] + self._rows[-1][1] + 1 if self._rows else 0
            self._rows.append((start, len(arm.joints)))
        self._grip_rows = np.array([start + count for start, count in self._rows])
        self._followers = [
            (int(row), int(model.actuator(arm.name(name)).id), float(self._ctrl_per_unit[row]))
            for arm, row in zip(self.arms, self._grip_rows, strict=True)
            for name in arm.gripper_followers
        ]
        """Actuators that take a gripper's target too (the reBot's second finger): output row, id, ctrl per unit."""
        self._hold: list[np.ndarray | None] = [None] * len(self.arms)
        self._still_since: float | None = None
        self._pinned_arm: int | None = None
        """The arm a stuck start moved, which works the episode's first attempt (several arms)."""
        """Since when every arm stands still on its targets (several arms)."""
        """The targets each arm that does not work holds, model units (seven joints and the opening in metres)."""
        self._object_body = {name: int(model.body(name).id) for name in OBJECTS}
        self._bucket_body = {color: int(model.body(f"bucket_{color}").id) for color in BUCKET_COLORS}
        self._q: np.ndarray | None = None
        self._q_prev: np.ndarray | None = None
        self._braking_from = self.ik.home.copy()
        self._grip = self.arms[0].grip_open
        self._generation: int | None = None
        self._episode: _Episode | None = None
        self._plan: JointPlan | None = None
        self._tick = 0
        self._phase: Phase = "idle"
        self._since = 0.0
        self._plan_end: float | None = None
        self._lag_since: float | None = None
        self._lift_check_since: float | None = None
        self._rest_z = 0.0
        self._planned_object: np.ndarray | None = None
        self._planned_axis = 0.0
        self._reset_requested = False
        self.plans: list[JointPlan] = []
        """Every plan of the current episode, for diagnostics."""
        self.background_planning = background_planning
        self._job: _PlanJob | None = None
        """The plan on its own thread, until the control thread collects it (:meth:`_finish`)."""
        self._scratch: object | None = None
        """The planning thread's copy of the data."""
        self._deferring = False
        """Inside :meth:`step` with background planning: plans go to a thread."""
        self._last_call: float | None = None
        """When :meth:`step` (or :meth:`poll_stuck_start`) last returned, monotonic seconds."""
        self._stuck_result: StuckStart | None = None

    # -- readouts ---------------------------------------------------------

    @property
    def planner(self) -> Planner:
        """The planner of the arm that works now."""
        return self.planners[self._active]

    @property
    def ik(self) -> FrankaIK:
        """The IK of the arm that works now."""
        return self.planners[self._active].ik

    @property
    def active_arm(self) -> FrankaArm:
        """The arm that works now; the others hold still."""
        return self.arms[self._active]

    @property
    def phase(self) -> Phase:
        """What the demonstrator is doing: ``planning`` while a plan runs on its own thread."""
        job = self._job
        if job is not None:
            return "idle" if job.cancelled else "planning"
        return self._phase

    @property
    def planning(self) -> bool:
        """Whether a plan is in flight: its thread runs, or ran and the plan waits for the next tick.

        A plan :meth:`reset` cancelled is not in flight.
        """
        job = self._job
        return job is not None and not job.cancelled

    @property
    def planner_running(self) -> bool:
        """Whether a planning thread still runs, and reads the model: a cancelled one until it stops."""
        job = self._job
        return job is not None and not job.done.is_set()

    def reap(self) -> None:
        """Collect a cancelled plan whose thread has stopped, and apply the reset that waited for it.

        :meth:`step` collects plans too, but a cancelled one may never see another step (the
        autopilot switched off): the control loop calls this every tick.
        """
        job = self._job
        if job is not None and job.cancelled and job.done.is_set():
            self._finish(job)

    @property
    def target(self) -> str | None:
        """The object of the current instruction, if any."""
        episode = self._current_episode()
        return episode.instruction.object if episode is not None and episode.instruction is not None else None

    def _current_episode(self) -> _Episode | None:
        """Return the episode in progress; none once :meth:`reset` cancelled the plan in flight.

        Returns:
            The episode, or ``None``.
        """
        job = self._job
        return None if job is not None and job.cancelled else self._episode

    @property
    def last_plan(self) -> JointPlan | None:
        """The plan that ran last."""
        return self.plans[-1] if self.plans else None

    def status(self) -> dict[str, object]:
        """Return the episode status for ``/health``: instruction, attempt, outcome and why it failed.

        ``outcome`` is ``running``, ``success``, ``failed`` (a recorder discards the episode) or
        ``stalled`` (the arm does not follow the published targets). ``clean`` is false once an
        attempt went wrong (a miss, a slip, a drop), even when the episode still succeeds, for
        example by a dropped object landing in the bucket; a recorder that keeps only smooth
        demonstrations keeps clean successes.

        While a plan runs on its own thread, the status is the one from when it started.
        """
        job = self._job
        if job is not None and not job.cancelled and job.status is not None:
            return dict(job.status)
        episode = self._current_episode()
        return {
            "clean": not episode.reasons if episode is not None else None,
            "instruction": episode.instruction.text if episode is not None and episode.instruction else None,
            "episode": episode.serial if episode is not None else None,
            "attempt": episode.attempt if episode is not None else 0,
            "max_attempts": self.max_attempts,
            "outcome": episode.outcome if episode is not None else None,
            "failure": episode.failure if episode is not None else None,
        }

    def take_reset_request(self) -> bool:
        """Return whether a failed episode wants a scene reset now, once.

        Returns:
            ``True`` once per failed episode.
        """
        if self._job is not None:
            return False  # the planning thread has the state
        requested, self._reset_requested = self._reset_requested, False
        return requested

    def reset(self) -> None:
        """Forget the episode in progress; the next :meth:`step` starts a new one from the arm's pose.

        A plan in flight is discarded: the reset takes effect once its thread ends, within a few
        milliseconds (:func:`_checkpoint`); until then :meth:`step` holds the actuators' targets.
        A finished plan not collected yet, and a stuck start not polled yet, are discarded too.
        """
        job = self._job
        if job is not None and not job.done.is_set():
            job.cancelled = True
            return
        self._job = None
        self._stuck_result = None
        self._reset_state()

    def close(self, timeout_s: float = 2.0) -> None:
        """Cancel a plan in flight and wait for its thread (the scene is unloaded)."""
        job = self._job
        if job is not None:
            job.cancelled = True
            job.thread.join(timeout_s)
            self.reap()

    def _reset_state(self) -> None:
        self._q = None
        self._q_prev = None
        self._plan = None
        self._episode = None
        self._generation = None
        self._phase = "idle"
        self._reset_requested = False
        self._pinned_arm = None

    # -- control ----------------------------------------------------------

    def step(self, data: object, dt: float, *, apply: bool = True) -> np.ndarray:
        """Advance by one control tick of *dt* seconds.

        With *apply*, the targets are written to the actuators; otherwise they are only returned.

        Returns:
            Eight targets per arm in model units, the channels' order (``ACTUATORS`` for the FR3): the
            seven arm joints (radians) and the hand's actuator (the FR3's opening in metres).
        """
        job = self._job
        targets = self._while_planning(job, data, dt) if job is not None else None
        if targets is None:
            new_episode = self._episode is None or self._generation != self.task.reset_count
            if self._q is None or new_episode:
                self._take_targets(data)
            if new_episode:
                self._start_episode(data)
            self._q_prev = self._q.copy()
            self._deferring = self.background_planning
            try:
                self._advance(data, dt)
            finally:
                self._deferring = False
            job = self._job
            # A plan just went to its thread, which has the state now: output where the arm is.
            targets = job.hold[0].copy() if job is not None else self._targets(self._q, self._grip)  # type: ignore[index, arg-type]
        self._last_call = time.monotonic()
        if apply:
            self.write_targets(data, targets)
        return targets

    # -- planning off the control tick ------------------------------------

    def _while_planning(self, job: _PlanJob, data: object, dt: float) -> np.ndarray | None:
        """Return this tick's targets while *job* plans; ``None`` once it is collected, and the tick runs as usual.

        The tick waits for the plan up to the rest of a control period since the last one returned
        (:meth:`_pace`), so a loop faster than real time slows to it while it plans.

        Returns:
            The held or braking targets, model units.
        """
        job.ticks += 1
        if not job.done.wait(self._pace(dt)):
            if job.cancelled or job.hold is None:
                return self._actuator_targets(data)  # the reset put the arm elsewhere
            return job.hold[min(job.ticks, len(job.hold) - 1)].copy()
        self._finish(job)
        return None

    def _pace(self, dt: float) -> float:
        """Return how long to wait for a plan this tick: what is left of *dt* since the last call returned.

        Returns:
            Seconds, at most *dt*.
        """
        if self._last_call is None:
            return 0.0
        return min(dt, max(0.0, dt - (time.monotonic() - self._last_call)))

    def _finish(self, job: _PlanJob) -> None:
        """Collect a finished *job*: discard it after a reset, else skip the braking ticks already output.

        What the planning thread raised is raised here, as if it had planned in this thread.
        """
        self._job = None
        if job.cancelled:
            self._reset_state()
            self._stuck_result = None
            return
        if job.error is not None:
            raise job.error
        played = min(job.ticks - 1, job.brake_ticks)
        plan = self._plan
        if played > 0 and plan is not None and plan.brake_ticks == job.brake_ticks:
            self._tick = played
            targets = plan.targets(played - 1)
            self._q, self._grip = targets[:-1], float(targets[-1])

    def _actuator_targets(self, data: object) -> np.ndarray:
        """Return every arm's actuator targets in model units, as :meth:`step` returns them.

        Returns:
            Eight values per arm.
        """
        targets = np.concatenate([self._ctrl_targets(data, arm) for arm in range(len(self.arms))])
        for arm, row in zip(self.arms, self._grip_rows, strict=True):
            targets[row] = arm.grip_target(float(targets[row]))
        return targets

    def _plan_then(self, data: object, dt: float, brake: np.ndarray | None, work: Callable[[object], None]) -> None:
        """Run *work* on *data*: plan, then start the plan (:meth:`_run`), after *brake*.

        Within :meth:`step` with background planning, *work* runs on a thread with a copy of
        *data*; meanwhile the arm brakes along *brake* and then holds. The braking's clearance from
        the arms holding still is checked first, here, since it runs before the plan is done.
        """
        if not self._deferring or getattr(_planning, "job", None) is not None:
            work(data)
            return
        braking = brake is not None and len(brake) > 0
        if braking:
            reason = self._brake_blocked(data, brake)  # type: ignore[arg-type]
            if reason is not None:
                self._stop_and_fail(data, dt, None, reason, freeze_at=self._braking_from)
                return
        rows = [self._braking_from, *brake] if braking else [self._q]  # type: ignore[misc]
        hold = np.stack([self._targets(q, self._grip) for q in rows])  # type: ignore[arg-type]
        self._dispatch(data, work, hold, len(rows) - 1)

    def _dispatch(
        self, data: object, work: Callable[[object], object], hold: np.ndarray | None, brake_ticks: int
    ) -> None:
        """Start *work* on its own thread with a copy of *data*; collect it if done within :data:`PLAN_WAIT_S`.

        A cancelled plan still on its way out finishes first; its thread has the scratch data, so this
        one gets its own.
        """
        import mujoco  # noqa: PLC0415

        previous = self._job  # cancelled, on its way out: the new thread waits for it
        if previous is not None:
            previous.cancelled = True
        if self._scratch is None or previous is not None:
            self._scratch = mujoco.MjData(self.model)
        scratch = self._scratch
        mujoco.mj_copyData(scratch, self.model, data)

        def run() -> object:
            if previous is not None:
                self._reset_state()  # what collecting the cancelled plan would have done
            return work(scratch)

        job = _PlanJob(run, hold, brake_ticks, previous)
        job.status = self.status()  # before it is the job in flight: a cancelled one reports the reset
        self._job = job
        job.start()
        if job.done.wait(PLAN_WAIT_S):
            self._finish(job)

    def _take_targets(self, data: object) -> None:
        """Start from the arms as they are: the working arm's joints, every other arm's targets."""
        # A scene reset puts the arm home: start from there, not from the last episode's targets.
        self._q = np.array(data.qpos[self.ik.qpos_adr])
        self._grip = self._ctrl_targets(data, self._active)[-1]
        self._hold = [None if i == self._active else self._ctrl_targets(data, i) for i in range(len(self.arms))]

    def _targets(self, q: np.ndarray, grip: float) -> np.ndarray:
        """Return every channel's target, model units: the working arm at *q* and *grip* (m), the others holding.

        Returns:
            Eight values per arm.
        """
        targets = np.concatenate([
            [*q, grip] if i == self._active else self._hold[i]  # type: ignore[list-item]
            for i in range(len(self.arms))
        ])
        for arm, row in zip(self.arms, self._grip_rows, strict=True):
            targets[row] = arm.grip_target(float(targets[row]))
        return targets

    def write_targets(self, data: object, targets: np.ndarray) -> None:
        """Write targets in model units (:meth:`step`'s) to the actuators."""
        data.ctrl[self._actuators] = targets * self._ctrl_per_unit
        for row, actuator, per_unit in self._followers:
            data.ctrl[actuator] = targets[row] * per_unit

    def stuck_start(self, data: object, dt: float, rng: np.random.Generator) -> StuckStart | None:
        """Plan the move to a pose a policy gets stuck in, for the episode about to start (after a reset).

        The pose comes from the attempt the demonstrator plans for this episode's instruction and
        layout: a tick of its carry, its descent into the bucket or its release, where the hand would
        hold the object. The hand gets there closed or almost (:data:`STUCK_GRIP`) and empty, by a
        smoothstep move in joint space of :data:`STUCK_MOVE_S`. The planned attempt passed every check
        (reach, joint limits and speed, clearance, and on the Duo the other arm's); the move is checked
        for the hand's clearance from the buckets, the other objects, the table and the other arm.
        With several arms, the planned arm moves and works the first attempt; the others hold.

        Returns:
            The move, or ``None`` when no instruction, no plan that passes every check, or no clear
            move was found; the demonstrator then starts as usual.
        """
        instruction = self.task.instruction
        if instruction is None:
            return None
        self._reset_state()
        self._take_targets(data)
        snapshot = SceneSnapshot.take(data)
        heights = self.active_arm.heights
        params = DemoParams.sample(rng, heights) if self.randomize else DemoParams.for_heights(heights)
        if len(self.arms) > 1:
            plan = self._plan_with_an_arm(snapshot, instruction, params, dt, rng)
        else:
            plan = self.plan_attempt(snapshot, self._q, self._start_state(), instruction, params, dt, rng, report=False)  # type: ignore[arg-type]
        ticks = (
            [] if plan is None or not plan.ok else [k for k, phase in enumerate(plan.phases) if phase in STUCK_PHASES]
        )
        move = self._stuck_move(snapshot, plan, ticks, dt, rng) if plan is not None and ticks else None
        self._reset_state()  # the episode starts from the stuck pose, at the next step
        if move is None:
            return None
        self._pinned_arm = self._active if len(self.arms) > 1 else None
        logger.info(
            "Demonstrator: a stuck start for the {}, {:.1f} s away", self.active_arm.label, len(move.targets) * dt
        )
        return move

    def begin_stuck_start(self, data: object, dt: float, rng: np.random.Generator) -> None:
        """Start :meth:`stuck_start`; with background planning on its own thread. :meth:`poll_stuck_start` returns it.

        The autopilot must not step meanwhile; a :meth:`reset` discards the move.
        """
        self._stuck_result = None
        if not self.background_planning:
            self._stuck_result = self.stuck_start(data, dt, rng)
            return

        def work(copy: object) -> None:
            self._stuck_result = self.stuck_start(copy, dt, rng)

        self._dispatch(data, work, None, 0)

    def poll_stuck_start(self, dt: float) -> tuple[bool, StuckStart | None]:
        """Return whether the stuck start of :meth:`begin_stuck_start` still plans, else its move (once).

        While it plans, the call waits up to the rest of a control period of *dt* (as :meth:`step` does).

        Returns:
            ``(True, None)`` while it plans, then ``(False, move)``; the move is ``None`` when there is none.
        """
        job = self._job
        if job is not None:
            if not job.done.wait(self._pace(dt)):
                self._last_call = time.monotonic()
                return True, None
            self._finish(job)
        self._last_call = time.monotonic()
        move, self._stuck_result = self._stuck_result, None
        return False, move

    def _stuck_move(
        self, snapshot: SceneSnapshot, plan: JointPlan, ticks: list[int], dt: float, rng: np.random.Generator
    ) -> StuckStart | None:
        """Return a clear smoothstep move from the current targets to a stuck pose of *plan*, if one is found.

        Returns:
            The move, or ``None`` after :data:`STUCK_TRIES` poses whose move is not clear.
        """
        planner, instruction = self.planner, self.task.instruction
        start, grip0 = np.asarray(self._q, dtype=np.float64), float(self._grip)
        for _ in range(STUCK_TRIES):
            goal = plan.q[int(rng.choice(ticks))]
            grip = float(rng.uniform(*STUCK_GRIP))
            count = max(2, round(float(rng.uniform(*STUCK_MOVE_S)) / dt))
            s = smoothstep(np.arange(1, count + 1) / count)
            q = start[None, :] + s[:, None] * (goal - start)[None, :]
            opening = grip0 + s * (grip - grip0)
            move = JointPlan(
                kind="home", dt=dt, q=q, grip=opening, phases=["return"] * count, cartesian=np.zeros((count, 5))
            )
            planner.load(snapshot)
            planner._check_clearance(move, instruction.object, None)  # noqa: SLF001  # type: ignore[union-attr]
            if move.problems:
                continue
            targets = np.stack(list(starmap(self._targets, zip(q, opening, strict=True))))
            return StuckStart(targets=targets, arm=self._active)
        return None

    def _ctrl_targets(self, data: object, arm: int) -> np.ndarray:
        """Return arm *arm*'s current targets from ``ctrl``: seven joints and the opening in metres.

        Returns:
            Eight values.
        """
        start, count = self._rows[arm]
        rows = slice(start, start + count + 1)
        targets = np.array(data.ctrl[self._actuators[rows]]) / self._ctrl_per_unit[rows]
        opening = self.arms[arm].grip_width(float(targets[count]))
        targets[count] = float(np.clip(opening, 0.0, self.arms[arm].grip_open))
        return targets

    def _switch_arm(self, arm: int) -> None:
        """Let arm *arm* work from its held targets; the one that worked holds its own."""
        hold = self._hold[arm]
        if arm == self._active or hold is None or self._q is None:  # only the working arm has no hold
            return
        self._hold[self._active] = np.array([*self._q, self._grip])
        self._hold[arm] = None
        self._active = arm
        count = self._rows[arm][1]
        self._q, self._grip = hold[:count].copy(), float(hold[count])
        self._q_prev = self._q.copy()
        self._braking_from = self._q.copy()

    def _start_episode(self, data: object) -> None:
        self._generation = self.task.reset_count
        seed = int(self._rng.integers(2**63))
        rng = np.random.default_rng(seed)
        heights = self.active_arm.heights
        params = DemoParams.sample(rng, heights) if self.randomize else DemoParams.for_heights(heights)
        self.stats.episodes += 1
        self._episode = _Episode(self.stats.episodes, self.task.instruction, rng, params, float(data.time))
        self._plan = None
        self.plans = []
        self._set_phase("settle" if self.task.instruction is not None else "idle", data)

    def _set_phase(self, phase: Phase, data: object) -> None:
        self._phase = phase
        self._since = float(data.time)
        if phase == "settle":
            self._still_since = None  # the arms must stand still anew before this attempt

    def _advance(self, data: object, dt: float) -> None:
        episode = self._episode
        now = float(data.time)
        if episode is None or episode.instruction is None or self._phase in {"idle", "stalled"}:
            return
        if self._phase == "settle":
            self._settle(data, dt, now)
            return
        plan = self._plan
        if plan is not None:
            if self._tick < len(plan):
                self._follow(data, plan, dt)
            elif self._arrived(data, plan, now):
                self._plan = None
                if (
                    episode.retry_pending
                    and episode.outcome == "running"
                    and not self.task.evaluate(self.model, data).success
                ):
                    episode.retry_pending = False
                    self._set_phase("settle", data)
                else:
                    episode.retry_pending = False
                    self._set_phase("failed" if episode.outcome == "failed" else "done", data)
            return
        if self._phase == "done" and episode.outcome == "running" and now - self._since >= SETTLE_CHECK_S:
            self._judge(data, dt)
        elif (
            self._phase == "failed"
            and self.reset_on_failure
            and not episode.reset_requested
            and now - self._since >= FAILURE_HOLD_S
        ):
            episode.reset_requested = self._reset_requested = True

    def _settle(self, data: object, dt: float, now: float) -> None:
        """Start the attempt once the pause is over and the object rests; a retry also needs it graspable."""
        episode = self._episode
        still = self._arms_still(data, now)
        if now - self._since >= episode.params.start_pause_s and self._resting(data) and still:  # type: ignore[union-attr]
            if episode.attempt == 0:  # type: ignore[union-attr]
                self._begin_attempt(data, dt)
            elif self._graspable(data):
                self._begin_attempt(data, dt, new_attempt=True)
            else:
                self._fail(data, f"{episode.reasons[-1]}, and it cannot be picked up where it lies", dt)  # type: ignore[union-attr]
        elif now - self._since > SETTLE_TIMEOUT_S and not still:
            # No way home either: it would be checked against an arm that is not where it will be.
            self._stop_and_fail(data, dt, None, "the arms do not come to rest", freeze_at=self._q)
        elif now - self._since > SETTLE_TIMEOUT_S:
            self._fail(data, "the object does not come to rest", dt)

    def _arms_still(self, data: object, now: float) -> bool:
        """Return whether every arm has stood still on its targets for :data:`STILL_S` (several arms).

        A plan is checked against the arms that hold still where they stand when it is planned. An arm
        still moving (toward a target a client sent before the autopilot took over, say) would stand
        elsewhere: so every arm's actuator targets must be the ones the demonstrator gives it (the
        working arm's, the holds), and every joint slower than :data:`STILL_SPEED`. A position servo
        with a fixed target that has come to rest stays there, so the snapshot holds for the plan.

        Returns:
            ``True`` with one arm, which has no other arm to keep clear of.
        """
        if len(self.arms) == 1:
            return True
        if self._q is None:
            return False
        for index, planner in enumerate(self.planners):
            start, count = self._rows[index]
            target = self._q if index == self._active else self._hold[index][:count]  # type: ignore[index]
            rows = slice(start, start + count)
            targets = np.array(data.ctrl[self._actuators[rows]]) / self._ctrl_per_unit[rows]
            moving = np.abs(np.array(data.qvel[planner.ik.dof_adr])).max() >= STILL_SPEED
            if moving or np.abs(targets - target).max() > TARGET_TOLERANCE:
                self._still_since = None
                return False
        if self._still_since is None:
            self._still_since = now
        return now - self._still_since >= STILL_S

    def _follow(self, data: object, plan: JointPlan, dt: float) -> None:
        """Output the plan's next targets, and check that the attempt still goes as planned."""
        episode = self._episode
        tick = self._tick
        if self._lagging(data, plan, tick):
            return
        targets = plan.targets(tick)
        self._q, self._grip = targets[:-1], float(targets[-1])
        self._phase = plan.phases[tick]
        self._tick += 1
        if plan.kind == "home" or episode is None or episode.instruction is None:
            return
        name = episode.instruction.object
        if self._phase in {"approach", "descend"} and self._planned_object is not None:
            body = self._object_body[name]
            moved = np.linalg.norm(data.xpos[body][:2] - self._planned_object[:2])
            axis = self.planner.grasp_axis_yaw(name, data.xmat[body].reshape(3, 3))
            # The hand closes the same way turned by half a turn.
            turned = abs(wrap_near(axis, self._planned_axis, np.pi) - self._planned_axis)
            if moved > REPLAN_SHIFT or turned > REPLAN_TURN:
                self._replan(data, dt, f"the {name} moved", attempt=True)
            return
        if plan.lift_check is not None and tick == plan.lift_check:
            self._lift_check_since = float(data.time)
        if self._lift_check_since is not None:
            # The arm lags its targets (the servos, a client's easing): judge the lift once the
            # hand itself is up, or after LIFT_CHECK_WAIT_S at the latest.
            up = float(self.ik.tcp(data)[2]) >= plan.cartesian[plan.lift_check or 0, 2] - 0.005
            if not up and float(data.time) - self._lift_check_since < LIFT_CHECK_WAIT_S:
                return
            self._lift_check_since = None
            if not self._holding(data, name, lifted=True):
                self._retry_or_fail(data, "the grasp did not lift the object", dt)
            return
        if plan.hold_until is not None and (plan.lift_check or 0) < tick < plan.hold_until:
            if not self._holding(data, name, lifted=False):
                self._retry_or_fail(data, "the object slipped out of the hand", dt)
                return
            if plan.carry_start is not None and tick >= plan.carry_start and self._bucket_moved(data, plan):
                self._replan(data, dt, f"the {episode.instruction.bucket} bucket moved", attempt=False)

    def _lagging(self, data: object, plan: JointPlan, tick: int) -> bool:
        """Stall when the arm stays far from the targets: in ``leader`` mode, nobody sends them back.

        Returns:
            Whether the demonstrator just stalled.
        """
        error = float(np.abs(np.array(data.qpos[self.ik.qpos_adr]) - plan.q[max(tick - 1, 0)]).max())
        now = float(data.time)
        if error <= STALL_ERROR:
            self._lag_since = None
            return False
        if self._lag_since is None:
            self._lag_since = now
        if now - self._lag_since < CATCH_UP_S:
            return False
        self._stall(error)
        return True

    def _stall(self, error: float) -> None:
        episode = self._episode
        if episode is not None:
            episode.outcome, episode.failure = "stalled", "the arm does not follow the targets"
        logger.warning("Demonstrator: the arm does not follow its targets (error {:.2f} rad); stopping", error)
        self._plan, self._plan_end, self._lag_since = None, None, None
        self._phase = "stalled"

    def _bucket_moved(self, data: object, plan: JointPlan) -> bool:
        if plan.bucket_pose is None:
            return False
        color = self._episode.instruction.bucket  # type: ignore[union-attr]
        body = self._bucket_body[color]
        rotation = data.xmat[body].reshape(3, 3)
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        position, planned_yaw = plan.bucket_pose
        turned = abs(wrap_near(yaw - planned_yaw, 0.0))
        return bool(np.linalg.norm(data.xpos[body][:2] - position[:2]) > REPLAN_SHIFT or turned > np.radians(5.0))

    def _holding(self, data: object, name: str, *, lifted: bool) -> bool:
        position = data.xpos[self._object_body[name]]
        near = float(np.linalg.norm(position - self.ik.tcp(data))) < HELD_DISTANCE
        return near and (not lifted or float(position[2]) > self._rest_z + LIFTED_DZ)

    def _arrived(self, data: object, plan: JointPlan, now: float) -> bool:
        """Return whether the arm reached the plan's last target; one that stays far away stalls the demonstrator.

        In ``leader`` mode a client sends the targets back; when none does, the arm never gets there.
        """
        if self._plan_end is None:
            self._plan_end = now
        error = float(np.abs(np.array(data.qpos[self.ik.qpos_adr]) - plan.q[-1]).max())
        speed = float(np.abs(np.array(data.qvel[self.ik.dof_adr])).max())
        waited = now - self._plan_end
        if error < 0.02 and speed < 0.05 and waited >= 0.1:  # noqa: PLR2004
            self._plan_end = None
            return True
        if (waited >= CATCH_UP_S and error > STALL_ERROR) or waited >= SETTLE_TIMEOUT_S:
            self._stall(error)
        return False

    def _judge(self, data: object, dt: float) -> None:
        """Back home after an attempt: did the object land in the bucket, and nothing else?"""
        episode = self._episode
        instruction = episode.instruction  # type: ignore[union-attr]
        state = self.task.evaluate(self.model, data)
        if state.success:
            episode.outcome = "success"  # type: ignore[union-attr]
            self.stats.successes += 1
            return
        others = [name for name, color in state.in_bucket.items() if color is not None and name != instruction.object]
        if others:
            self._fail(data, f"the {others[0]} ended up in a bucket", dt)
            return
        where = state.in_bucket[instruction.object]
        if where == instruction.bucket:
            return  # in place but still moving (or touched): judge again next tick
        reason = f"the object landed in the {where} bucket" if where else "the object landed outside the bucket"
        self._retry_or_fail(data, reason, dt)

    # -- attempts ---------------------------------------------------------

    def _start_state(self) -> np.ndarray:
        q = self._q if self._q is not None else self.ik.home
        tcp, _ = self.ik.fk(q)
        yaw = self.ik.continuous_yaw(q)
        if self.ik.plain:
            return np.array([*tcp, yaw, self._grip])
        return np.array([*tcp, yaw, self._grip, self.ik.tilt()])

    def _resting(self, data: object) -> bool:
        name = self._episode.instruction.object  # type: ignore[union-attr]
        return bool(self.task.evaluate(self.model, data).resting[name])

    def _graspable(self, data: object) -> bool:
        """Return whether the instructed object lies where an attempt can pick it up.

        Returns:
            ``True`` on the table, in reach, out of the buckets and with its long side level.
        """
        name = self._episode.instruction.object  # type: ignore[union-attr]
        body = self._object_body[name]
        position = data.xpos[body]
        rotation = data.xmat[body].reshape(3, 3)
        area = self.task.area
        retry_x, retry_y = RETRY_X, RETRY_Y
        if area is not DEFAULT_LAYOUT:  # the same margins about the robot's own object area
            retry_x = (area.object_x[0] - 0.06, area.object_x[1] + 0.04)
            retry_y = (area.object_y[0] - 0.02, area.object_y[1] + 0.02)
        return bool(
            retry_x[0] <= position[0] <= retry_x[1]
            and retry_y[0] <= position[1] <= retry_y[1]
            and position[2] < 0.05  # noqa: PLR2004
            and self.planner.shapes[name].grasp_axes(rotation) is not None
            and bucket_containing(self.model, data, position) is None
        )

    def _retry_or_fail(self, data: object, reason: str, dt: float) -> None:
        """After a failed attempt: let go, go home, and retry once the object rests; or fail the episode."""
        episode = self._episode
        if episode is None:
            return
        episode.reasons.append(reason)
        if episode.attempt >= self.max_attempts:
            self._fail(data, reason, dt)
            return
        logger.info("Demonstrator: {}; retrying", reason)
        self.stats.retries += 1
        if self.randomize:
            episode.params = DemoParams.sample(episode.rng, self.active_arm.heights)
        episode.retry_pending = True
        self._go_home(data, dt)

    def _fail(self, data: object, reason: str, dt: float) -> None:
        """Mark the episode failed, let go of anything held and go home; the reset follows."""
        episode = self._episode
        if episode is None:
            return
        if episode.outcome != "failed":
            self.stats.failures += 1
        episode.outcome, episode.failure = "failed", reason
        logger.info("Demonstrator: episode {} failed: {}", episode.serial, reason)
        self._go_home(data, dt)

    def _go_home(self, data: object, dt: float) -> None:
        """Brake, open the hand, rise and return home.

        The arm may be moving when an attempt is abandoned: the targets first slow to a stop at a
        constant deceleration over :data:`BRAKE_S`, so no joint jumps from speed to rest.
        """
        brake = self._brake(dt)
        self._plan_then(data, dt, brake, lambda live: self._go_home_after(live, dt, brake))

    def _go_home_after(self, data: object, dt: float, brake: np.ndarray) -> None:
        episode = self._episode
        self.planner.load(SceneSnapshot.take(data))

        def build(slow: dict[str, float]) -> tuple[MotionScript, float]:
            script = MotionScript(self._start_state(), slow)
            script.add("release", grip=self.ik.grip_open, duration=0.4)
            self.planner.add_return(script, episode.params)  # type: ignore[union-attr]
            return script, float(script.end[3])

        plan = self.planner.checked(
            build,
            self._q,
            dt,
            kind="home",
            target=episode.instruction.object,  # type: ignore[union-attr]
            bucket=episode.instruction.bucket,  # type: ignore[union-attr]
        )
        self._run(plan, data, brake)

    def _brake(self, dt: float) -> np.ndarray:
        """Return targets that slow the arm from its current target speed to a stop.

        The next plan is planned from where they stop (``self._q`` is the last of them until
        :meth:`_run` puts the braking in front of that plan).

        Returns:
            ``(ticks, 7)`` joint targets.
        """
        q = np.asarray(self._q, dtype=np.float64)
        velocity = (q - self._q_prev) / dt if self._q_prev is not None else np.zeros(len(q))
        t = np.arange(1, round(BRAKE_S / dt) + 1) * dt
        brake = q[None, :] + velocity[None, :] * (t - t**2 / (2.0 * BRAKE_S))[:, None]
        brake = np.clip(brake, self.ik.lower, self.ik.upper)
        self._braking_from = q.copy()
        self._q = brake[-1].copy()
        return brake

    def _replan(self, data: object, dt: float, reason: str, *, attempt: bool) -> None:
        """Plan again from here: the whole attempt (before the grasp) or the place (with the object held)."""
        episode = self._episode
        if episode is None:
            return
        if episode.replans >= MAX_REPLANS:
            self._fail(data, f"{reason} too often", dt)
            return
        episode.replans += 1
        self.stats.replans += 1
        logger.info("Demonstrator: {}; planning again", reason)
        brake = self._brake(dt)
        if attempt:
            self._begin_attempt(data, dt, new_attempt=False, brake=brake)
        else:
            self._begin_place(data, dt, brake=brake)

    def _begin_attempt(
        self, data: object, dt: float, *, new_attempt: bool = True, brake: np.ndarray | None = None
    ) -> None:
        """Plan an attempt from the current targets and start it."""
        episode = self._episode
        if episode is None or episode.instruction is None:
            return
        if new_attempt or episode.attempt == 0:
            episode.attempt += 1
            self.stats.attempts += 1
        self._plan_then(data, dt, brake, lambda live: self._plan_and_run_attempt(live, dt, brake))

    def _plan_and_run_attempt(self, data: object, dt: float, brake: np.ndarray | None) -> None:
        if self._q is None:
            return  # A reset discarded the targets before planning began.
        episode = self._episode
        snapshot = SceneSnapshot.take(data)
        if brake is None and len(self.arms) > 1:
            plan = self._plan_with_an_arm(snapshot, episode.instruction, episode.params, dt, episode.rng)
            if plan is None:
                instruction = episode.instruction
                self._fail(data, f"no arm reaches the {instruction.object} and the {instruction.bucket} bucket", dt)
                return
        else:
            plan = self.plan_attempt(
                snapshot, self._q, self._start_state(), episode.instruction, episode.params, dt, episode.rng
            )
        self.planner.load(snapshot)
        position, rotation = self.planner.object_pose(episode.instruction.object)
        self._rest_z = float(position[2])
        self._planned_object = position.copy()
        self._planned_axis = self.planner.grasp_axis_yaw(episode.instruction.object, rotation)
        self._run(plan, data, brake)

    def _plan_with_an_arm(
        self, snapshot: SceneSnapshot, instruction: Instruction, params: DemoParams, dt: float, rng: np.random.Generator
    ) -> JointPlan | None:
        """Plan an attempt with the arm that suits it, and let that arm work (several arms, at rest).

        Every arm plans, in the order of :meth:`_arm_preference`: the first whose plan passes every
        check works, else the best of the plans that may run (:meth:`_may_run`: within
        :data:`OUT_OF_REACH` of their path and clear of the other arm), however well a plan that may
        not run scores. The ranking only orders the arms:
        its probe does not try the other grasp yaw or the turn for the release, which a plan may need.

        Returns:
            The plan, for the arm that now works; ``None`` when no arm can do the attempt.
        """
        preference = {i: self._arm_preference(i, snapshot, instruction, params) for i in range(len(self.arms))}
        order = sorted(preference, key=lambda i: preference[i])
        episode = self._episode
        if self._pinned_arm is not None:
            if episode is None or episode.attempt <= 1:
                order = [self._pinned_arm]  # a stuck start's arm recovers on its own: it works the first attempt
            self._pinned_arm = None
        best: tuple[int, JointPlan] | None = None
        """The best plan that may run (:meth:`_may_run`), and its arm."""
        closest: JointPlan | None = None
        """The best of the plans that may not, for the log."""
        for arm in order:
            self._switch_arm(arm)
            plan = self.plan_attempt(snapshot, self._q, self._start_state(), instruction, params, dt, rng, report=False)  # type: ignore[arg-type]
            if plan.ok:
                logger.info("Demonstrator: the {} works this attempt", self.active_arm.label)
                return plan
            if self._may_run(plan) and (best is None or _severity(plan) < _severity(best[1])):
                best = (arm, plan)
            elif best is None and (closest is None or _severity(plan) < _severity(closest)):
                closest = plan
        if best is None:
            if closest is not None:
                logger.info("Demonstrator: no arm can do this attempt ({})", "; ".join(closest.problems))
            return None
        self._switch_arm(best[0])
        logger.info("Demonstrator: the {} works this attempt", self.active_arm.label)
        self._report_problems(best[1])
        return best[1]

    def _arm_preference(
        self, arm: int, snapshot: SceneSnapshot, instruction: Instruction, params: DemoParams
    ) -> tuple[bool, float]:
        """Rank arm *arm* for an attempt: whether it reaches the grasp and the bucket from home, and how far it goes.

        The probe keeps the object's grasp yaw over the bucket; an arm it misses may still plan the
        attempt with the other yaw or a turn for the release, so it ranks such an arm last.

        Returns:
            A sort key; lower is better.
        """
        planner = self.planners[arm]
        ik = planner.ik
        planner.load(snapshot)
        position, rotation = planner.object_pose(instruction.object)
        grasp = planner.grasp_point(instruction.object, position, rotation, params)
        bucket, _ = planner.bucket_pose(instruction.bucket)
        over = np.array([bucket[0], bucket[1], params.release_z])
        q_grasp, e_grasp, _ = ik.optimize(ik.home, grasp, planner.grasp_axis_yaw(instruction.object, rotation), 0)
        _, e_over, _ = ik.optimize(q_grasp, over, ik.continuous_yaw(q_grasp), 0)
        home, _ = ik.fk(ik.home)
        reaches = e_grasp <= IK_POS_TOL and e_over <= IK_POS_TOL
        distance = float(np.linalg.norm((grasp - home)[:2]) + np.linalg.norm((bucket - home)[:2]))
        return (not reaches, distance)

    def _begin_place(self, data: object, dt: float, brake: np.ndarray | None = None) -> None:
        """Plan the carry and the release again, with the object in the hand, and start it."""
        self._plan_then(data, dt, brake, lambda live: self._plan_and_run_place(live, dt, brake))

    def _plan_and_run_place(self, data: object, dt: float, brake: np.ndarray | None) -> None:
        if self._q is None:
            return
        episode = self._episode
        instruction = episode.instruction  # type: ignore[union-attr]
        self.planner.load(SceneSnapshot.take(data))
        # Plan from where braking stops, with the object where the hand will hold it then.
        self.planner.carry_held(instruction.object, data, self._q)
        start = self._start_state()
        position, _ = self.planner.object_pose(instruction.object)
        offset = (position - start[:3])[:2]
        plan = self.planner.checked(
            lambda slow: self.planner.place_script(start, instruction, episode.params, offset, slow),  # type: ignore[union-attr]
            self._q,
            dt,
            kind="place",
            target=instruction.object,
            bucket=instruction.bucket,
            held_from=0.0,
        )
        self._run(plan, data, brake)

    def plan_attempt(
        self,
        snapshot: SceneSnapshot,
        q: np.ndarray,
        start: np.ndarray,
        instruction: Instruction,
        params: DemoParams,
        dt: float,
        rng: np.random.Generator | None = None,
        *,
        report: bool = True,
    ) -> JointPlan:
        """Plan one attempt of the working arm: the better grasp yaw first, then the other, then safer variants.

        The two yaws are ranked by the joint-limit margin of their key postures (grasp, then
        release, solved from each other). When the margins are within 10 deg, ``params.yaw_choice``
        ranks them instead, so both yaws appear in the demonstrations.

        With *rng*, two fresh parameter draws come last: a path near the shoulder singularity
        (objects close in front of the base) often clears with other heights and speeds.

        Without *report*, a plan that fails a check is neither counted nor logged.

        Returns:
            The first plan that passes every check, else the one with the fewest problems.
        """
        planner = self.planner
        planner.load(snapshot)
        position, rotation = planner.object_pose(instruction.object)
        axis = planner.grasp_axis_yaw(instruction.object, rotation) + params.yaw_noise
        candidates = planner.yaw_candidates(axis, float(start[3]), position[:2])
        if len(candidates) == 2:  # noqa: PLR2004
            margins = [planner.key_margin(q, instruction, params, yaw) for yaw in candidates]
            if abs(margins[0] - margins[1]) < np.radians(10.0):
                candidates = candidates if params.yaw_choice < 0.5 else candidates[::-1]  # noqa: PLR2004
            elif margins[1] > margins[0]:
                candidates = candidates[::-1]
        safer, safest = self.active_arm.heights.safe
        variants = [
            params,
            replace(params, release_z=max(params.release_z, safer[0]), carry_z=max(params.carry_z, safer[1])),
            replace(
                params, release_z=safest[0], carry_z=safest[1], blend=0.0, place_offset=(0.0, -0.01), grasp_offset=0.0
            ),
        ]
        if rng is not None:
            variants += [DemoParams.sample(rng, self.active_arm.heights) for _ in range(2)]
        best: JointPlan | None = None
        eligible: JointPlan | None = None
        """Where :attr:`_gated`, the best plan that may run at all (:meth:`_may_run`)."""
        for variant in variants:
            for yaw in candidates:
                planner.load(snapshot)

                def build(
                    slow: dict[str, float], variant: DemoParams = variant, yaw: float = yaw
                ) -> tuple[MotionScript, float]:
                    return planner.attempt_script(start, instruction, variant, grasp_yaw=yaw, slow=slow)

                plan = planner.checked(
                    build, q, dt, kind="attempt", target=instruction.object, bucket=instruction.bucket
                )
                plan.yaw_grasp = yaw
                if plan.ok:
                    return plan
                if best is None or _severity(plan) < _severity(best):
                    best = plan
                if self._gated and self._may_run(plan) and (eligible is None or _severity(plan) < _severity(eligible)):
                    eligible = plan
        if eligible is not None:
            best = eligible  # a plan that would be refused must not hide one that may run
        if best is not None:
            best = planner.finalize_attempt(best, snapshot, instruction.object)
        if report and best is not None and not best.ok:
            self._report_problems(best)  # type: ignore[arg-type]
        return best  # type: ignore[return-value]

    @property
    def _gated(self) -> bool:
        """Whether :meth:`_run` refuses best-effort plans out of reach: with several arms, or a leaning one.

        :meth:`plan_attempt` then prefers a plan that may run (:meth:`_may_run`) to any it would refuse.
        One Franka runs its best-effort plans as before.
        """
        return len(self.arms) > 1 or self.active_arm.max_tilt > 0.0

    def _may_run(self, plan: JointPlan) -> bool:
        """Return whether a best-effort plan may run where :attr:`_gated`: near its path and clear of the other arm.

        Near is within :data:`OUT_OF_REACH`; clear is :data:`CLEARANCE` ``arm``.
        The SO-101 instead requires every check to pass.

        Returns:
            ``True`` for a plan that misses some check but neither of these.
        """
        if self.active_arm.hinged_gripper:
            return plan.ok
        return (
            not plan.unreached
            and plan.pos_error <= OUT_OF_REACH
            and plan.clearance.get("arm", np.inf) >= CLEARANCE["arm"]
        )

    def _too_close_to_an_arm(self, plan: JointPlan) -> bool:
        """Return whether *plan* brings the working arm closer than :data:`CLEARANCE` ``arm`` to an arm holding still.

        Every plan runs through :meth:`_run`, the re-planned approach and place and the way home
        included, so none moves the working arm into the other.
        """
        return len(self.arms) > 1 and plan.clearance.get("arm", np.inf) < CLEARANCE["arm"]

    def _stop_and_fail(
        self,
        data: object,
        dt: float,
        brake: np.ndarray | None,
        reason: str,
        *,
        freeze_at: np.ndarray | None = None,
    ) -> None:
        """Stop and hold; the episode fails and the scene resets after :data:`FAILURE_HOLD_S`.

        The arm stops where *brake* ends (checked clear of the other arm), else at once on *freeze_at*
        (the target before a braking that was not clear), else where its targets are. No other plan
        runs from here: one that goes home could come as close to the other arm.
        """
        episode = self._episode
        if brake is not None and len(brake):
            q = np.vstack([brake, brake[-1:]])
            self._q = self._braking_from  # this tick still outputs where the arm is now
        else:
            self._q = np.array(freeze_at if freeze_at is not None else self._q, dtype=np.float64)
            q = self._q[None, :].copy()
        ticks = len(q)
        state = self._start_state()
        stop = JointPlan(
            kind="home",
            dt=dt,
            q=q,
            grip=np.full(ticks, self._grip),
            phases=["failed"] * ticks,
            cartesian=np.repeat(state[None, :], ticks, axis=0),
            brake_ticks=len(brake) if brake is not None else 0,
        )
        if episode is not None:
            if episode.outcome != "failed":  # a failed episode on its way home keeps its reason
                self.stats.failures += 1
                episode.outcome, episode.failure = "failed", reason
            episode.reasons.append(reason)
        logger.warning("Demonstrator: {}; stopping, the scene resets next", reason)
        self._plan = stop
        self.plans.append(stop)
        self._tick = 0
        self._plan_end = None
        self._lag_since = None
        self._lift_check_since = None
        self._set_phase("failed", data)

    def _brake_blocked(self, data: object, brake: np.ndarray | None) -> str | None:
        """Return why *brake* must not run, with several arms: it would reach into an arm holding still.

        The arm then stops on the last target instead, which a checked plan (or the hold) put there.

        Returns:
            The reason, or ``None`` when the braking is clear (or there is none, or one arm).
        """
        if len(self.arms) == 1 or brake is None or not len(brake):
            return None
        clearance = self.planner.arm_clearance(brake, SceneSnapshot.take(data))
        if clearance >= CLEARANCE["arm"]:
            return None
        needed = CLEARANCE["arm"] * 1000
        return f"braking would come {clearance * 1000:.0f} mm from the other arm (at least {needed:.0f} mm)"

    def _report_problems(self, plan: JointPlan) -> None:
        self.stats.plan_problems += 1
        action = "refusing the best one" if self.active_arm.hinged_gripper else "running the best one"
        logger.warning("Demonstrator: no plan passed every check ({}); {}", "; ".join(plan.problems), action)

    def _run(self, plan: JointPlan, data: object, brake: np.ndarray | None = None) -> None:
        """Start *plan*, after *brake*; with several arms, every plan passes one gate here first.

        The braking and the plan must keep clear of the arms holding still, and an attempt or place
        plan must stay within :data:`OUT_OF_REACH` of its path; otherwise the arm stops
        (:meth:`_stop_and_fail`). One arm runs its plans as before: the FR3's best-effort plans included.
        """
        if self.active_arm.hinged_gripper and not plan.ok:
            self._stop_and_fail(data, plan.dt, brake, f"the SO-101 plan failed validation: {'; '.join(plan.problems)}")
            return
        if len(self.arms) > 1:
            needed = CLEARANCE["arm"] * 1000
            reason = self._brake_blocked(data, brake)
            if reason is not None:
                self._stop_and_fail(data, plan.dt, None, reason, freeze_at=self._braking_from)
                return
            if self._too_close_to_an_arm(plan):
                distance = plan.clearance["arm"] * 1000
                reason = (
                    f"the {plan.kind} plan would come {distance:.0f} mm from the other arm (at least {needed:.0f} mm)"
                )
                self._stop_and_fail(data, plan.dt, brake, reason)
                return
        if self._gated:
            # A plan out of reach would close on nothing or let go outside the bucket: several arms
            # and the leaning arms refuse it (the checked braking still stops the arm); one Franka
            # runs its best-effort plans as before.
            if plan.unreached:
                self._stop_and_fail(data, plan.dt, brake, f"no lean of the hand reaches the {plan.kind} plan's poses")
                return
            if plan.kind != "home" and plan.pos_error > OUT_OF_REACH:
                reason = (
                    f"the {plan.kind} plan misses its path by {plan.pos_error * 1000:.0f} mm "
                    f"(at most {OUT_OF_REACH * 1000:.0f} mm): out of reach"
                )
                self._stop_and_fail(data, plan.dt, brake, reason)
                return
        if brake is not None and len(brake):
            # Prefix the braking ticks; the plan's own ticks shift by as many.
            n = len(brake)
            plan.brake_ticks = n
            plan.q = np.vstack([brake, plan.q])
            plan.grip = np.concatenate([np.full(n, self._grip), plan.grip])
            plan.cartesian = np.vstack([np.repeat(plan.cartesian[:1], n, axis=0), plan.cartesian])
            plan.phases = [plan.phases[0]] * n + plan.phases
            for name in ("lift_check", "hold_until", "carry_start"):
                tick = getattr(plan, name)
                if tick is not None:
                    setattr(plan, name, tick + n)
            self._q = self._braking_from  # this tick still outputs where the arm is now
        self._plan = plan
        self.plans.append(plan)
        self._tick = 0
        self._plan_end = None
        self._lag_since = None
        self._lift_check_since = None
        self._set_phase(plan.phases[0], data)


__all__ = [
    "ACTUATORS",
    "FR3_DDDQ_MAX",
    "FR3_DDQ_MAX",
    "FR3_DQ_MAX",
    "HOME_Q",
    "BucketSortDemonstrator",
    "DemoParams",
    "FrankaIK",
    "JointPlan",
    "MotionScript",
    "Planner",
    "SceneSnapshot",
    "hand_rotation",
    "joint_smoothness",
    "min_jerk",
    "move_duration",
    "object_shape",
    "wrap_near",
]
