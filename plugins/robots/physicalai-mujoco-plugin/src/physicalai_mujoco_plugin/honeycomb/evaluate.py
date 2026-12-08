# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Judge a honeycomb_two_blocks episode from the simulation alone, independently of the expert.

:class:`EpisodeMonitor` watches every physics step (block poses, contact forces) and
:meth:`EpisodeMonitor.finish` applies the task's success criteria:

- both initially occupied outer slots are empty and both blocks rest inside the centre slot;
- the blocks left their slots in the instruction's order;
- no block fell anywhere but the centre slot;
- the first block stayed where it was put while the second was placed;
- the robot did not press on the board, the table or itself beyond a force limit;
- the blocks are at rest at the end, and the arm is back at its terminal pose.

Every failed criterion is reported under its category, so several can be reported at once.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from physicalai_mujoco_plugin.honeycomb import (
    BLOCKS,
    CENTRE_SLOT,
    FAILURE_CATEGORIES,
    KEY_FLOOR_Z,
    SLOT_SITES,
    SLOTS,
    slot_of,
)
from physicalai_mujoco_plugin.honeycomb.kinematics import ARM_JOINTS, body_geoms, robot_geoms

if TYPE_CHECKING:
    from collections.abc import Sequence

LIFT_HEIGHT = 0.02
"""A block counts as picked once its underside is this far above the table."""
CENTRE_RADIUS = 0.034
"""Horizontal reach of the centre slot's pocket (the key base's inner apothem is 35 mm)."""
REST_SPEED = 0.01
"""Largest block speed (m/s) that counts as at rest."""
FORCE_LIMIT = 15.0
"""Largest normal force (N) the robot may press on the board, the table or itself."""
DISTURBANCE_LIMIT = 0.008
"""Largest drift of the first placed block while the second is placed."""
TERMINAL_TOLERANCE_DEG = 5.0


@dataclass
class EpisodeOutcome:
    """What happened in one episode; :meth:`as_dict` is JSON-ready."""

    success: bool
    failures: list[str]
    details: dict[str, str] = field(default_factory=dict)
    initial_slots: dict[str, str] = field(default_factory=dict)
    """Each block's starting slot."""
    pick_order: list[str] = field(default_factory=list)
    """Slots in the order their blocks left them."""
    grasped: list[bool] = field(default_factory=list)
    """Whether the first and the second pick lifted its block."""
    placed: list[bool] = field(default_factory=list)
    """Whether the first and the second block rest in the centre slot at the end."""
    max_contact_force: float = 0.0
    contact_steps: int = 0
    """Physics steps with the robot pressing above :data:`FORCE_LIMIT`."""
    first_block_drift: float = 0.0
    terminal_error_deg: float = 0.0

    def as_dict(self) -> dict[str, object]:
        """Return the outcome as plain types."""
        return asdict(self)


class EpisodeMonitor:
    """Watch an episode step by step and judge it at the end."""

    def __init__(self, model: object, data: object, expected: Sequence[str]) -> None:
        """Record where the blocks start; *expected* are the configuration's slots in pick order."""
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model = model
        self.expected = tuple(expected)
        self._robot_geoms = robot_geoms(model)
        self._block_geoms = frozenset().union(*(body_geoms(model, block) for block in BLOCKS))
        self._fingers = {
            g
            for g in self._robot_geoms
            if model.body(int(model.geom_bodyid[g])).name in {"gripper_left", "gripper_right"}
        }
        self._half = {block: float(model.geom_size[model.body(block).geomadr[0]][2]) for block in BLOCKS}
        self.initial = {block: slot_of(data, data.body(block).xpos) for block in BLOCKS}
        self._order: list[str] = []
        self._dropped: list[str] = []
        self._first_rest: np.ndarray | None = None
        self._drift = 0.0
        self._max_force = 0.0
        self._pressing = 0
        self._force = np.zeros(6)

    def update(self, data: object) -> None:
        """Take one physics step into account."""
        for block in BLOCKS:
            pos = data.body(block).xpos
            bottom = pos[2] - self._half[block]
            if block not in self._order and bottom > LIFT_HEIGHT:
                self._order.append(block)
            # Picked, then back on the table outside the centre slot: dropped.
            if (
                block in self._order
                and block not in self._dropped
                and bottom < 0.002
                and not self._in_centre(data, pos)
            ):  # noqa: PLR2004
                self._dropped.append(block)
        if len(self._order) == 2 and self._first_rest is None:  # noqa: PLR2004 - the second pick began
            self._first_rest = data.body(self._order[0]).xpos.copy()
        if self._first_rest is not None:
            drift = float(np.linalg.norm(data.body(self._order[0]).xpos - self._first_rest))
            self._drift = max(self._drift, drift)
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            robot1, robot2 = g1 in self._robot_geoms, g2 in self._robot_geoms
            if not (robot1 or robot2) or g1 in self._block_geoms or g2 in self._block_geoms:
                continue
            if robot1 and robot2 and {g1, g2} <= self._fingers:
                continue
            self._mujoco.mj_contactForce(self.model, data, i, self._force)
            force = abs(float(self._force[0]))
            self._max_force = max(self._max_force, force)
            if force > FORCE_LIMIT:
                self._pressing += 1

    def finish(
        self, data: object, terminal_deg: Sequence[float], expert_failure: tuple[str, str] | None
    ) -> EpisodeOutcome:
        """Judge the episode as it stands now.

        Args:
            data: The final state, blocks given time to settle.
            terminal_deg: The arm's terminal pose in degrees, joint order.
            expert_failure: The expert's own ``(category, detail)``, if it gave up.

        Returns:
            The outcome.
        """
        failures: dict[str, str] = {}
        if expert_failure is not None:
            failures[expert_failure[0]] = expert_failure[1]
        order = [self.initial[block] or "?" for block in self._order]
        if self._order and order[0] != self.expected[0]:
            failures.setdefault("wrong_target", f"picked {order[0]} first, expected {self.expected[0]}")
        grasped = [len(self._order) > k for k in range(2)]
        placed = []
        for k, block in enumerate(self._first_two()):
            pos = data.body(block).xpos
            ok = block is not None and self._in_centre(data, pos) and pos[2] - self._half[block] > KEY_FLOOR_Z - 0.002
            placed.append(bool(ok))
            if grasped[k] and not ok:
                category = ("first_placement_failure", "second_placement_failure")[k]
                failures.setdefault(category, f"{block} ended at {np.round(pos * 1000)} mm")
        for block, slot in self.initial.items():
            pos = data.body(block).xpos
            resting = pos[2] - self._half[block] < 0.005  # noqa: PLR2004 - on the table, not held above
            if slot is None or not resting or np.hypot(*(pos[:2] - data.site(SLOT_SITES[slot]).xpos[:2])) >= 0.03:  # noqa: PLR2004
                continue
            category = "dropped_object" if block in self._order else "grasp_failure"
            failures.setdefault(category, f"slot {slot} is not empty")
        if self._dropped:
            failures.setdefault("dropped_object", f"{', '.join(self._dropped)} fell outside the centre slot")
        if self._drift > DISTURBANCE_LIMIT:
            failures.setdefault("first_placement_failure", f"the first block moved {self._drift * 1000:.0f} mm")
        if self._pressing:
            failures.setdefault("collision", f"the robot pressed {self._max_force:.0f} N on the scene")
        speeds = [float(np.linalg.norm(data.body(block).cvel[3:])) for block in BLOCKS]
        if max(speeds) > REST_SPEED:
            failures.setdefault("unstable_blocks", f"a block still moves at {max(speeds) * 1000:.0f} mm/s")
        joints = np.degrees([float(data.joint(name).qpos[0]) for name in ARM_JOINTS])
        terminal_error = float(np.max(np.abs(joints - np.asarray(terminal_deg))))
        if terminal_error > TERMINAL_TOLERANCE_DEG:
            failures.setdefault("terminal_pose", f"the arm stopped {terminal_error:.0f} deg from its terminal pose")
        return EpisodeOutcome(
            success=not failures,
            failures=sorted(failures, key=_rank),
            details=failures,
            initial_slots={block: slot or "?" for block, slot in self.initial.items()},
            pick_order=order,
            grasped=grasped,
            placed=placed,
            max_contact_force=self._max_force,
            contact_steps=self._pressing,
            first_block_drift=self._drift,
            terminal_error_deg=terminal_error,
        )

    def _first_two(self) -> list[str]:
        """The blocks in pick order, the unpicked ones last in slot priority."""
        rest = sorted(
            (b for b in BLOCKS if b not in self._order), key=lambda b: SLOTS.index(self.initial[b] or SLOTS[-1])
        )
        return [*self._order, *rest][:2]

    @staticmethod
    def _in_centre(data: object, pos: np.ndarray) -> bool:
        return float(np.hypot(*(pos[:2] - data.site(CENTRE_SLOT).xpos[:2]))) < CENTRE_RADIUS


def _rank(category: str) -> int:
    return FAILURE_CATEGORIES.index(category) if category in FAILURE_CATEGORIES else len(FAILURE_CATEGORIES)
