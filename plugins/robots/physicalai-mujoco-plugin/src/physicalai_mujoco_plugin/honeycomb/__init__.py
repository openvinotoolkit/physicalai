# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""honeycomb_two_blocks: two wooden blocks in a HiveBoard honeycomb, to be put on the key base in its centre.

The real task (``eugene123tw/rebot-b601rs-honeycomb-two-blocks``) puts two blocks in two of the
four outer slots and asks for them in a fixed order: the leftmost first, the uppermost when tied.
Slots are labelled as the overview camera sees them::

    A       C
        E
    B       D

"Left" and "up" are as seen from behind the robot, looking down at the board: the robot's +y is
left and +x (away from the base) is up. Every two-pick episode of the real dataset follows that
reading, so the order is by y (largest first), then by x (largest first): A, B, C, D.

Submodules: :mod:`.expert` (scripted demonstrator), :mod:`.evaluate` (success and failure
categories), :mod:`.randomise` (domain randomisation), :mod:`.calibration` (real-to-sim
parameters) and :mod:`.generate` (headless episode generation).
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

INSTRUCTION = (
    "Pick up both wooden blocks from the outer slots, starting with the leftmost block, and place them into "
    "the centre slot. If the blocks are equally far left, pick the uppermost block first."
)
"""The real dataset's single task, word for word."""

BLOCKS = ("block_a", "block_b")
"""The blocks' bodies; each has a free joint ``<name>:joint``."""
SLOTS = ("A", "B", "C", "D")
"""The outer slots in pick priority."""
SLOT_SITES = {slot: f"slot_{slot.lower()}" for slot in SLOTS}
"""Site at each outer slot's centre, on the table."""
CENTRE_SLOT = "slot_e"
PLACE_SITES = ("place_1", "place_2")
"""Where the first and second block go, on the key base floor."""

CONFIGURATIONS = tuple(f"{first}+{second}" for first, second in combinations(SLOTS, 2))
"""Every initial configuration: two occupied outer slots, in pick order (``"A+B"`` ... ``"C+D"``)."""
DEFAULT_HELD_OUT = ("A+C",)
"""Configurations kept out of training: every skill they need is shown by the others."""

BLOCK_OFFSET = 0.010
"""Largest distance of a block from its slot's centre, in metres: a block (17 mm half-diagonal) turned any
way stays clear of the slot's 33 mm-apothem lip."""
BLOCK_YAW_JITTER_DEG = 20.0
"""Largest turn of a block away from lying square to the board; the real wrist roll at a grasp spans +-20 deg."""
KEY_FLOOR_Z = 0.010
"""Height of the key base's floor above the table, where placed blocks rest."""
SUCCESS_RADIUS = 0.030
"""Largest horizontal distance of a placed block from the centre slot's centre."""

FAILURE_CATEGORIES = (
    "ik_failure",
    "planning_failure",
    "wrong_target",
    "grasp_failure",
    "extraction_failure",
    "collision",
    "dropped_object",
    "first_placement_failure",
    "second_placement_failure",
    "unstable_blocks",
    "terminal_pose",
    "timeout",
)
"""Why an episode fails; the expert and the evaluator report them independently."""


def parse_configuration(name: str) -> tuple[str, str]:
    """Return the two occupied slots of a configuration such as ``"C+A"``, in pick order.

    Returns:
        The slots, highest priority first.

    Raises:
        ValueError: If *name* does not name two different outer slots.
    """
    slots = tuple(part.strip().upper() for part in name.split("+"))
    if len(slots) != 2 or len(set(slots)) != 2 or not set(slots) <= set(SLOTS):  # noqa: PLR2004
        msg = f"A configuration names two different slots of {SLOTS}, like 'A+B'; got {name!r}"
        raise ValueError(msg)
    first, second = sorted(slots, key=SLOTS.index)
    return first, second


def training_configurations(held_out: Iterable[str] = DEFAULT_HELD_OUT) -> tuple[str, ...]:
    """Return the configurations left for training once *held_out* is removed.

    Returns:
        The configurations, in :data:`CONFIGURATIONS` order.
    """
    excluded = {"+".join(parse_configuration(name)) for name in held_out}
    return tuple(name for name in CONFIGURATIONS if name not in excluded)


def pick_order(cells_xy: np.ndarray) -> np.ndarray:
    """Return the blocks' indices in the instruction's order: leftmost (largest y) first, then uppermost (largest x).

    Slots one pitch apart along y differ by 0.15 m, so blocks closer than 1 cm in y count as tied.

    Returns:
        Indices into *cells_xy*.
    """
    return np.array(sorted(range(len(cells_xy)), key=lambda i: (-round(cells_xy[i][1] / 0.01), -cells_xy[i][0])))


def board_yaw(data: object) -> float:
    """Return the board's yaw in the world, in radians."""
    xmat = data.body("honeycomb").xmat.reshape(3, 3)
    return float(np.arctan2(xmat[1, 0], xmat[0, 0]))


def place_blocks(
    model: object,
    data: object,
    rng: np.random.Generator,
    slots: tuple[str, str],
    *,
    max_offset: float = BLOCK_OFFSET,
    yaw_jitter_deg: float = BLOCK_YAW_JITTER_DEG,
) -> None:
    """Put the blocks at rest in *slots*, each shifted up to *max_offset* and lying square to the board or across it.

    ``block_a`` goes to the first slot. Needs up-to-date kinematics for the slot sites.
    """
    import mujoco  # noqa: PLC0415

    base_yaw = board_yaw(data)
    for block, slot in zip(BLOCKS, slots, strict=True):
        centre = data.site(SLOT_SITES[slot]).xpos
        radius, angle = max_offset * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        yaw = base_yaw + rng.integers(2) * np.pi / 2 + np.radians(rng.uniform(-yaw_jitter_deg, yaw_jitter_deg))
        half = float(model.geom_size[model.body(block).geomadr[0]][2])
        joint = model.joint(f"{block}:joint")
        adr, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        data.qpos[adr : adr + 3] = [centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle), half + 1e-4]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(model, data)


def honeycomb_reset(
    place_home: Callable[[object, object], None],
) -> Callable[[object, object, np.random.Generator], None]:
    """Build the reset: the arm at home, the blocks in a random one of the six configurations.

    Returns:
        A reset callback for the scene.
    """

    def reset(model: object, data: object, rng: np.random.Generator) -> None:
        import mujoco  # noqa: PLC0415

        place_home(model, data)
        mujoco.mj_kinematics(model, data)
        place_blocks(model, data, rng, parse_configuration(CONFIGURATIONS[rng.integers(len(CONFIGURATIONS))]))

    return reset


def slot_of(data: object, position: np.ndarray, radius: float = 0.03) -> str | None:
    """Return the outer slot whose centre is within *radius* of *position* horizontally, if any."""
    for slot, site in SLOT_SITES.items():
        if np.hypot(*(position[:2] - data.site(site).xpos[:2])) <= radius:
            return slot
    return None


def blocks_placed(data: object) -> bool:
    """Return whether both blocks rest on the key base, within :data:`SUCCESS_RADIUS` of the centre slot."""
    centre = data.site(CENTRE_SLOT).xpos
    for block in BLOCKS:
        pos = data.body(block).xpos
        if np.hypot(*(pos[:2] - centre[:2])) > SUCCESS_RADIUS or pos[2] < KEY_FLOOR_Z:
            return False
    return True
