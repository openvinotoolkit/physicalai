# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One red or green cube, two persistent circles, and colour-matched placement."""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from physicalai_mujoco_plugin.spawn import place_freejoint

if TYPE_CHECKING:
    from collections.abc import Callable

COLORS = ("red", "green")
RGBA = {"red": (0.85, 0.08, 0.06, 1.0), "green": (0.08, 0.7, 0.15, 1.0)}
CUBE_HALF_SIZE = 0.015
TARGET_RADIUS = 0.045
FLOOR_TOLERANCE = 0.003
SETTLE_SPEED = 0.02
SETTLE_ANGULAR_SPEED = 0.1
HOME = (
    ("shoulder_pan", 0.0),
    ("shoulder_lift", -1.4),
    ("elbow_flex", 0.7),
    ("wrist_flex", 1.6),
    ("wrist_roll", 0.0),
    ("gripper", 0.5),
)


@dataclass(frozen=True)
class PlacementState:
    """Whether the released cube rests fully on its matching circle."""

    success: bool
    on_target: str | None


class MultiplePickPlaceTask:
    """Randomize the cube's colour and pose, and swap the two circle positions on reset."""

    def __init__(self, place_home: Callable[[object, object], None]) -> None:
        """Keep the scene's home-pose callback; no hardware or MuJoCo imports occur here."""
        self._place_home = place_home
        self.color = "red"
        self.reset_count = 0

    @property
    def instruction(self) -> str:
        """Instruction used as the recorded episode's task."""
        return f"Place the {self.color} cube on the {self.color} circle."

    def __call__(self, model: object, data: object, rng: np.random.Generator) -> None:
        """Lay out a seeded episode, with neither target hidden and the cube clear of both."""
        import mujoco  # noqa: PLC0415

        self._place_home(model, data)
        self.color = str(rng.choice(COLORS))
        model.geom_rgba[model.geom("cube").id] = RGBA[self.color]
        # Fixed, separated slots keep both targets reachable; their colours do not identify a side.
        for color, side in zip(COLORS, rng.permutation((-1.0, 1.0)), strict=True):
            model.body_pos[model.body(f"target_{color}").id] = (0.24, side * 0.105, 0.001)
        place_freejoint(
            model,
            data,
            "block1:joint",
            (float(rng.uniform(0.21, 0.28)), float(rng.uniform(-0.025, 0.025))),
            rng,
            z=CUBE_HALF_SIZE + 0.002,
        )
        self.reset_count += 1
        mujoco.mj_forward(model, data)

    def evaluate(self, model: object, data: object) -> PlacementState:
        """Require every cube corner inside the circle, floor height, rest, and no robot contact.

        Returns:
            The matching success flag and the circle the cube rests on, if either.
        """
        cube = model.body("block1").id
        pos = data.xpos[cube]
        rotation = data.xmat[cube].reshape(3, 3)
        corners = (
            np.array([
                (x, y, z)
                for x in (-CUBE_HALF_SIZE, CUBE_HALF_SIZE)
                for y in (-CUBE_HALF_SIZE, CUBE_HALF_SIZE)
                for z in (-CUBE_HALF_SIZE, CUBE_HALF_SIZE)
            ])
            @ rotation.T
            + pos
        )
        joint = model.joint("block1:joint").id
        dof = int(model.jnt_dofadr[joint])
        resting = (
            abs(float(corners[:, 2].min())) < FLOOR_TOLERANCE
            and float(corners[:, 2].max()) < 2 * CUBE_HALF_SIZE + 0.004
            and np.linalg.norm(data.qvel[dof : dof + 3]) < SETTLE_SPEED
            and np.linalg.norm(data.qvel[dof + 3 : dof + 6]) < SETTLE_ANGULAR_SPEED
        )
        # Only the floor (world body) may touch a released cube.
        for contact in data.contact:
            bodies = (int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2]))
            if cube in bodies and any(body not in {0, cube} for body in bodies):
                resting = False
        on_target = None
        if resting:
            for color in COLORS:
                centre = data.xpos[model.body(f"target_{color}").id, :2]
                if np.all(np.linalg.norm(corners[:, :2] - centre, axis=1) <= TARGET_RADIUS):
                    on_target = color
        return PlacementState(on_target == self.color, on_target)


class MultiplePickPlaceEpisode:
    """Report colour matching and reset after a dwell, except while Studio owns the episode."""

    def __init__(
        self,
        task: MultiplePickPlaceTask,
        reset_scene: Callable[[], None],
        *,
        success_dwell_s: float = 5.0,
        active: bool = True,
    ) -> None:
        """Watch the task and use the owner's normal reset path for the next episode."""
        self.task = task
        self._reset_scene = reset_scene
        self._dwell_s = success_dwell_s
        self._active = active
        self._suspended = False
        self._since: float | None = None
        self._countdown: float | None = None
        self._count = 0
        self._state = PlacementState(success=False, on_target=None)

    @property
    def active(self) -> bool:
        """Whether successful placements trigger a reset."""
        return self._active

    @property
    def dwell_s(self) -> float:
        """Seconds a placement must remain successful before reset."""
        return self._dwell_s

    def set_active(self, active: bool) -> None:  # noqa: FBT001
        """Enable or disable resets and clear the countdown."""
        self._active = active
        self.notify_manual_reset()

    def set_dwell(self, dwell_s: float) -> None:
        """Change the success dwell."""
        self._dwell_s = dwell_s

    def notify_manual_reset(self) -> None:
        """Clear stale success and countdown after a reset."""
        self._since = self._countdown = None
        self._state = PlacementState(success=False, on_target=None)

    def suspend_resets(self, suspended: bool) -> None:  # noqa: FBT001
        """Leave episode ownership to automatic recording without changing the user's settings."""
        if suspended != self._suspended:
            self.notify_manual_reset()
        self._suspended = suspended

    def status(self) -> dict[str, object]:
        """Return the episode's instruction, colour and placement for the viewer and HTTP."""
        return {
            "enabled": True,
            "kind": "multiple_pick_place",
            "active": self._active,
            "phase": "success_hold" if self._since is not None else "idle",
            "episode_count": self._count,
            "success_dwell_s": self._dwell_s,
            "countdown_s": self._countdown,
            "instruction": {"text": self.task.instruction},
            "color": self.task.color,
            "success": self._state.success,
            "on_target": self._state.on_target,
        }

    def update(self, model: object, data: object) -> None:
        """Evaluate placement each tick and reset only after uninterrupted success."""
        self._state = self.task.evaluate(model, data)
        if not self._active or self._suspended:
            return
        if not self._state.success:
            self._since = self._countdown = None
            return
        now = float(data.time)
        if self._since is None:
            self._since = now
            self._countdown = self._dwell_s
            return  # Keep the first successful frame, even with a zero dwell after Studio ends.
        self._countdown = max(0.0, self._dwell_s - (now - self._since))
        if self._countdown <= 0.0:
            self._reset_scene()
            self._count += 1
            self.notify_manual_reset()
