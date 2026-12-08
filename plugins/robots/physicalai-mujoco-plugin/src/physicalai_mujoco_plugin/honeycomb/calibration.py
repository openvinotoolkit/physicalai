# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Real-to-sim calibration of the honeycomb twin, kept in versioned YAML files rather than in the scene.

A calibration file holds what was measured or fitted on the real setup: the board's pose, both
cameras, the blocks' size, mass and friction, and the offset between the real arm's joint readings
and the model's. :meth:`Calibration.apply` writes it into a compiled scene, so a new calibration
needs no scene edit; episodes record the file's version and digest. Every value says where it came
from (``source``); ``provisional`` ones were estimated, not measured.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from physicalai_mujoco_plugin.honeycomb import BLOCKS

CALIBRATION_DIR = Path(__file__).parent / "calibration"
DEFAULT_CALIBRATION = CALIBRATION_DIR / "v1.yaml"


@dataclass(frozen=True)
class CameraCalibration:
    """A camera's pose in its parent frame and its vertical field of view."""

    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    """``w, x, y, z``."""
    fovy: float
    """Degrees."""
    width: int = 640
    height: int = 480


@dataclass(frozen=True)
class Calibration:
    """One calibration of the twin; see ``calibration/v1.yaml`` for every field's provenance."""

    version: str
    board_xy: tuple[float, float]
    board_yaw_deg: float
    overview: CameraCalibration
    """The overview camera rig's pose in the world."""
    wrist: CameraCalibration
    """The wrist camera's pose in ``link6``."""
    block_size_mm: tuple[float, float, float]
    """Long side, short side, height."""
    block_mass: float
    block_friction: tuple[float, float, float]
    """Sliding, torsional, rolling."""
    joint_offsets_deg: tuple[float, ...] = (0.0,) * 7
    """Real reading minus the model's, per channel (six arm joints, then the gripper)."""
    sources: dict[str, str] = field(default_factory=dict)
    """Where each value came from."""

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CALIBRATION) -> Calibration:
        """Read a calibration file.

        Returns:
            The calibration.

        Raises:
            ValueError: If a field is missing or has the wrong length.
        """
        import yaml  # noqa: PLC0415

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        try:
            calibration = cls(
                version=str(raw["version"]),
                board_xy=_floats(raw["board"]["xy"], 2),
                board_yaw_deg=float(raw["board"]["yaw_deg"]),
                overview=_camera(raw["cameras"]["overview"]),
                wrist=_camera(raw["cameras"]["wrist"]),
                block_size_mm=_floats(raw["block"]["size_mm"], 3),
                block_mass=float(raw["block"]["mass_kg"]),
                block_friction=_floats(raw["block"]["friction"], 3),
                joint_offsets_deg=_floats(raw.get("joint_offsets_deg", [0.0] * 7), 7),
                sources={str(k): str(v) for k, v in (raw.get("sources") or {}).items()},
            )
        except (KeyError, TypeError) as error:
            msg = f"{path}: incomplete calibration ({error})"
            raise ValueError(msg) from error
        return calibration

    def digest(self) -> str:
        """Return a short hash of the values (not the sources), recorded with every episode."""
        values = asdict(self)
        values.pop("sources")
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]

    def apply(self, model: object) -> None:
        """Write the calibration into a compiled honeycomb scene."""
        board = model.body("honeycomb")
        board.pos[:2] = self.board_xy
        board.quat[:] = _yaw_quat(np.radians(self.board_yaw_deg))
        rig = model.body("overview_camera_rig")
        rig.pos[:] = self.overview.pos
        rig.quat[:] = _unit(self.overview.quat)
        model.camera("overview").fovy[0] = self.overview.fovy
        wrist = model.camera("wrist")
        wrist.pos[:] = self.wrist.pos
        wrist.quat[:] = _unit(self.wrist.quat)
        wrist.fovy[0] = self.wrist.fovy
        half = np.asarray(self.block_size_mm) / 2000.0
        for block in BLOCKS:
            body = model.body(block)
            geom = int(body.geomadr[0])
            model.geom_size[geom] = half
            model.geom_rbound[geom] = float(np.linalg.norm(half))
            model.geom_aabb[geom] = [0.0, 0.0, 0.0, *half]
            model.geom_friction[geom] = self.block_friction
            body.mass[0] = self.block_mass
            x, y, z = 2 * half
            body.inertia[:] = self.block_mass / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])


def _camera(raw: dict[str, object]) -> CameraCalibration:
    return CameraCalibration(
        pos=_floats(raw["pos"], 3),
        quat=_floats(raw["quat"], 4),
        fovy=float(raw["fovy_deg"]),
        width=int(raw.get("width", 640)),
        height=int(raw.get("height", 480)),
    )


def _floats(values: object, count: int) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)  # type: ignore[union-attr]
    if len(out) != count:
        msg = f"expected {count} values, got {len(out)}"
        raise ValueError(msg)
    return out


def _unit(quat: tuple[float, ...]) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    return q / np.linalg.norm(q)


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
