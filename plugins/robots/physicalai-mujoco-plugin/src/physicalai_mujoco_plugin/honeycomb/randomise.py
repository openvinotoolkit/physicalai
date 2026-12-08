# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Domain randomisation for the honeycomb twin: per-episode variations of objects, robot, visuals and motion.

A :class:`Randomisation` holds the ranges; :meth:`Randomisation.sample` draws one episode's
concrete values (a JSON-ready dict, stored with the episode); :func:`apply_variation` writes them
into the model from its nominal state; :func:`expert_config` turns the motion part into an
:class:`~.expert.ExpertConfig`. The pick order never varies: only how the task is carried out.

Two presets: ``nominal`` varies only where the blocks lie in their slots (the calibrated twin), and
``default`` adds every other variation. The ranges are provisional, set from the real dataset where
it shows them (wrist roll at grasps, start pose spread, joint speeds) and from typical values
otherwise; narrow or widen them in a YAML file as real measurements come in.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from physicalai_mujoco_plugin.honeycomb import BLOCK_OFFSET, BLOCK_YAW_JITTER_DEG
from physicalai_mujoco_plugin.honeycomb.expert import ExpertConfig
from physicalai_mujoco_plugin.honeycomb.kinematics import ARM_JOINTS, FINGER_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping

Interval = tuple[float, float]

SCENE_MATERIALS = ("board", "cloth", "osb", "wood")
"""Materials whose colour varies: the board, the cloth, the table and the blocks."""


@dataclass
class ObjectRandomisation:
    """Where the blocks lie and what they are like."""

    max_offset: float = BLOCK_OFFSET
    """Largest shift of a block from its slot's centre (m)."""
    yaw_jitter_deg: float = BLOCK_YAW_JITTER_DEG
    mass_scale: Interval = (0.8, 1.2)
    friction_scale: Interval = (0.75, 1.25)


@dataclass
class RobotRandomisation:
    """How the arm starts and responds."""

    initial_joint_noise_deg: float = 1.5
    """Spread of the start pose around the folded rest; the real episodes start within ~1.3 deg."""
    damping_scale: Interval = (0.7, 1.4)
    friction_scale: Interval = (0.7, 1.3)
    kp_scale: Interval = (0.85, 1.15)
    """Servo stiffness, which sets how far the arm lags its target."""
    gripper_kp_scale: Interval = (0.6, 1.2)
    """Gripper stiffness, which sets its squeeze for a given command."""
    latency_s: Interval = (0.0, 0.03)
    """Delay between a target and the servos acting on it."""
    action_noise_deg: float = 0.3
    """Noise on the targets the servos get (not on the recorded action): tracking error."""
    state_noise_deg: float = 0.0
    """Noise on the recorded joint state; the real encoders are precise, so none by default."""


@dataclass
class VisualRandomisation:
    """What the cameras see."""

    light_scale: Interval = (0.7, 1.3)
    colour_temperature_k: Interval = (3800.0, 6500.0)
    light_direction_deg: float = 15.0
    shadow_probability: float = 0.85
    material_jitter: float = 0.05
    """Largest change of each colour channel of the board, cloth, table and blocks."""
    camera_position_m: float = 0.005
    camera_rotation_deg: float = 1.0
    camera_fovy_deg: float = 0.5
    exposure: Interval = (0.85, 1.15)
    image_noise_std: Interval = (0.0, 3.0)
    """Gaussian pixel noise, in 8-bit levels."""


@dataclass
class TrajectoryRandomisation:
    """How the expert moves; every field maps onto :class:`~.expert.ExpertConfig`."""

    hover_height: Interval = (0.060, 0.085)
    transport_height: Interval = (0.065, 0.090)
    retract_height: Interval = (0.060, 0.085)
    grasp_height: Interval = (0.001, 0.005)
    release_height: Interval = (0.006, 0.012)
    approach_clearance: Interval = (0.006, 0.010)
    release_clearance: Interval = (0.004, 0.008)
    squeeze_deg: Interval = (4.0, 8.0)
    grasp_offset_m: float = 0.002
    grasp_yaw_deg: float = 4.0
    place_offset_m: float = 0.003
    via_offset_m: float = 0.02
    """Largest horizontal offset of the carry's halfway waypoint."""
    via_lift_m: Interval = (0.0, 0.02)
    speed_scale: Interval = (0.8, 1.2)
    close_time: Interval = (0.35, 0.7)
    release_time: Interval = (0.3, 0.6)
    settle_time: Interval = (0.15, 0.4)
    start_delay_s: Interval = (0.2, 0.8)
    """Idle time at the rest pose before the arm moves."""
    end_hold_s: Interval = (0.3, 0.8)
    """Idle time at the rest pose after the arm is back."""


@dataclass
class Randomisation:
    """All per-episode ranges; ``Randomisation()`` is the ``default`` preset."""

    objects: ObjectRandomisation = field(default_factory=ObjectRandomisation)
    robot: RobotRandomisation = field(default_factory=RobotRandomisation)
    visual: VisualRandomisation = field(default_factory=VisualRandomisation)
    trajectory: TrajectoryRandomisation = field(default_factory=TrajectoryRandomisation)

    @classmethod
    def nominal(cls) -> Randomisation:
        """Return the calibrated twin with only the blocks' place in their slots varying.

        Returns:
            The ``nominal`` preset.
        """
        config = ExpertConfig()
        return cls(
            objects=ObjectRandomisation(mass_scale=(1.0, 1.0), friction_scale=(1.0, 1.0)),
            robot=_fixed(RobotRandomisation(), latency_s=(0.0, 0.0)),
            visual=_fixed(VisualRandomisation(), shadow_probability=1.0),
            trajectory=_fixed(
                TrajectoryRandomisation(),
                **{
                    name: (getattr(config, name),) * 2
                    for name in (
                        "hover_height",
                        "transport_height",
                        "retract_height",
                        "grasp_height",
                        "release_height",
                        "approach_clearance",
                        "release_clearance",
                        "squeeze_deg",
                        "close_time",
                        "release_time",
                        "settle_time",
                    )
                },
                start_delay_s=(0.5, 0.5),
                end_hold_s=(0.5, 0.5),
            ),
        )

    @classmethod
    def preset(cls, name: str) -> Randomisation:
        """Return a preset by name (``nominal`` or ``default``), or load a YAML file of overrides on ``default``.

        Returns:
            The randomisation.

        Raises:
            ValueError: If *name* is neither a preset nor an existing file.
        """
        if name == "nominal":
            return cls.nominal()
        if name == "default":
            return cls()
        path = Path(name)
        if not path.is_file():
            msg = f"Unknown randomisation {name!r}: use 'nominal', 'default' or a YAML file"
            raise ValueError(msg)
        import yaml  # noqa: PLC0415

        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Randomisation:
        """Build from nested overrides on a base preset (``base: nominal`` or ``default``).

        Returns:
            The randomisation.

        Raises:
            ValueError: If a section or field is unknown.
        """
        result = cls.preset(str(raw.get("base", "default")))
        for section, values in raw.items():
            if section == "base":
                continue
            if section not in {f.name for f in dataclasses.fields(cls)}:
                msg = f"Unknown randomisation section {section!r}"
                raise ValueError(msg)
            part = getattr(result, section)
            known = {f.name for f in dataclasses.fields(part)}
            unknown = set(values) - known
            if unknown:
                msg = f"Unknown {section} fields: {sorted(unknown)}"
                raise ValueError(msg)
            converted = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
            setattr(result, section, dataclasses.replace(part, **converted))
        return result

    def as_dict(self) -> dict[str, Any]:
        """Return the ranges as plain types."""
        return dataclasses.asdict(self)

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        """Draw one episode's variation.

        Returns:
            Concrete values by section, JSON-ready.
        """
        obj, rob, vis, traj = self.objects, self.robot, self.visual, self.trajectory
        ranges = {
            name: _uniform(rng, getattr(traj, name))
            for name in (
                "hover_height",
                "transport_height",
                "retract_height",
                "grasp_height",
                "release_height",
                "approach_clearance",
                "release_clearance",
                "squeeze_deg",
                "speed_scale",
                "close_time",
                "release_time",
                "settle_time",
            )
        }
        return {
            "objects": {
                "max_offset": obj.max_offset,
                "yaw_jitter_deg": obj.yaw_jitter_deg,
                "mass_scale": [_uniform(rng, obj.mass_scale) for _ in range(2)],
                "friction_scale": [_uniform(rng, obj.friction_scale) for _ in range(2)],
            },
            "robot": {
                "initial_offsets_deg": _round(rng.normal(0.0, rob.initial_joint_noise_deg / 2, len(ARM_JOINTS))),
                "damping_scale": _uniform(rng, rob.damping_scale),
                "friction_scale": _uniform(rng, rob.friction_scale),
                "kp_scale": _uniform(rng, rob.kp_scale),
                "gripper_kp_scale": _uniform(rng, rob.gripper_kp_scale),
                "latency_s": _uniform(rng, rob.latency_s),
                "action_noise_deg": rob.action_noise_deg,
                "state_noise_deg": rob.state_noise_deg,
            },
            "visual": {
                "light_scale": _uniform(rng, vis.light_scale),
                "colour_temperature_k": _uniform(rng, vis.colour_temperature_k),
                "light_rotation_deg": _round(rng.uniform(-1, 1, 2) * vis.light_direction_deg),
                "shadows": bool(rng.uniform() < vis.shadow_probability),
                "material_rgb_delta": {
                    name: _round(rng.uniform(-1, 1, 3) * vis.material_jitter) for name in SCENE_MATERIALS
                },
                "overview_shift_m": _round(rng.uniform(-1, 1, 3) * vis.camera_position_m),
                "overview_rotation_deg": _round(rng.uniform(-1, 1, 3) * vis.camera_rotation_deg),
                "wrist_shift_m": _round(rng.uniform(-1, 1, 3) * vis.camera_position_m / 2),
                "wrist_rotation_deg": _round(rng.uniform(-1, 1, 3) * vis.camera_rotation_deg),
                "fovy_delta_deg": _round(rng.uniform(-1, 1, 2) * vis.camera_fovy_deg),
                "exposure": _uniform(rng, vis.exposure),
                "image_noise_std": _uniform(rng, vis.image_noise_std),
            },
            "trajectory": {
                **ranges,
                "grasp_offset": _round(rng.uniform(-1, 1, 2) * traj.grasp_offset_m),
                "grasp_yaw_offset_deg": float(rng.uniform(-1, 1) * traj.grasp_yaw_deg),
                "place_offset": _round(rng.uniform(-1, 1, 2) * traj.place_offset_m),
                "via_offset": [*_round(rng.uniform(-1, 1, 2) * traj.via_offset_m), _uniform(rng, traj.via_lift_m)],
                "start_delay_s": _uniform(rng, traj.start_delay_s),
                "end_hold_s": _uniform(rng, traj.end_hold_s),
            },
        }


def expert_config(variation: Mapping[str, Any]) -> ExpertConfig:
    """Return the expert's motion parameters for an episode's variation.

    Returns:
        The configuration.
    """
    traj = dict(variation["trajectory"])
    for key in ("start_delay_s", "end_hold_s"):
        traj.pop(key)
    for key in ("grasp_offset", "place_offset", "via_offset"):
        traj[key] = tuple(traj[key])
    return dataclasses.replace(ExpertConfig(), **traj)


class Nominal:
    """The model values that variations scale or shift, captured once after calibration."""

    def __init__(self, model: object) -> None:
        """Copy every field :func:`apply_variation` changes."""
        self.body_mass = model.body_mass.copy()
        self.body_inertia = model.body_inertia.copy()
        self.body_pos = model.body_pos.copy()
        self.body_quat = model.body_quat.copy()
        self.geom_friction = model.geom_friction.copy()
        self.dof_damping = model.dof_damping.copy()
        self.dof_frictionloss = model.dof_frictionloss.copy()
        self.actuator_gainprm = model.actuator_gainprm.copy()
        self.actuator_biasprm = model.actuator_biasprm.copy()
        self.light_diffuse = model.light_diffuse.copy()
        self.light_specular = model.light_specular.copy()
        self.light_dir = model.light_dir.copy()
        self.light_castshadow = model.light_castshadow.copy()
        self.mat_rgba = model.mat_rgba.copy()
        self.cam_pos = model.cam_pos.copy()
        self.cam_quat = model.cam_quat.copy()
        self.cam_fovy = model.cam_fovy.copy()
        self.headlight_ambient = np.array(model.vis.headlight.ambient)

    def restore(self, model: object) -> None:
        """Put every captured field back."""
        for name, value in vars(self).items():
            if name == "headlight_ambient":
                model.vis.headlight.ambient[:] = value
            else:
                getattr(model, name)[:] = value


def apply_variation(model: object, nominal: Nominal, variation: Mapping[str, Any]) -> None:
    """Restore *model* to *nominal*, then apply one episode's *variation*."""
    nominal.restore(model)
    obj, rob, vis = variation["objects"], variation["robot"], variation["visual"]
    for index, block in enumerate(("block_a", "block_b")):
        body = model.body(block)
        scale = obj["mass_scale"][index]
        body.mass[0] *= scale
        body.inertia[:] *= scale
        model.geom_friction[int(body.geomadr[0])][0] *= obj["friction_scale"][index]
    for name in ARM_JOINTS:
        dof = int(model.joint(name).dofadr[0])
        model.dof_damping[dof] *= rob["damping_scale"]
        model.dof_frictionloss[dof] *= rob["friction_scale"]
        actuator = model.actuator(name)
        actuator.gainprm[0] *= rob["kp_scale"]
        actuator.biasprm[1] *= rob["kp_scale"]
    for name in FINGER_JOINTS:
        actuator = model.actuator(name)
        actuator.gainprm[0] *= rob["gripper_kp_scale"]
        actuator.biasprm[1] *= rob["gripper_kp_scale"]
    tint = _colour_temperature(vis["colour_temperature_k"]) * vis["light_scale"]
    turn = _rotation(np.radians([*vis["light_rotation_deg"], 0.0]))
    for light in range(model.nlight):
        model.light_diffuse[light] *= tint
        model.light_specular[light] *= tint
        model.light_dir[light] = turn @ model.light_dir[light]
        model.light_castshadow[light] = model.light_castshadow[light] and vis["shadows"]
    model.vis.headlight.ambient[:] = np.asarray(model.vis.headlight.ambient) * tint
    for name, delta in vis["material_rgb_delta"].items():
        rgba = model.material(name).rgba
        rgba[:3] = np.clip(rgba[:3] + np.asarray(delta), 0.0, 1.0)
    rig = model.body("overview_camera_rig")
    rig.pos[:] += vis["overview_shift_m"]
    rig.quat[:] = _quat_mul(_rotation_quat(np.radians(vis["overview_rotation_deg"])), rig.quat)
    wrist = model.camera("wrist")
    wrist.pos[:] += vis["wrist_shift_m"]
    wrist.quat[:] = _quat_mul(wrist.quat, _rotation_quat(np.radians(vis["wrist_rotation_deg"])))
    model.camera("overview").fovy[0] += vis["fovy_delta_deg"][0]
    wrist.fovy[0] += vis["fovy_delta_deg"][1]


class Postprocess:
    """An episode's exposure and sensor noise, applied to every rendered frame."""

    BANK = 8
    """Noise frames drawn per episode; each frame takes one, shifted at random (drawing per frame is slow)."""

    def __init__(self, variation: Mapping[str, Any], shape: tuple[int, int, int], rng: np.random.Generator) -> None:
        """Build the exposure lookup table and the noise bank."""
        vis = variation["visual"]
        exposure, noise = float(vis["exposure"]), float(vis["image_noise_std"])
        self._lut = np.clip(np.arange(256) * exposure, 0, 255).astype(np.uint8) if exposure != 1.0 else None  # noqa: RUF069
        self._bank = np.round(rng.normal(0.0, noise, (self.BANK, *shape))).astype(np.int16) if noise > 0 else None
        self._rng = rng

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return the processed frame, ``uint8``."""
        if self._lut is not None:
            image = self._lut[image]
        if self._bank is None:
            return image
        noise = self._bank[self._rng.integers(self.BANK)]
        noise = np.roll(
            noise, (int(self._rng.integers(noise.shape[0])), int(self._rng.integers(noise.shape[1]))), (0, 1)
        )
        return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _fixed(ranges: Any, **overrides: Any) -> Any:  # noqa: ANN401 - any randomisation section
    """Return a section with every range collapsed and every spread zeroed, except *overrides*."""
    values = {}
    for f in dataclasses.fields(ranges):
        value = getattr(ranges, f.name)
        if isinstance(value, tuple):
            values[f.name] = (1.0, 1.0) if value[0] <= 1.0 <= value[1] else (value[0], value[0])
        elif isinstance(value, float) and f.name not in {"max_offset", "yaw_jitter_deg"}:
            values[f.name] = 0.0
    if "colour_temperature_k" in values:
        values["colour_temperature_k"] = (6500.0, 6500.0)
    if "image_noise_std" in values:
        values["image_noise_std"] = (0.0, 0.0)
    values.update(overrides)
    return dataclasses.replace(ranges, **values)


def _uniform(rng: np.random.Generator, interval: Interval) -> float:
    low, high = interval
    return float(low if low == high else rng.uniform(low, high))


def _round(values: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in values]


def _colour_temperature(kelvin: float) -> np.ndarray:
    """Return the RGB of a black body at *kelvin*, scaled so 6500 K is white (Tanner Helland's fit)."""

    def rgb(k: float) -> np.ndarray:
        t = k / 100.0
        red = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592  # noqa: PLR2004
        green = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492  # noqa: PLR2004
        blue = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307)  # noqa: PLR2004
        return np.clip([red, green, blue], 0, 255)

    return rgb(kelvin) / rgb(6500.0)


def _rotation(angles: np.ndarray) -> np.ndarray:
    rx, ry, rz = angles
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return z @ y @ x


def _rotation_quat(angles: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(angles))
    if angle == 0.0:  # noqa: RUF069 - exactly no rotation
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = angles / angle
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
