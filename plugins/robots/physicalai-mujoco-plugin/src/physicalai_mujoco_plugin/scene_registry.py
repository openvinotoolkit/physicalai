# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scene definitions and reset behavior for the MuJoCo simulation."""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from physicalai_mujoco_plugin._urdf import get_urdf_path
from physicalai_mujoco_plugin.bucket_sort import BUCKET_JOINTS as BUCKET_SORT_BUCKET_JOINTS
from physicalai_mujoco_plugin.bucket_sort import DEFAULT_LAYOUT, BucketSortTask, TaskLayout
from physicalai_mujoco_plugin.bucket_sort import OBJECTS as BUCKET_SORT_OBJECTS
from physicalai_mujoco_plugin.bucket_sort_arms import (
    BUCKET_SORT_ARMS,
    SIX_JOINT_LAYOUT,
    SO101_LAYOUT,
    WXAI_PAIR_LAYOUT,
    WXAI_PAIR_SEPARATION,
    bucket_sort_home,
)
from physicalai_mujoco_plugin.compose import (
    MountPose,
    OverviewRig,
    OverviewStyle,
    SceneLayout,
    aim_overview_rig,
    load_scene_model,
    mount_positions,
    robot_layout,
)
from physicalai_mujoco_plugin.conveyor import park_items, pool_item_names
from physicalai_mujoco_plugin.multiple_pick_place import HOME as MULTIPLE_PICK_PLACE_HOME
from physicalai_mujoco_plugin.multiple_pick_place import MultiplePickPlaceTask
from physicalai_mujoco_plugin.profiles import SO101_PROFILE
from physicalai_mujoco_plugin.spawn import (
    ARM_CLEARANCE,
    ARM_FOOTPRINT_HEIGHT,
    SPAWN_ATTEMPTS,
    arm_footprint,
    object_radius,
    place_freejoint,
    read_body_xy,
    sample_clear_position,
    sample_scene_positions,
)

if TYPE_CHECKING:
    from pathlib import Path

    import mujoco

    from physicalai_mujoco_plugin.profiles import RobotProfile

ResetFn = Callable[[object, object, np.random.Generator], None]

BIMANUAL_PREFIXES = ("left_", "right_")
"""Robot prefixes of two arms, left then right as seen facing the workspace from behind the arms."""

_MIN_FRONT_DIRECTION = 1e-3
"""Shortest offset, in metres, from the robots' mounts to the aim point that tells which way they face."""

TwoArmStyle = Literal["side_by_side", "across"]
"""How a scene with one mount derives two: next to each other, or facing each other across the workspace."""


def arm_prefixes(arms: int) -> tuple[str, ...]:
    """Return the robot prefixes of *arms* arms: ``("",)`` for one, :data:`BIMANUAL_PREFIXES` for two.

    Raises:
        ValueError: For any other count.
    """
    if arms == 1:
        return ("",)
    if arms == len(BIMANUAL_PREFIXES):
        return BIMANUAL_PREFIXES
    msg = f"A simulation runs one or two arms, not {arms}"
    raise ValueError(msg)


def _yaw_quat(degrees: float) -> tuple[float, float, float, float]:
    half = np.radians(degrees) / 2
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


@dataclass(frozen=True)
class FrontView:
    """Where a scene's ``front`` overview camera stands: across the work area from the robots, facing them.

    The camera looks at the aim point from the side away from the robots (the direction from the
    centre of their mounts to the aim point), ``elevation_deg`` above the table. Distance and aim
    point grow with the profile's reach like the scene's layout.
    """

    distance: float
    """Metres from the aim point to the camera, for the SO-101."""
    aim: tuple[float, float, float] | None = None
    """The point the camera looks at, for the SO-101; ``None`` takes the spawn arc's centre on the floor
    (between the arms with two)."""
    elevation_deg: float = 45.0
    """How far the line of sight points down from level."""


@dataclass(frozen=True)
class FrontOverride:
    """One profile's changes to a scene's :class:`FrontView`; ``None`` keeps the derived value.

    For arms whose home pose the derived pose does not frame, or hides the work area from.
    """

    distance: float | None = None
    """Metres from the aim point to the camera, after scaling."""
    direction: tuple[float, float] | None = None
    """Horizontal direction from the aim point toward the camera, instead of deriving it from the
    mounts: for an off-axis table clamp or mounts that do not show which way the robot faces (ALOHA)."""
    elevation_deg: float | None = None
    """How far the line of sight points down from level."""


@dataclass(frozen=True)
class ViewerView:
    """Where the browser viewer's camera starts, and where Reset View returns it, in world metres."""

    position: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fov_deg: float = 60.0
    """Vertical field of view."""


@dataclass(frozen=True)
class SceneConfig:
    """Metadata and reset configuration for a simulation scene."""

    scene_id: str
    display_name: str
    description: str
    scene_xml_relpath: str
    free_joints: tuple[str, ...] = ()
    target_bodies: tuple[str, ...] = ()
    spawn_center: tuple[float, float] = (0.22, 0.0)
    spawn_min_r: float = 0.05
    spawn_max_r: float = 0.14
    spawn_angle_half_deg: float = 50.0
    block_min_sep: float = 0.09
    target_min_sep: float = 0.11
    robots: tuple[str, ...] | Literal["*"] = ("so101",)
    """Profiles the scene supports; ``"*"`` accepts any profile whose base type fits ``anchors``."""
    anchors: Literal["mount", "spawn"] = "mount"
    """Anchor frames of the XML: ``robot_mount`` (fixed bases) or ``robot_spawn`` (floating bases)."""
    written_arms: int = 1
    """Number of robots the scene file attaches as written: one per anchor frame."""
    arm_counts: tuple[int, ...] = (1, 2)
    """Arm counts the scene supports. The file's anchor frames lay out ``written_arms``; another count
    takes its ``mounts``, else two arms are derived from the file's single mount (``two_arm_style``)."""
    profile_arm_counts: tuple[tuple[str, tuple[int, ...]], ...] = ()
    """Per profile: the arm counts that replace ``arm_counts`` (:meth:`arm_counts_for`)."""
    two_arm_style: TwoArmStyle = "side_by_side"
    """How two arms stand when derived from the single mount, which must be at the origin facing +x.

    ``side_by_side``: both at the mount's table edge, facing +x like the single arm, ``left_`` at +y.
    ``across``: facing each other across the two-arm spawn centre along y, ``left_`` at +y facing -y.
    """
    two_arm_separation: float = 0.20
    """Distance between two derived mounts in metres, for the SO-101; it scales with reach like the layout."""
    two_arm_separations: tuple[tuple[str, float], ...] = ()
    """Per profile: the distance between two derived mounts after scaling, for arms whose home pose
    reaches sideways into the other arm."""
    two_arm_spawn_center: tuple[float, float] | None = None
    """The spawn arc's centre with two arms, before scaling; ``None`` keeps the one-arm centre."""
    mounts: tuple[tuple[int, tuple[MountPose, ...]], ...] = ()
    """Pinned mount poses per arm count, for counts other than ``written_arms``; they replace the
    derived two-arm layout. Prefixes follow :func:`arm_prefixes`."""
    home_qpos: tuple[tuple[str, float], ...] = ()
    """Home joint positions of each arm in radians, without the arm's prefix; unlisted joints use the model default."""
    profile_home_qpos: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    """Per profile: home joint positions that replace ``home_qpos``, for arms with other joint names."""
    two_arm_home_qpos: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    """Per profile: both arms' home with two of them, by full (prefixed) name, where they differ."""
    profile_task_layouts: tuple[tuple[str, int, TaskLayout], ...] = ()
    """bucket_sort, per profile and arm count: where the buckets and objects stand
    (:class:`~.bucket_sort.TaskLayout`), for an arm that reaches less far than the Franka arms."""
    auto_reset_on_fall: bool = False
    """Reset when a floating base has fallen (DRV-9); off so a policy can see its fall."""
    layout: Literal["fixed", "reach"] = "fixed"
    """``reach``: the layout is sized for the SO-101 and grows with each profile's reach (SCN-6).

    The spawn arc, the scene's top-level bodies (target, overview camera rig) and so the overview
    camera's distance scale about the robot mount at the origin by ``reach / SO-101 reach``.
    Separations and object sizes stay as they are. The SO-101 gets the scene as written.
    """
    profile_spawn_centers: tuple[tuple[str, tuple[float, float]], ...] = ()
    """Per profile: a spawn centre that replaces ``spawn_center`` before scaling, for robots whose
    arms are not at the mount (ALOHA's two arms face each other across it)."""
    two_arm_overview_rigs: tuple[tuple[str, OverviewRig], ...] = ()
    """Per profile: the overview rig's pose with two arms, where it differs from ``profile_overview_rigs``."""
    profile_overview_rigs: tuple[tuple[str, OverviewRig], ...] = ()
    """Per profile: the overview rig's pose after scaling, for arms whose home pose the scaled
    camera does not frame (an elbow folded behind the base, ALOHA's second arm)."""
    front_view: FrontView | None = None
    """The ``front`` overview style's camera placement; ``None``: the scene offers only its own (``shoulder``)."""
    floor_depth: float = 0.0
    """How far the floor lies below the robot mount, in metres: 0 when the robot stands on the floor,
    the table's height when it stands on a table. A robot's stand (the Duo's column) rests on the floor."""
    profile_front_overrides: tuple[tuple[str, FrontOverride], ...] = ()
    """Per profile: changes to the derived ``front`` camera pose (:class:`FrontOverride`)."""
    viewer_view: ViewerView | None = None
    """The browser viewer's starting view; ``None``: mjviser's default angle on the whole model."""
    profile_body_scales: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    """Per profile: geometry scales for scene objects, leaving the robot and table unchanged."""
    profile_front_views: tuple[tuple[str, FrontView], ...] = ()
    """Per profile: front camera framing for tasks whose geometry changes size."""

    def arm_counts_for(self, profile_name: str) -> tuple[int, ...]:
        """Return the arm counts the scene runs *profile_name* with: ``profile_arm_counts``, else ``arm_counts``.

        Returns:
            The counts.
        """
        return dict(self.profile_arm_counts).get(profile_name, self.arm_counts)

    def task_layout(self, profile: RobotProfile, arms: int = 1) -> TaskLayout:
        """Return where *arms* arms of *profile* get their buckets and objects (bucket_sort).

        Returns:
            The profile's :class:`~.bucket_sort.TaskLayout`, else the default (the Franka arms').
        """
        layouts = {(name, count): layout for name, count, layout in self.profile_task_layouts}
        return layouts.get((profile.name, arms), DEFAULT_LAYOUT)

    @property
    def scene_xml_path(self) -> Path:
        """Absolute path to this scene's XML model."""
        return get_urdf_path() / self.scene_xml_relpath

    def supports(self, profile: RobotProfile) -> bool:
        """Return whether *profile* may run in this scene.

        A scene that accepts any profile still needs the right base type (SCN-5), which comes
        from the profile's model: the first check of a profile compiles its robot model, which
        downloads it on a cold Menagerie cache. Later checks hit the layout cache.

        Returns:
            ``True`` if the scene lists the profile, or accepts any with its base type.
        """
        if self.robots != "*":
            return profile.name in self.robots
        floating = robot_layout(profile).base is not None
        return floating == (self.anchors == "spawn")

    def layout_scale(self, profile: RobotProfile) -> float:
        """Return how much this scene's layout grows for *profile*: ``reach / SO-101 reach`` (SCN-6).

        Returns:
            ``1.0`` for a fixed layout and for the SO-101 (exactly, so nothing is recomputed),
            else the ratio of the reaches.

        Raises:
            ValueError: If the layout scales with reach and the profile has none.
        """
        if self.layout == "fixed" or profile.reach == SO101_PROFILE.reach:
            return 1.0
        if profile.reach is None or SO101_PROFILE.reach is None:
            msg = (
                f"Scene {self.scene_id!r} scales with the robot's reach, but profile {profile.name!r} has none; "
                "set RobotProfile.reach (tests/test_reach.py measures it)"
            )
            raise ValueError(msg)
        return profile.reach / SO101_PROFILE.reach

    @property
    def overview_styles(self) -> tuple[OverviewStyle, ...]:
        """The ``overview`` camera styles this scene offers: ``shoulder`` (as written), and ``front`` if it has one."""
        return ("shoulder", "front") if self.front_view is not None else ("shoulder",)

    def layout_for(
        self, profile: RobotProfile, arms: int | None = None, overview: OverviewStyle = "shoulder"
    ) -> SceneLayout | None:
        """Return how to lay this scene out for *arms* arms of *profile*, for :func:`~.compose.compose_scene`.

        Args:
            profile: The robot profile.
            arms: Number of arms; ``None`` keeps the scene file's mount frames (a custom model).
            overview: Where the ``overview`` camera stands (:data:`~.compose.OverviewStyle`).

        Returns:
            ``None`` when the scene compiles as written (a fixed layout or the SO-101, at the file's
            arm count, with the ``shoulder`` overview). A ``front`` overview the scene does not
            offer raises ``ValueError`` (:meth:`front_overview_rig`).
        """
        scale = self.layout_scale(profile)
        mounts = None if arms is None or arms == self.written_arms else self.mount_poses(profile, arms)
        if overview == "front":
            rig = self.front_overview_rig(profile, arms, mounts)
        else:
            # One rig per profile frames either arm count (tests/test_compose.py checks both).
            rig = dict(self.profile_overview_rigs).get(profile.name)
            if arms == 2:  # noqa: PLR2004
                rig = dict(self.two_arm_overview_rigs).get(profile.name, rig)
        floor_depth = self.floor_depth if profile.stand is not None else 0.0
        body_scales = dict(self.profile_body_scales).get(profile.name, ())
        if scale == 1.0 and rig is None and mounts is None and not floor_depth and not body_scales:  # noqa: RUF069 - layout_scale returns exactly 1.0 for the SO-101
            return None
        return SceneLayout(
            scale=scale, overview_rig=rig, mounts=mounts, floor_depth=floor_depth, body_scales=body_scales
        )

    def front_overview_rig(
        self,
        profile: RobotProfile,
        arms: int | None = None,
        mounts: tuple[tuple[str, MountPose], ...] | None = None,
    ) -> OverviewRig:
        """Return the overview rig pose of the ``front`` style for *arms* arms of *profile* (:class:`FrontView`).

        Args:
            profile: The robot profile.
            arms: Number of arms; ``None`` takes the scene file's.
            mounts: The mounts of :meth:`layout_for` for that count; ``None`` uses the file's frames.

        Returns:
            The rig's world pose, after scaling.

        Raises:
            ValueError: If the scene has no ``front`` overview, or nothing tells which way the robots face.
        """
        view = self.front_view_for(profile)
        if view is None:
            msg = f"Scene {self.scene_id!r} has no front overview camera; it keeps its own cameras"
            raise ValueError(msg)
        scale = self.layout_scale(profile)
        if view.aim is None:
            x, y = self.for_profile(profile, arms or self.written_arms).spawn_center
            aim = np.array([x, y, 0.0])
        else:
            aim = np.asarray(view.aim) * scale
        override = dict(self.profile_front_overrides).get(profile.name, FrontOverride())
        direction = override.direction
        if direction is None:
            if mounts is not None:
                stands = np.array([pose.pos for _, pose in mounts])
            else:
                stands = np.asarray(mount_positions(self.scene_xml_path)) * scale
            direction = aim[:2] - stands[:, :2].mean(axis=0)
        horizontal = np.asarray(direction, dtype=np.float64)
        length = float(np.linalg.norm(horizontal))
        if length < _MIN_FRONT_DIRECTION:
            msg = (
                f"Scene {self.scene_id!r} cannot tell which way the {profile.display_name} faces for a front "
                "overview: its mounts surround the aim point; set a profile_front_overrides direction"
            )
            raise ValueError(msg)
        distance = override.distance if override.distance is not None else view.distance * scale
        elevation = np.radians(override.elevation_deg if override.elevation_deg is not None else view.elevation_deg)
        offset = np.array([*(horizontal / length * np.cos(elevation)), np.sin(elevation)]) * distance
        eye = aim + offset
        return aim_overview_rig(
            self.scene_xml_path,
            (float(eye[0]), float(eye[1]), float(eye[2])),
            (float(aim[0]), float(aim[1]), float(aim[2])),
        )

    def front_view_for(self, profile: RobotProfile) -> FrontView | None:
        """Return the front-camera framing for a profile's task scale.

        Returns:
            The profile override, the scene default, or ``None`` without a front camera.
        """
        return dict(self.profile_front_views).get(profile.name, self.front_view)

    def mount_poses(self, profile: RobotProfile, arms: int) -> tuple[tuple[str, MountPose], ...]:
        """Return where *arms* arms of *profile* stand, by prefix: pinned (``mounts``), else derived.

        Returns:
            One pose per arm, in :func:`arm_prefixes` order.

        Raises:
            ValueError: If the scene neither pins nor derives a layout for *arms* arms.
        """
        pinned = dict(self.mounts).get(arms)
        if pinned is not None:
            return tuple(zip(arm_prefixes(arms), pinned, strict=True))
        if arms != 2 or self.written_arms != 1:  # noqa: PLR2004
            msg = f"Scene {self.scene_id!r} has no layout for {arms} arm(s)"
            raise ValueError(msg)
        separation = dict(self.two_arm_separations).get(
            profile.name, self.two_arm_separation * self.layout_scale(profile)
        )
        half = separation / 2
        if self.two_arm_style == "side_by_side":
            poses = (MountPose((0.0, half, 0.0)), MountPose((0.0, -half, 0.0)))
        else:
            x, y = self.for_profile(profile, arms).spawn_center
            poses = (MountPose((x, y + half, 0.0), _yaw_quat(-90.0)), MountPose((x, y - half, 0.0), _yaw_quat(90.0)))
        return tuple(zip(BIMANUAL_PREFIXES, poses, strict=True))

    def for_profile(self, profile: RobotProfile, arms: int = 1) -> SceneConfig:
        """Return this scene laid out for *arms* arms of *profile*: its spawn centre and radii scaled with its reach.

        With two arms, the spawn arc's centre is ``two_arm_spawn_center`` when the scene sets one;
        either centre lies between the arms of a derived layout.

        Returns:
            This scene itself when nothing changes (a fixed layout, the SO-101), else a copy.
        """
        center = dict(self.profile_spawn_centers).get(profile.name, self.spawn_center)
        if arms == 2 and self.two_arm_spawn_center is not None:  # noqa: PLR2004
            center = self.two_arm_spawn_center
        scale = self.layout_scale(profile)
        if scale == 1.0 and center == self.spawn_center:  # noqa: RUF069 - exactly 1.0, see layout_scale
            return self
        return replace(
            self,
            spawn_center=(center[0] * scale, center[1] * scale),
            spawn_min_r=self.spawn_min_r * scale,
            spawn_max_r=self.spawn_max_r * scale,
        )

    def home_pose(self, arms: int = 1, profile: RobotProfile | None = None) -> tuple[tuple[str, float], ...]:
        """Return the scene's home pose for *arms* arms of *profile*, by full joint name.

        Returns:
            ``home_qpos`` (or the profile's ``profile_home_qpos``) for each arm with its prefix.
        """
        home = self.home_qpos
        if profile is not None:
            if arms == 2 and profile.name in dict(self.two_arm_home_qpos):  # noqa: PLR2004
                return dict(self.two_arm_home_qpos)[profile.name]
            home = dict(self.profile_home_qpos).get(profile.name, home)
        return tuple((f"{prefix}{joint}", value) for prefix in arm_prefixes(arms) for joint, value in home)

    def load_model(
        self, profile: RobotProfile = SO101_PROFILE, arms: int | None = None, overview: OverviewStyle = "shoulder"
    ) -> mujoco.MjModel:
        """Compile this scene with *arms* arms of the profile's robot; ``None`` uses the file's mount frames.

        Returns:
            The compiled model, laid out for the profile, with the *overview* camera style.
        """
        return load_scene_model(self.scene_xml_path, profile, scene_layout=self.layout_for(profile, arms, overview))


# Gripper hovering ~8 cm above the near belt rail, angled down at the pick zone.
_CONVEYOR_SORT_HOME: tuple[tuple[str, float], ...] = (
    ("shoulder_pan", 0.0),
    ("shoulder_lift", -1.4),
    ("elbow_flex", 0.7),
    ("wrist_flex", 1.6),
    ("wrist_roll", 0.0),
    ("gripper", 0.0),
)


# Franka's "ready" pose: the hand 0.49 m above the table over the objects, fingers down and open.
# The profile's home stretches the forearm out over the buckets. The Panda takes the same pose; the
# Duo's arms each hover over their side of the table (bucket_sort_arms).
_BUCKET_SORT_HOME = bucket_sort_home("franka_fr3")
_BUCKET_SORT_FRONT = FrontOverride(direction=(0.38, -0.60))


# ---------------------------------------------------------------------------
# Scene reset functions
# ---------------------------------------------------------------------------


def _freejoint_spawn_reset(
    scene: SceneConfig, robot_roots: tuple[int, ...] = (), footprint_height: float = ARM_FOOTPRINT_HEIGHT
) -> ResetFn:
    """Build a reset that respawns a scene's free objects clear of its target and of the arms.

    The target body itself is left where it is; only the freejoints listed in
    the scene's ``free_joints`` are randomized, using that scene's spawn arc.

    Args:
        scene: The scene, laid out for its robot (:meth:`SceneConfig.for_profile`).
        robot_roots: Root body of every robot, whose footprint at reset time the objects avoid
            (:func:`~physicalai_mujoco_plugin.spawn.arm_footprint`); empty ignores the robots.
        footprint_height: Robot geoms higher above the table than this leave the footprint.

    Returns:
        A reset callback for the scene.
    """

    def reset(model: object, data: object, rng: np.random.Generator) -> None:
        import mujoco  # noqa: PLC0415

        target_body = scene.target_bodies[0] if scene.target_bodies else ""
        target_xy = read_body_xy(model, data, target_body, scene.spawn_center)
        footprint = arm_footprint(model, data, robot_roots, footprint_height)
        padding = object_radius(model, scene.free_joints) + ARM_CLEARANCE if footprint is not None else 0.0
        positions = sample_scene_positions(
            scene, len(scene.free_joints), rng=rng, target_xy=target_xy, footprint=footprint, padding=padding
        )

        for joint_name, xy in zip(scene.free_joints, positions, strict=True):
            place_freejoint(model, data, joint_name, xy, rng)

        mujoco.mj_forward(model, data)

    return reset


def _set_arm_pose(model: object, data: object, pose: tuple[tuple[str, float], ...]) -> None:
    """Put the named arm joints (and their position actuators) at `pose`, at rest.

    A name without a joint sets the target of the actuator of that name (a tendon gripper).
    """
    import mujoco  # noqa: PLC0415

    for joint_name, val in pose:
        # pyrefly: ignore [missing-attribute]
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            # pyrefly: ignore [missing-attribute]
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
            if aid >= 0:
                # pyrefly: ignore [missing-attribute]
                data.ctrl[aid] = val
            continue
        # pyrefly: ignore [missing-attribute]
        qpos_adr = int(model.jnt_qposadr[jid])
        # pyrefly: ignore [missing-attribute]
        dof_adr = int(model.jnt_dofadr[jid])
        # pyrefly: ignore [missing-attribute]
        data.qpos[qpos_adr] = val
        # pyrefly: ignore [missing-attribute]
        data.qvel[dof_adr] = 0.0
        # pyrefly: ignore [missing-attribute]
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
        if aid >= 0:
            # pyrefly: ignore [missing-attribute]
            data.ctrl[aid] = val


def _yahtzee_reset(robot_roots: tuple[int, ...] = ()) -> ResetFn:
    """Build the dice reset: each die dropped around the cup, outside the arms' footprint at reset time.

    Args:
        robot_roots: Root body of every robot, whose footprint the dice's drop points avoid; empty
            ignores the robots.

    Returns:
        A reset callback for the scene.
    """

    def reset(model: object, data: object, rng: np.random.Generator) -> None:
        _drop_dice(model, data, rng, robot_roots)

    return reset


def _drop_dice(  # noqa: PLR0914
    model: object, data: object, rng: np.random.Generator, robot_roots: tuple[int, ...]
) -> None:
    import mujoco  # noqa: PLC0415

    die_joints = [f"die{i}:joint" for i in range(1, 7)]

    cx, cy = 0.30, 0.0
    cup_jitter = 0.005
    footprint = arm_footprint(model, data, robot_roots)
    padding = object_radius(model, tuple(die_joints)) + ARM_CLEARANCE if footprint is not None else 0.0

    def draw() -> tuple[float, float]:
        r = float(rng.uniform(0.06, 0.18))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        x = cx + float(rng.uniform(-cup_jitter, cup_jitter)) + r * float(np.cos(theta))
        y = cy + float(rng.uniform(-cup_jitter, cup_jitter)) + r * float(np.sin(theta))
        return x, y

    for joint_name in die_joints:
        # pyrefly: ignore [missing-attribute]
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            continue
        # pyrefly: ignore [missing-attribute]
        qpos_adr = int(model.jnt_qposadr[jid])
        # pyrefly: ignore [missing-attribute]
        dof_adr = int(model.jnt_dofadr[jid])

        x, y = sample_clear_position(draw, footprint=footprint, padding=padding, attempts=SPAWN_ATTEMPTS)

        yaw = float(rng.uniform(0.0, 2.0 * np.pi))
        tilt = float(rng.uniform(-0.3, 0.3))
        c = np.cos(yaw / 2.0)
        s = np.sin(yaw / 2.0)
        drop_z = float(rng.uniform(0.12, 0.18))
        # pyrefly: ignore [missing-attribute]
        data.qpos[qpos_adr : qpos_adr + 3] = [x, y, drop_z]
        # pyrefly: ignore [missing-attribute]
        data.qpos[qpos_adr + 3 : qpos_adr + 7] = [
            c * np.sin(tilt / 2.0),
            s * np.sin(tilt / 2.0),
            s * np.cos(tilt / 2.0),
            c * np.cos(tilt / 2.0),
        ]

        vx = float(rng.uniform(-0.5, 0.5))
        vy = float(rng.uniform(-0.5, 0.5))
        vz = float(rng.uniform(-0.4, -0.05))
        wx = float(rng.uniform(-15.0, 15.0))
        wy = float(rng.uniform(-15.0, 15.0))
        wz = float(rng.uniform(-8.0, 8.0))
        # pyrefly: ignore [missing-attribute]
        data.qvel[dof_adr : dof_adr + 6] = [vx, vy, vz, wx, wy, wz]

    # pyrefly: ignore [missing-attribute]
    mujoco.mj_forward(model, data)


def _bucket_sort_reset(
    home: tuple[tuple[str, float], ...], robot_roots: tuple[int, ...], layout: TaskLayout = DEFAULT_LAYOUT
) -> BucketSortTask:
    """Build the bucket sort reset: the arms at *home*, then a new layout and instruction (:mod:`.bucket_sort`).

    Returns:
        The task, which is the scene's reset callback and holds its instruction.
    """
    return BucketSortTask(
        place_home=lambda model, data: _set_arm_pose(model, data, home), robot_roots=robot_roots, layout=layout
    )


def _conveyor_sort_reset(home: tuple[tuple[str, float], ...]) -> ResetFn:
    """Build the conveyor reset: the arms at *home*, every item parked.

    Returns:
        A reset callback for the scene.
    """

    def reset(model: object, data: object, rng: np.random.Generator) -> None:  # noqa: ARG001
        # The belt feed (conveyor.ConveyorSort) randomizes each item as it enters.
        _set_arm_pose(model, data, home)
        park_items(model, data)

    return reset


# ---------------------------------------------------------------------------
# Scene configurations
# ---------------------------------------------------------------------------

_SCENES: dict[str, SceneConfig] = {
    "single_pick_place": SceneConfig(
        scene_id="single_pick_place",
        display_name="Single Pick & Place",
        description="One block and a target disc",
        scene_xml_relpath="scenes/single_pick_place/scene.xml",
        free_joints=("block1:joint",),
        target_bodies=("target",),
        # Keep spawns inside comfortable SO-101 teleop reach (was up to ~0.5 m).
        spawn_center=(0.22, 0.0),
        spawn_min_r=0.05,
        spawn_max_r=0.14,
        spawn_angle_half_deg=50.0,
        target_min_sep=0.11,
        layout="reach",
        # ALOHA's arms sit at x = -0.47 and +0.47 facing each other: its arc spans x = 0.
        profile_spawn_centers=(("aloha", (-0.086, -0.01)),),
        # Two arms stand 10 cm to either side: 2 cm closer, the arc's far edge stays within 15 degrees
        # of straight down for both (tests/test_reach.py).
        two_arm_spawn_center=(0.20, 0.0),
        # The UR5e's home pose reaches 54 cm sideways (+y) from its base, into the other arm.
        two_arm_separations=(("ur5e", 0.65),),
        # Pulled back along the line of sight until every arm's home pose, its geometry included,
        # is in frame (tests/test_compose.py); ALOHA's camera looks across the table along +y, with
        # the left arm on the left of the image. The SO-101, SO-ARM100 and Kinova fit as scaled.
        profile_overview_rigs=(
            ("trossen_wxai", OverviewRig(pos=(-0.416, 0.15, 1.625))),
            ("rebot_b601", OverviewRig(pos=(-0.382, 0.15, 1.554))),
            ("ur5e", OverviewRig(pos=(-0.404, 0.26, 2.294))),
            ("aloha", OverviewRig(pos=(0.0, -0.736, 1.125), quat=(0.0, 0.0, -(0.5**0.5), 0.5**0.5))),
            ("koch", OverviewRig(pos=(-0.136, 0.06, 0.6))),
            ("piper", OverviewRig(pos=(-0.182, 0.155, 1.285))),
            ("franka_panda", OverviewRig(pos=(-0.323, 0.231, 1.994))),
            ("franka_fr3", OverviewRig(pos=(-0.306, 0.22, 1.899))),
            # The Duo's arms stand symmetric about its single mount: the camera stays on the centre line.
            ("franka_duo", OverviewRig(pos=(-0.295, 0.0, 1.475))),
            ("xarm7", OverviewRig(pos=(-0.228, 0.212, 1.723))),
        ),
        # Far enough for the tallest home poses (Franka, xArm, Kinova); the WidowX AI's upright
        # forearm needs more (tests/test_compose.py).
        front_view=FrontView(distance=0.85),
        profile_front_overrides=(
            ("trossen_wxai", FrontOverride(distance=1.62)),
            # ALOHA's teleoperator sits at -y, where its shoulder camera stands; front faces its arms
            # from +y, steeper and farther so the target behind the far gripper stays in view.
            ("aloha", FrontOverride(distance=1.6, direction=(0.0, 1.0), elevation_deg=55.0)),
        ),
        robots=(
            "so101",
            "trossen_wxai",
            "rebot_b601",
            "ur5e",
            "aloha",
            "so_arm100",
            "koch",
            "piper",
            "franka_fr3",
            "franka_panda",
            "franka_duo",
            "xarm7",
            "kinova_gen3",
        ),
    ),
    "multiple_pick_place": SceneConfig(
        scene_id="multiple_pick_place",
        display_name="Multiple Pick & Place",
        description="Match a randomized red or green cube to its circle; both circles are always present",
        scene_xml_relpath="scenes/multiple_pick_place/scene.xml",
        free_joints=("block1:joint",),
        target_bodies=("target_red", "target_green"),
        arm_counts=(1,),
        home_qpos=MULTIPLE_PICK_PLACE_HOME,
        front_view=FrontView(distance=0.75, aim=(0.24, 0.0, 0.04)),
    ),
    "yahtzee": SceneConfig(
        scene_id="yahtzee",
        display_name="Yahtzee",
        description="Pick up 6 dice and place them in the cup",
        scene_xml_relpath="scenes/yahtzee/scene.xml",
        free_joints=("die1:joint", "die2:joint", "die3:joint", "die4:joint", "die5:joint", "die6:joint"),
        target_bodies=(),
        spawn_center=(0.30, 0.0),
        spawn_min_r=0.06,
        spawn_max_r=0.18,
        spawn_angle_half_deg=160.0,
        block_min_sep=0.018,
        target_min_sep=0.02,
        front_view=FrontView(distance=0.8),
    ),
    "conveyor_sort": SceneConfig(
        scene_id="conveyor_sort",
        display_name="Conveyor Sort",
        description="Sort items off a moving belt by color; cracked or purple items go to reject",
        scene_xml_relpath="scenes/conveyor_sort/scene.xml",
        free_joints=tuple(f"{name}:joint" for name in pool_item_names()),
        # Two arms stand 6 cm behind the single arm's mount, clear of the bins on either side.
        mounts=((2, (MountPose((-0.06, 0.10, 0.0)), MountPose((-0.06, -0.10, 0.0)))),),
        home_qpos=_CONVEYOR_SORT_HOME,
        # The pick zone on the belt.
        front_view=FrontView(distance=0.75, aim=(0.25, 0.0, 0.06)),
    ),
    "bucket_sort": SceneConfig(
        scene_id="bucket_sort",
        display_name="Bucket Sort",
        description="Put the named object (resistor, 9 V battery, CPU) in the named bucket (black, blue, red)",
        scene_xml_relpath="scenes/bucket_sort/scene.xml",
        # The objects, then the buckets: the viewer's drag gizmos and POST /objects/{joint}/pose move both.
        free_joints=(*(f"{name}:joint" for name in BUCKET_SORT_OBJECTS), *BUCKET_SORT_BUCKET_JOINTS),
        # The robots the demonstrator drives (bucket_sort_arms); the WidowX AI also as a pair.
        robots=tuple(BUCKET_SORT_ARMS),
        arm_counts=(1,),
        profile_arm_counts=(("trossen_wxai", (1, 2)),),
        two_arm_separations=(("trossen_wxai", WXAI_PAIR_SEPARATION),),
        # The six-joint arms reach less far: their buckets and objects stand closer in.
        profile_task_layouts=(
            ("so101", 1, SO101_LAYOUT),
            ("trossen_wxai", 1, SIX_JOINT_LAYOUT),
            ("trossen_wxai", 2, WXAI_PAIR_LAYOUT),
            ("rebot_b601", 1, SIX_JOINT_LAYOUT),
        ),
        profile_body_scales=(
            (
                "so101",
                (
                    ("resistor", 0.5),
                    ("battery", 0.7),
                    ("cpu", 0.7),
                    ("bucket_black", 0.5),
                    ("bucket_blue", 0.5),
                    ("bucket_red", 0.5),
                ),
            ),
        ),
        home_qpos=_BUCKET_SORT_HOME,
        profile_home_qpos=tuple((name, bucket_sort_home(name)) for name in BUCKET_SORT_ARMS if name != "franka_fr3"),
        two_arm_home_qpos=(("trossen_wxai", bucket_sort_home("trossen_wxai", 2)),),
        # A D435 RGB on a short pole clamped to the front edge: eye (0.83, -0.80, 0.90),
        # aimed at (0.45, -0.20, 0.05). Like the rear pole in the XML, this frames the task,
        # not the whole arm. The off-axis direction keeps the pole on the table edge.
        front_view=FrontView(
            distance=float(np.linalg.norm((0.38, -0.60, 0.85))),
            aim=(0.45, -0.20, 0.05),
            elevation_deg=float(np.degrees(np.arctan2(0.85, np.hypot(0.38, 0.60)))),
        ),
        profile_front_views=(("so101", FrontView(distance=0.65, aim=(0.24, 0.0, 0.025))),),
        profile_front_overrides=tuple((name, _BUCKET_SORT_FRONT) for name in BUCKET_SORT_ARMS),
        # The table top is the robot mount's plane; the floor is 0.75 m below (scene.xml).
        floor_depth=0.75,
        # The rear pole's camera, at the same height, stands behind the Duo instead of behind its left
        # arm, which from there hides about half the objects and buckets at home: eye (-0.17, 0, 0.90)
        # aimed at (0.45, 0, 0.05) (compose.aim_overview_rig).
        profile_overview_rigs=(
            ("so101", OverviewRig(pos=(-0.085, 0.34, 0.45))),
            ("franka_duo", OverviewRig(pos=(-0.17, 0.0, 0.90), quat=(0.672293, 0.219139, -0.219139, -0.672293))),
        ),
        # The same for two WidowX AI: behind the left one it hides half the layout. Eye (-0.17, 0, 0.90),
        # aimed at (0.36, 0, 0.05), the middle of their layout.
        two_arm_overview_rigs=(
            ("trossen_wxai", OverviewRig(pos=(-0.17, 0.0, 0.90), quat=(0.679809, 0.194577, -0.194577, -0.679809))),
        ),
        # From the front-left corner, close on the table: the arm, the objects and the buckets fill the
        # view instead of a small robot in the middle of the floor.
        viewer_view=ViewerView(position=(-0.25, 1.42, 1.00), look_at=(0.32, 0.0, 0.22), fov_deg=51.6),
    ),
    "openarm_cell": SceneConfig(
        scene_id="openarm_cell",
        display_name="OpenArm Cell",
        description="The OpenArm's cage with its overhead camera: one block and a target disc on the sheet",
        scene_xml_relpath="scenes/openarm_cell/scene.xml",
        free_joints=("block1:joint",),
        target_bodies=("target",),
        # A disc between the hands, where both reach down to the table (tests/test_openarm.py).
        spawn_center=(0.30, 0.0),
        spawn_min_r=0.0,
        spawn_max_r=0.12,
        spawn_angle_half_deg=180.0,
        robots=("openarm",),
        # One model with both arms; the cell holds one of it.
        arm_counts=(1,),
        # From the front-left, through the front glass, which the viewer hides: the lifter's rail
        # stays behind the arms.
        viewer_view=ViewerView(position=(1.05, 0.55, 0.75), look_at=(0.12, 0.0, 0.2), fov_deg=50.0),
    ),
    "floor_flat": SceneConfig(
        scene_id="floor_flat",
        display_name="Flat Floor",
        description="A floating-base robot (humanoid, quadruped) standing on a flat floor",
        scene_xml_relpath="scenes/floor_flat/scene.xml",
        robots="*",
        anchors="spawn",
        arm_counts=(1,),
    ),
}

_FREEJOINT_SPAWN_SCENES = ("single_pick_place", "openarm_cell")
"""Scenes whose reset respawns their free objects in the spawn arc laid out for the robot."""

_RESET_FUNCTIONS: dict[str, Callable[[SceneConfig, RobotProfile, int, tuple[int, ...]], ResetFn]] = {
    "multiple_pick_place": lambda scene, profile, arms, _roots: MultiplePickPlaceTask(
        place_home=lambda model, data: _set_arm_pose(model, data, scene.home_pose(arms, profile))
    ),
    "yahtzee": lambda _scene, _profile, _arms, roots: _yahtzee_reset(roots),
    "conveyor_sort": lambda scene, profile, arms, _roots: _conveyor_sort_reset(scene.home_pose(arms, profile)),
    "bucket_sort": lambda scene, profile, arms, roots: _bucket_sort_reset(
        scene.home_pose(arms, profile), roots, scene.task_layout(profile, arms)
    ),
}
"""Reset builders by scene id, for the scene, the profile, its number of arms and the root body of every robot."""


def get_scene(scene_id: str) -> SceneConfig:
    """Return the scene configuration identified by `scene_id`.

    Raises:
        KeyError: If `scene_id` is not registered.
    """
    if scene_id not in _SCENES:
        msg = f"Unknown scene {scene_id!r}. Available: {list(_SCENES)}"
        raise KeyError(msg)
    return _SCENES[scene_id]


def list_scenes() -> dict[str, SceneConfig]:
    """Return all scene configurations by ID."""
    return dict(_SCENES)


def list_scenes_for_arms(num_arms: int) -> dict[str, SceneConfig]:
    """Return the scenes that run `num_arms` SO-101 arms."""
    return list_scenes_for(SO101_PROFILE, num_arms)


def get_reset_fn(
    scene_id: str,
    profile: RobotProfile = SO101_PROFILE,
    arms: int = 1,
    robot_roots: tuple[int, ...] = (),
) -> ResetFn | None:
    """Return the reset callback for `scene_id` with *arms* of *profile*'s robot, if one is registered.

    Args:
        scene_id: The scene.
        profile: The robot profile, for the scene's layout.
        arms: The number of arms.
        robot_roots: Root body of every robot in the compiled scene (``Sim.robot_roots``): resets that
            spawn objects keep them out of these robots' footprint. Empty ignores the robots.
    """
    scene = get_scene(scene_id)
    if scene_id in _FREEJOINT_SPAWN_SCENES:
        height = ARM_FOOTPRINT_HEIGHT * scene.layout_scale(profile)
        return _freejoint_spawn_reset(scene.for_profile(profile, arms), robot_roots, height)
    build = _RESET_FUNCTIONS.get(scene_id)
    return build(scene, profile, arms, robot_roots) if build is not None else None


def list_scenes_naming(profile_name: str) -> dict[str, SceneConfig]:
    """Return the scenes that list *profile_name* explicitly, not through ``"*"``.

    Unlike :func:`list_scenes_for`, this never loads a robot model, so the Studio catalog and the
    CLI can call it before anything is downloaded.

    Returns:
        The scenes by id, in registry order.
    """
    return {
        scene_id: scene for scene_id, scene in _SCENES.items() if scene.robots != "*" and profile_name in scene.robots
    }


def supported_arm_counts(profile: RobotProfile) -> tuple[int, ...]:
    """Return how many copies of *profile*'s robot one simulation can run, without loading its model.

    Returns:
        ``(1,)`` for a model that has several arms already (ALOHA, which lists one end effector per
        arm) and for floating-base robots (a default scene with spawn anchors), else ``(1, 2)``.
    """
    return (1,) if _single_robot_reason(profile) is not None else (1, 2)


def _single_robot_reason(profile: RobotProfile) -> str | None:
    """Return why *profile* runs one robot per simulation, without loading its model.

    Returns:
        The reason for a model that has several arms already (ALOHA) or a floating-base robot
        (a default scene with spawn anchors), else ``None``.
    """
    if len(profile.end_effectors) > 1:
        return f"The {profile.display_name} model has {len(profile.end_effectors)} arms already and runs alone"
    if profile.default_scene is not None and get_scene(profile.default_scene).anchors == "spawn":
        return f"The {profile.display_name} has a floating base; a simulation holds one floating-base robot"
    return None


def check_arm_count(scene: SceneConfig, profile: RobotProfile, arms: int) -> None:
    """Check that *scene* can run *arms* arms of *profile*.

    Raises:
        ValueError: If the profile's model has several arms already, the scene or the profile is for
            floating-base robots, or the scene does not support the count.
    """
    if arms == 1:
        return
    reason = _single_robot_reason(profile)
    if reason is not None:
        msg = f"{reason}; run it without bimanual"
        raise ValueError(msg)
    if scene.anchors == "spawn":
        msg = (
            f"Scene {scene.scene_id!r} holds one floating-base robot; two arms need a tabletop scene "
            "and a fixed-base arm"
        )
        raise ValueError(msg)
    counts = scene.arm_counts_for(profile.name)
    if arms not in counts:
        msg = f"Scene {scene.scene_id!r} runs {' or '.join(map(str, counts))} arm(s), not {arms}"
        raise ValueError(msg)


def check_model_mounts(profile: RobotProfile, mounts: tuple[str, ...], *, bimanual: bool) -> None:
    """Check that a custom model's ``robot_mount`` frames can take *profile* (``model_path``, ``--model``).

    Args:
        profile: The robot profile attached at every mount.
        mounts: The model's mount prefixes, in document order.
        bimanual: Whether two arms were requested; the frames must then be exactly
            ``left_robot_mount`` and ``right_robot_mount``.

    Raises:
        ValueError: If several mounts or ``bimanual`` meet a profile that runs one robot (ALOHA, a
            floating base), or ``bimanual`` meets other mount frames.
    """
    if bimanual or len(mounts) > 1:
        reason = _single_robot_reason(profile)
        if reason is not None:
            msg = f"{reason} (the model has {len(mounts)} robot_mount frame(s))"
            raise ValueError(msg)
    if bimanual and mounts != BIMANUAL_PREFIXES:
        found = ", ".join(f"{prefix}robot_mount" for prefix in mounts) or "none"
        msg = f"bimanual needs a model whose mount frames are left_robot_mount and right_robot_mount; it has {found}"
        raise ValueError(msg)


def list_scenes_for(profile: RobotProfile, num_arms: int | None = None) -> dict[str, SceneConfig]:
    """Return the scenes that support *profile*, optionally only those that run *num_arms* of its robot (SCN-5)."""
    if num_arms is not None and num_arms not in supported_arm_counts(profile):
        return {}
    return {
        scene_id: scene
        for scene_id, scene in _SCENES.items()
        if scene.supports(profile) and (num_arms is None or num_arms in scene.arm_counts_for(profile.name))
    }
