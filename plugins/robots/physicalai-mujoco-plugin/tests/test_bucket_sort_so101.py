# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scaled SO-101 bucket sorting and real contact-driven demonstrations, without a display."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest
from physicalai_mujoco_plugin.bucket_sort import (
    ALL_PAIRS,
    BUCKET_COLORS,
    BUCKET_INTERIOR,
    OBJECTS,
    bucket_containing,
    bucket_interior,
    bucket_problems,
    object_extent,
    object_problems,
    sample_layout,
)
from physicalai_mujoco_plugin.bucket_sort_arms import SO101_ARM, SO101_LAYOUT, bucket_sort_arms
from physicalai_mujoco_plugin.bucket_sort_demo import BucketSortDemonstrator, JointPlan
from physicalai_mujoco_plugin.bucket_sort_so101 import SO101IK
from physicalai_mujoco_plugin.compose import SceneLayout, apply_layout
from physicalai_mujoco_plugin.profiles import SO101_PROFILE
from physicalai_mujoco_plugin.robot import MuJoCoRobot
from physicalai_mujoco_plugin.scene_registry import get_scene, list_scenes_for
from physicalai_studio_plugin.autopilot import EpisodeRequest

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(scope="module")
def robot() -> Iterator[MuJoCoRobot]:
    sim = MuJoCoRobot("so101", scene="bucket_sort", cameras=[], http_port=0, seed=3)
    sim.connect()
    yield sim
    sim.disconnect()


@pytest.fixture
def scene(robot: MuJoCoRobot) -> MuJoCoRobot:
    robot._automation.set_autopilot("off")
    robot._automation.book.end("Test reset")
    robot._sim.on_reset.set_allowed_pairs(None)
    robot._set_seed(3)
    robot._reset()
    robot._set_seed(None)
    _demo(robot).background_planning = True  # reset the shared module robot to the production default
    return robot


def _demo(robot: MuJoCoRobot) -> BucketSortDemonstrator:
    demo = robot._automation.autopilot.demonstrator
    assert isinstance(demo, BucketSortDemonstrator)
    return demo


def test_single_arm_is_available_in_the_scene_and_catalog() -> None:
    from physicalai_mujoco_plugin.studio_catalog import list_catalog_entries

    assert "bucket_sort" in list_scenes_for(SO101_PROFILE, 1)
    assert "bucket_sort" not in list_scenes_for(SO101_PROFILE, 2)
    assert bucket_sort_arms("so101") == (SO101_ARM,)
    assert bucket_sort_arms("so101", 2) is None
    offered = {
        (entry.profile.name, len(entry.prefixes)): [s.id for s in entry.simulation_launch().scenes]
        for entry in list_catalog_entries()
    }
    assert "bucket_sort" in offered["so101", 1]
    assert "bucket_sort" not in offered["so101", 2]


def test_only_the_props_shrink_and_the_visual_mesh_is_scaled_once(scene: MuJoCoRobot) -> None:
    model = scene._sim.model
    full = mujoco.MjModel.from_xml_path(str(get_scene("bucket_sort").scene_xml_path))
    scales = {"resistor": 0.5, "battery": 0.7, "cpu": 0.7, **{f"bucket_{c}": 0.5 for c in BUCKET_COLORS}}
    for name, scale in scales.items():
        assert model.body_mass[model.body(name).id] == pytest.approx(full.body_mass[full.body(name).id] * scale**3)
        if name in OBJECTS:
            np.testing.assert_allclose(
                object_extent(model, name), np.asarray(object_extent(full, name)) * scale, rtol=1e-5
            )
    for color in BUCKET_COLORS:
        np.testing.assert_allclose(bucket_interior(model, color), bucket_interior(full, color) * 0.5)
    mesh, reference = model.mesh("bucket").id, full.mesh("bucket").id
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    full_start = full.mesh_vertadr[reference]
    np.testing.assert_allclose(
        model.mesh_vert[start : start + count], full.mesh_vert[full_start : full_start + count] * 0.5, atol=1e-7
    )
    np.testing.assert_array_equal(model.geom("table_top").size, full.geom("table_top").size)
    assert model.jnt_range[model.joint("gripper").id, 1] == pytest.approx(SO101_PROFILE.channels[-1].range[1])


def test_random_layouts_are_seeded_clear_and_do_not_use_the_franka_fallback(scene: MuJoCoRobot) -> None:
    footprints = scene._sim.on_reset.footprints(scene._sim.model)
    for seed in range(50):
        layout = sample_layout(np.random.default_rng(seed), footprints, SO101_LAYOUT)
        assert not layout.fallback
        assert layout == sample_layout(np.random.default_rng(seed), footprints, SO101_LAYOUT)
        for color, pose in layout.buckets.items():
            assert not bucket_problems(pose, (p for c, p in layout.buckets.items() if c != color), layout=SO101_LAYOUT)
        for name, pose in layout.objects.items():
            others = {n: p for n, p in layout.objects.items() if n != name}
            assert not object_problems(name, pose, footprints, layout.buckets.values(), others, layout=SO101_LAYOUT)


def test_success_bounds_follow_the_scaled_moving_bucket(scene: MuJoCoRobot) -> None:
    model, data = scene._sim.model, scene._sim.data
    body = model.body("bucket_black").id
    rotation = data.xmat[body].reshape(3, 3)
    origin = data.xpos[body].copy()
    assert bucket_containing(model, data, origin + rotation @ np.array([0, 0, 0.02])) == "black"
    # Within a full-size bucket, but above this one's rim: never a false success.
    assert bucket_containing(model, data, origin + np.array([0, 0, BUCKET_INTERIOR[2][1] * 0.75])) is None
    adr = int(model.jnt_qposadr[model.joint("bucket_black:joint").id])
    data.qpos[adr] -= 0.10
    mujoco.mj_forward(model, data)
    assert bucket_containing(model, data, data.xpos[body] + rotation @ np.array([0, 0, 0.02])) == "black"


def test_hinged_gripper_round_trips_width_and_commands_a_squeeze() -> None:
    for width in np.linspace(0.008, SO101_ARM.grip_open, 20):
        assert SO101_ARM.grip_width(SO101_ARM.grip_target(float(width))) == pytest.approx(width)
    assert SO101_ARM.grip_target(0.0) < 0.0


def test_five_constraint_orientation_jacobian_matches_finite_differences(scene: MuJoCoRobot) -> None:
    ik = _demo(scene).ik
    assert isinstance(ik, SO101IK)
    q, point = ik.home.copy(), np.array([0.22, 0.08, 0.12])
    ik.set_arm(q)
    mujoco.mj_comPos(ik.model, ik.data)
    angles, angular = ik._orientation(point)
    jacp, jacr = np.zeros((3, ik.model.nv)), np.zeros((3, ik.model.nv))
    mujoco.mj_jac(ik.model, ik.data, jacp, jacr, ik.tcp(), ik.hand)
    expected = angular @ jacr[:, ik.dof_adr]
    numerical = np.zeros((2, len(q)))
    for joint in range(len(q)):
        delta = np.zeros(len(q))
        delta[joint] = 1e-6
        ik.set_arm(q + delta)
        numerical[:, joint] = (ik._orientation(point)[0] - angles) / 1e-6
    np.testing.assert_allclose(numerical, expected, atol=1e-5)


def test_an_invalid_so101_plan_is_refused_instead_of_running_best_effort(scene: MuJoCoRobot) -> None:
    demo, data = _demo(scene), scene._sim.data
    demo._take_targets(data)
    before = data.ctrl.copy()
    plan = JointPlan(
        kind="attempt",
        dt=0.02,
        q=demo.ik.home[None, :],
        grip=np.array([0.02]),
        phases=["approach"],
        cartesian=np.zeros((1, 6)),
        problems=["bucket clearance -1 mm"],
    )
    demo._run(plan, data)
    assert demo.phase == "failed"
    assert demo.plans[-1] is not plan
    np.testing.assert_array_equal(data.ctrl, before)


@pytest.mark.parametrize("scale", [0.0, -0.5, float("nan"), float("inf")])
def test_invalid_prop_scales_are_rejected(scale: float) -> None:
    spec = mujoco.MjSpec.from_file(str(get_scene("bucket_sort").scene_xml_path))
    with pytest.raises(ValueError, match="positive finite scale"):
        apply_layout(spec, SceneLayout(body_scales=(("resistor", scale),)))


def test_shared_bucket_visuals_cannot_silently_change_an_unscaled_body() -> None:
    spec = mujoco.MjSpec.from_file(str(get_scene("bucket_sort").scene_xml_path))
    with pytest.raises(ValueError, match="scale all of its bodies together"):
        apply_layout(spec, SceneLayout(body_scales=(("bucket_black", 0.5),)))


@pytest.mark.parametrize("mode", ["drive", "leader"])
@pytest.mark.parametrize(
    ("seed", "pair"),
    [*enumerate(ALL_PAIRS), *((seed, ALL_PAIRS[seed % len(ALL_PAIRS)]) for seed in (25, 43, 64))],
)
def test_every_object_bucket_pair_succeeds_by_contacts(
    scene: MuJoCoRobot, mode: str, seed: int, pair: tuple[str, str]
) -> None:
    task = scene._sim.on_reset
    task.set_allowed_pairs([pair])
    scene._set_seed(seed)
    scene._reset()
    scene._set_seed(None)
    demo = _demo(scene)
    demo._rng = np.random.default_rng(seed)
    # Reproducible for a given seed: background planning holds the arm for a wall-clock-dependent number of ticks.
    demo.background_planning = False
    scene._automation.set_autopilot(mode)
    if mode == "leader":
        scene.get_observation()  # publish the initial leader pose before reading it
    model, data = scene._sim.model, scene._sim.data
    warnings = int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
    body = model.body(pair[0]).id
    previous = data.xpos[body].copy()
    dwell, jump = 0, 0.0
    deadline = time.monotonic() + 120
    for _ in range(6000):
        assert time.monotonic() < deadline, demo.status()
        if mode == "leader":
            sample = scene._automation.read_leader()
            assert sample["unit"] == "normalized"
            scene.send_action(np.asarray(sample["joint_positions"], dtype=np.float32))
        scene.get_observation()
        jump = max(jump, float(np.linalg.norm(data.xpos[body] - previous)))
        previous = data.xpos[body].copy()
        dwell = dwell + 1 if task.evaluate(model, data).success else 0
        if dwell >= 50 or demo.status()["outcome"] in {"failed", "stalled"}:
            break
    assert dwell >= 50, demo.status()
    assert all(plan.ok for plan in demo.plans if plan.kind == "attempt")
    assert int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) == warnings
    assert jump < 0.04


def test_a_home_plan_from_inside_the_work_area_is_stretched_until_valid(scene: MuJoCoRobot) -> None:
    task = scene._sim.on_reset
    task.set_allowed_pairs([ALL_PAIRS[3]])
    scene._set_seed(3)
    scene._reset()
    scene._set_seed(None)
    demo = _demo(scene)
    demo._rng = np.random.default_rng(3)
    demo.background_planning = False
    scene._automation.set_autopilot("drive")
    for _ in range(600):
        scene.get_observation()
        if demo.phase == "lower" and not demo.planning:
            break
    assert demo.phase == "lower"
    assert demo._plan is not None
    demo._go_home(scene._sim.data, demo._plan.dt)
    assert demo.phase != "failed"
    assert demo.status()["outcome"] == "running"
    assert demo.plans[-1].kind == "home"
    assert demo.plans[-1].ok


def test_studio_can_prepare_begin_and_finish_an_episode(scene: MuJoCoRobot) -> None:
    scene._set_seed(0)
    _demo(scene)._rng = np.random.default_rng(0)
    scene._sim.on_reset.set_allowed_pairs([ALL_PAIRS[0]])
    book = scene._automation.book
    info = book.info()
    assert info.supported
    assert info.joint_names == scene.joint_names
    episode = book.create(EpisodeRequest())
    deadline = time.monotonic() + 120
    began = False
    while True:
        assert time.monotonic() < deadline
        scene.get_observation()
        sample = scene._automation.read_leader()
        scene.send_action(np.asarray(sample["joint_positions"], dtype=np.float32))
        state = book.get(episode.id)
        if state.phase == "ready":
            assert state.task
            book.begin(episode.id)
            began = True
        if state.phase == "ended":
            assert began
            assert state.outcome == "success", state
            break
