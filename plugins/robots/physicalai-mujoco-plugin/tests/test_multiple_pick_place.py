# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SO-101 colour matching, with real physics and the automatic-recording lifecycle (no display)."""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
from physicalai_studio_plugin.autopilot import EpisodeRequest

from physicalai_mujoco_plugin import MuJoCoRobot
from physicalai_mujoco_plugin.multiple_pick_place import COLORS, CUBE_HALF_SIZE, RGBA, MultiplePickPlaceTask
from physicalai_mujoco_plugin.multiple_pick_place_demo import MultiplePickPlaceDemonstrator
from physicalai_mujoco_plugin.profiles import SO101_PROFILE
from physicalai_mujoco_plugin.scene_registry import check_arm_count, get_reset_fn, get_scene, list_scenes_for
from physicalai_mujoco_plugin.studio_catalog import list_catalog_entries
from physicalai_mujoco_plugin.viewer import ViewerService
from physicalai_mujoco_plugin.viser_controls import _episode_markdown


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return get_scene("multiple_pick_place").load_model()


@pytest.fixture
def scene(model: mujoco.MjModel) -> tuple[mujoco.MjModel, mujoco.MjData, MultiplePickPlaceTask]:
    data = mujoco.MjData(model)
    task = get_reset_fn("multiple_pick_place")
    assert isinstance(task, MultiplePickPlaceTask)
    task(model, data, np.random.default_rng(1))
    return model, data, task


def test_offered_for_one_so101_in_cli_and_studio() -> None:
    assert "multiple_pick_place" in list_scenes_for(SO101_PROFILE, 1)
    assert "multiple_pick_place" not in list_scenes_for(SO101_PROFILE, 2)
    with pytest.raises(ValueError, match="not 2"):
        check_arm_count(get_scene("multiple_pick_place"), SO101_PROFILE, 2)
    offered = {
        len(entry.prefixes): [scene.id for scene in entry.simulation_launch().scenes]
        for entry in list_catalog_entries()
        if entry.profile.name == "so101"
    }
    assert "multiple_pick_place" in offered[1]
    assert "multiple_pick_place" not in offered[2]


def test_reset_is_seeded_and_samples_both_colours_and_sides(scene: tuple) -> None:
    model, data, task = scene
    colors, sides, poses = set(), set(), set()
    for seed in range(40):
        rng = np.random.default_rng(seed)
        task(model, data, rng)
        first = (task.color, data.qpos.copy(), model.body_pos.copy())
        task(model, data, np.random.default_rng(seed))
        assert task.color == first[0]
        np.testing.assert_array_equal(data.qpos, first[1])
        np.testing.assert_array_equal(model.body_pos, first[2])
        np.testing.assert_allclose(model.geom_rgba[model.geom("cube").id], RGBA[task.color])
        colors.add(task.color)
        sides.add(float(data.xpos[model.body("target_red").id, 1]))
        poses.add(tuple(data.joint("block1:joint").qpos))
        assert not task.evaluate(model, data).success
        for color in COLORS:
            geom = model.geom(f"target_{color}_disc")
            assert geom.rgba[3] > 0
            assert geom.contype == geom.conaffinity == 0
            separation = np.linalg.norm(
                data.xpos[model.body(f"target_{color}").id, :2] - data.xpos[model.body("block1").id, :2]
            )
            assert separation > 0.045 + np.sqrt(2) * CUBE_HALF_SIZE
    assert colors == set(COLORS)
    assert len(sides) == 2
    assert len(poses) == 40


def _place_cube(model: mujoco.MjModel, data: mujoco.MjData, color: str, *, dx: float = 0.0, z: float = 0.015) -> None:
    centre = data.xpos[model.body(f"target_{color}").id]
    data.joint("block1:joint").qpos[:] = (*(centre[:2] + [dx, 0.0]), z, 1.0, 0.0, 0.0, 0.0)
    data.joint("block1:joint").qvel[:] = 0
    mujoco.mj_forward(model, data)


def test_success_requires_matching_colour_full_containment_rest_and_floor_height(scene: tuple) -> None:
    model, data, task = scene
    wrong = next(color for color in COLORS if color != task.color)
    _place_cube(model, data, wrong)
    state = task.evaluate(model, data)
    assert state.on_target == wrong and not state.success
    _place_cube(model, data, task.color)
    assert task.evaluate(model, data).success
    _place_cube(model, data, task.color, dx=0.03)
    assert not task.evaluate(model, data).success  # centre in circle, corners outside
    _place_cube(model, data, task.color, z=0.07)
    assert not task.evaluate(model, data).success
    _place_cube(model, data, task.color)
    data.joint("block1:joint").qvel[0] = 0.05
    assert not task.evaluate(model, data).success
    data.joint("block1:joint").qvel[:] = 0
    data.joint("block1:joint").qvel[5] = 0.5
    assert not task.evaluate(model, data).success


@pytest.mark.parametrize("overview", ["shoulder", "front"])
def test_camera_frames_both_circles(overview: str) -> None:
    scene = get_scene("multiple_pick_place")
    model = scene.load_model(overview=overview)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = model.camera("overview").id
    rotation = data.cam_xmat[camera].reshape(3, 3)
    for color in COLORS:
        centre = data.xpos[model.body(f"target_{color}").id]
        for dx, dy in ((-0.045, -0.045), (-0.045, 0.045), (0.045, -0.045), (0.045, 0.045)):
            point = (centre + [dx, dy, 0] - data.cam_xpos[camera]) @ rotation
            assert point[2] < 0
            # Even a square crop of the overview includes both circles.
            assert max(abs(point[:2])) < -point[2] * np.tan(np.radians(model.cam_fovy[camera] / 2))


@pytest.mark.parametrize("overview", ["shoulder", "front"])
def test_home_arm_does_not_hide_cube_or_circle_centres(overview: str) -> None:
    model = get_scene("multiple_pick_place").load_model(overview=overview)
    data = mujoco.MjData(model)
    task = get_reset_fn("multiple_pick_place")
    camera = model.camera("overview").id
    for seed in range(12):
        task(model, data, np.random.default_rng(seed))
        for name in ("cube", "target_red_disc", "target_green_disc"):
            geom = model.geom(name).id
            goal = data.geom_xpos[geom].copy()
            goal[2] += CUBE_HALF_SIZE if name == "cube" else 0.001
            ray = goal - data.cam_xpos[camera]
            ray /= np.linalg.norm(ray)
            hit = np.array([-1], dtype=np.int32)
            mujoco.mj_ray(model, data, data.cam_xpos[camera], ray, None, True, -1, hit)
            assert hit[0] == geom, (seed, name, model.geom(int(hit[0])).name)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("mode", ["drive", "leader"])
def test_contact_driven_episode(scene: tuple, seed: int, mode: str) -> None:
    model, data, task = scene
    task(model, data, np.random.default_rng(seed))
    demo = MultiplePickPlaceDemonstrator(model, task)
    cube = model.body("block1").id
    previous = data.xpos[cube].copy()
    maximum_jump = 0.0
    closed = False
    for _ in range(1200):
        before = data.ctrl.copy()
        targets = demo.step(data, 0.02, apply=mode == "drive")
        if mode == "leader":
            np.testing.assert_array_equal(data.ctrl, before)
            data.ctrl[demo._actuators] = targets
        assert np.isfinite(targets).all()
        assert np.all(targets >= model.actuator_ctrlrange[demo._actuators, 0])
        assert np.all(targets <= model.actuator_ctrlrange[demo._actuators, 1])
        closed |= targets[-1] < 0
        for _ in range(10):
            mujoco.mj_step(model, data)
        maximum_jump = max(maximum_jump, float(np.linalg.norm(data.xpos[cube] - previous)))
        previous = data.xpos[cube].copy()
        if demo.status()["outcome"] != "running":
            break
    assert demo.status()["outcome"] == "success", demo.status()
    assert task.evaluate(model, data).success
    assert closed
    assert maximum_jump < 0.02
    assert data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0


@pytest.fixture
def robot() -> Iterator[MuJoCoRobot]:
    robot = MuJoCoRobot("so101", scene="multiple_pick_place", cameras=[], http_port=0, seed=3)
    robot.connect()
    robot.get_observation()
    try:
        yield robot
    finally:
        robot.disconnect()


def test_studio_records_two_normalized_virtual_leader_episodes(robot: MuJoCoRobot) -> None:
    book = robot._automation.book
    assert book.info().supported
    assert book.info().options == []
    helper = robot._episode_auto_reset
    helper.set_dwell(0.0)  # Studio must suspend even an immediate scene reset.
    for seed in (1, 0):  # red and green, opposite circle assignments
        robot._set_seed(seed)
        record = book.create(EpisodeRequest())
        for _ in range(20):
            robot._automation.read_leader()
            robot.get_observation()
            if book.get(record.id).phase == "ready":
                break
        ready = book.get(record.id)
        assert ready.phase == "ready"
        assert ready.task == robot._sim.on_reset.instruction
        pose = robot._sim.data.qpos.copy()
        for _ in range(5):
            robot.send_action(np.zeros(6, dtype=np.float32))
            robot.get_observation()
        np.testing.assert_allclose(robot._sim.data.qpos[-6:-1], pose[-6:-1], atol=0.02)
        book.begin(record.id)
        for _ in range(1600):
            sample = robot._automation.read_leader()
            assert sample["episode_id"] == record.id
            assert sample["unit"] == "normalized"
            robot.send_action(np.array(sample["joint_positions"], dtype=np.float32))
            robot.get_observation()
            ended = book.get(record.id)
            if ended.phase == "ended":
                break
        assert ended.outcome == "success", (ended, robot._automation.status())
        assert ended.clean
        assert helper.status()["episode_count"] == 0
        assert helper.active and helper.dwell_s == 0.0


def test_stalled_without_follower_and_manual_reset_aborts(robot: MuJoCoRobot) -> None:
    book = robot._automation.book
    record = book.create(EpisodeRequest())
    for _ in range(10):
        robot.get_observation()
        if book.get(record.id).phase == "ready":
            break
    book.begin(record.id)
    for _ in range(900):
        robot._automation.read_leader()
        robot.get_observation()  # deliberately no follower actions
        ended = book.get(record.id)
        if ended.phase == "ended":
            break
    assert ended.outcome == "stalled", ended
    record = book.create(EpisodeRequest())
    robot.get_observation()
    robot._reset()
    assert book.get(record.id).outcome == "aborted"


def test_viewer_rebuilds_baked_cube_colour_only_when_changed() -> None:
    viewer = object.__new__(ViewerService)
    viewer._model = Mock(geom_rgba=np.array([[1.0, 0.0, 0.0, 1.0]]))
    viewer._visual_rgba = viewer._model.geom_rgba.copy()
    viewer.scene = Mock()
    viewer.scene._fixed_geom_handles = {}
    viewer.scene._fixed_site_handles = {}
    viewer.ghost = None
    viewer._sync_failed = False
    viewer._sync_viser(Mock())
    viewer.scene.rebuild_visual_handles.assert_not_called()
    viewer._model.geom_rgba[:] = [0.0, 1.0, 0.0, 1.0]
    viewer._sync_viser(Mock())
    viewer._sync_viser(Mock())
    viewer.scene.rebuild_visual_handles.assert_called_once()
    assert not viewer._sync_failed


def test_episode_panel_shows_colour_matching_instruction(robot: MuJoCoRobot) -> None:
    instruction = robot._sim.on_reset.instruction
    assert instruction in _episode_markdown(robot._episode_auto_reset.status())


def test_unreachable_cube_fails_without_teleporting_and_requests_one_reset(scene: tuple) -> None:
    model, data, task = scene
    data.joint("block1:joint").qpos[:3] = (0.7, 0.0, CUBE_HALF_SIZE)
    mujoco.mj_forward(model, data)
    pose = data.joint("block1:joint").qpos.copy()
    demo = MultiplePickPlaceDemonstrator(model, task)
    for _ in range(90):
        demo.step(data, 0.02, apply=False)
        data.time += 0.02
    assert demo.status()["outcome"] == "failed"
    assert "No reachable" in demo.status()["failure"]
    np.testing.assert_array_equal(data.joint("block1:joint").qpos, pose)
    assert demo.take_reset_request()
    assert not demo.take_reset_request()


def test_scene_auto_reset_and_pause_controls(robot: MuJoCoRobot) -> None:
    helper = robot._episode_auto_reset
    task = robot._sim.on_reset
    helper.set_dwell(0.1)
    helper.set_active(False)
    _place_cube(robot._sim.model, robot._sim.data, task.color)
    for _ in range(20):
        robot.get_observation()
    assert helper.status()["success"]
    assert helper.status()["episode_count"] == 0
    helper.set_active(True)
    for _ in range(20):
        robot.get_observation()
        if helper.status()["episode_count"]:
            break
    assert helper.status()["episode_count"] == 1
    assert not helper.status()["success"]


def test_scene_switch_clears_the_colour_matching_task(robot: MuJoCoRobot) -> None:
    record = robot._automation.book.create(EpisodeRequest())
    robot.get_observation()
    assert robot._switch_to_scene("single_pick_place")
    assert robot._automation.book.get(record.id).outcome == "aborted"
    assert not robot._automation.book.info().supported
    assert robot._automation._pick_place_task is None
    assert robot._automation._pick_place_episode is None
    assert robot._switch_to_scene("multiple_pick_place")
    assert robot._automation.book.info().supported
