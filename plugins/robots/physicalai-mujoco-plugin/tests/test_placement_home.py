# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Placement autopilots finish at home before any automatic scene reset or recording end."""

from __future__ import annotations

import time

import numpy as np
import pytest
from physicalai_studio_plugin.autopilot import EpisodeRequest

from physicalai_mujoco_plugin.conveyor_demo import ARM_JOINTS
from physicalai_mujoco_plugin.profiles import SO101_PROFILE
from physicalai_mujoco_plugin.robot import MuJoCoRobot
from physicalai_mujoco_plugin.scene_registry import get_scene


@pytest.mark.parametrize("scene_id", ["bucket_sort", "multiple_pick_place"])
@pytest.mark.parametrize("mode", ["drive", "leader", "studio"])
def test_return_home_then_wait_before_reset_or_recording_end(scene_id: str, mode: str) -> None:
    robot = MuJoCoRobot("so101", scene=scene_id, cameras=[], http_port=0, seed=0)
    robot.connect()
    try:
        robot.get_observation()
        task = robot._sim.on_reset
        demo = robot._automation.autopilot.demonstrator
        if scene_id == "bucket_sort":
            task.set_allowed_pairs([("resistor", "black")])
            demo._rng = np.random.default_rng(0)
            robot._reset()
        model, data = robot._sim.model, robot._sim.data
        home_pose = dict(get_scene(scene_id).home_pose(1, SO101_PROFILE))
        home = np.array([home_pose[name] for name in ARM_JOINTS])
        addresses = np.array([int(model.jnt_qposadr[model.joint(name).id]) for name in ARM_JOINTS])
        helper = robot._episode_auto_reset
        assert helper.dwell_s == 5.0
        helper.set_dwell(2.0 if mode == "studio" else 0.5)
        book = robot._automation.book
        record = book.create(EpisodeRequest()) if mode == "studio" else None
        if record is None:
            robot._automation.set_autopilot(mode)
        deadline = time.monotonic() + 120.0
        returned_at = None
        saw_return = saw_placement_before_home = False
        generation = task.reset_count
        for _ in range(6000):
            assert time.monotonic() < deadline, robot._automation.status()
            before = float(data.time)
            if mode != "drive":
                sample = robot._automation.read_leader()
                robot.send_action(np.asarray(sample["joint_positions"], dtype=np.float32))
            robot.get_observation()
            if record is not None:
                episode = book.get(record.id)
                if episode.phase == "ready":
                    generation = task.reset_count
                    book.begin(record.id)
                if episode.phase == "preparing":
                    continue
                if episode.phase == "ended":
                    assert episode.outcome == "success", episode
                    assert returned_at is not None
                    held = before - returned_at
                    assert held < 0.5  # the recording ends as soon as the arm is home, not after a dwell
                    np.testing.assert_allclose(data.qpos[addresses], home, atol=0.02)
                    assert task.reset_count == generation
                    break
            elif task.reset_count != generation:
                assert returned_at is not None
                assert before - returned_at >= helper.dwell_s - 0.04
                break
            saw_return |= demo.phase == "return"
            if returned_at is None:
                assert helper.status()["countdown_s"] is None
                if task.evaluate(model, data).success and demo.phase in {"release", "retreat", "return"}:
                    saw_placement_before_home = True
                    assert demo.status()["outcome"] == "running"
                if demo.status()["outcome"] == "success":
                    returned_at = float(data.time)
                    np.testing.assert_allclose(data.qpos[addresses], home, atol=0.02)
            assert task.reset_count == generation
        else:
            pytest.fail(f"No home hold completed: {robot._automation.status()}")
        assert saw_return
        assert saw_placement_before_home
        assert returned_at is not None
    finally:
        robot.disconnect()
