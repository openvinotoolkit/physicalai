# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The honeycomb_two_blocks scene: a reBot B601 twin of a real HiveBoard setup (no display)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from physicalai_mujoco_plugin.honeycomb import (
    BLOCKS,
    CENTRE_SLOT,
    CONFIGURATIONS,
    SLOT_SITES,
    SLOTS,
    blocks_placed,
    parse_configuration,
    pick_order,
    training_configurations,
)
from physicalai_mujoco_plugin.robot import MuJoCoRobot
from physicalai_mujoco_plugin.scene_registry import get_scene, list_scenes_naming


@pytest.fixture(scope="module")
def robot() -> MuJoCoRobot:
    sim = MuJoCoRobot("rebot_b601", scene="honeycomb_two_blocks", cameras=[], http_port=0, seed=3)
    sim.connect()
    yield sim
    sim.disconnect()


def _reset(robot: MuJoCoRobot, seed: int) -> tuple[object, object]:
    robot._set_seed(seed)
    robot._reset()
    robot._set_seed(None)
    return robot._sim.model, robot._sim.data


def _settle(model: object, data: object, seconds: float) -> None:
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def _half_height(model: object, block: str) -> float:
    return float(model.geom_size[model.body(block).geomadr[0]][2])


def test_only_the_rebot_runs_the_scene() -> None:
    assert get_scene("honeycomb_two_blocks").robots == ("rebot_b601",)
    assert "honeycomb_two_blocks" in list_scenes_naming("rebot_b601")
    assert "honeycomb_two_blocks" not in list_scenes_naming("so101")


def test_the_cameras_match_the_real_dataset(robot: MuJoCoRobot) -> None:
    model = robot._sim.model
    assert {model.camera(i).name for i in range(model.ncam)} >= {"overview", "wrist"}


@pytest.mark.parametrize("seed", range(6))
def test_a_reset_puts_the_arm_at_rest_and_the_blocks_in_two_outer_slots(robot: MuJoCoRobot, seed: int) -> None:
    model, data = _reset(robot, seed)
    for i in range(1, 7):
        assert data.joint(f"joint{i}").qpos[0] == pytest.approx(0.0, abs=1e-9)
    _settle(model, data, 0.5)
    cells = np.array([data.site(SLOT_SITES[slot]).xpos[:2] for slot in SLOTS])
    taken = set()
    for block in BLOCKS:
        pos = data.body(block).xpos
        distance = np.linalg.norm(cells - pos[:2], axis=1)
        assert distance.min() < 0.015, block  # noqa: PLR2004 - within the offset, after settling
        taken.add(int(distance.argmin()))
        assert pos[2] == pytest.approx(_half_height(model, block), abs=0.001), block  # on the table inside the lip
        assert np.linalg.norm(data.body(block).cvel) < 1e-2, block  # noqa: PLR2004
    assert len(taken) == len(BLOCKS)
    assert not blocks_placed(data)


def test_blocks_dropped_on_the_key_base_count_as_placed(robot: MuJoCoRobot) -> None:
    model, data = _reset(robot, 0)
    centre = data.site(CENTRE_SLOT).xpos
    for k, block in enumerate(BLOCKS):
        joint = model.joint(f"{block}:joint")
        adr = int(joint.qposadr[0])
        data.qpos[adr : adr + 3] = [centre[0] + (k - 0.5) * 0.03, centre[1], 0.05]
    mujoco.mj_forward(model, data)
    _settle(model, data, 1.0)
    for block in BLOCKS:
        assert data.body(block).xpos[2] == pytest.approx(0.010 + _half_height(model, block), abs=0.0015), block
    assert blocks_placed(data)


@pytest.mark.parametrize(
    ("cells", "first"),
    [
        # (x, y) of two blocks' cells as laid out in the real setup, and which the real episodes picked first.
        (((0.404, -0.060), (0.318, -0.060)), 0),
        (((0.405, 0.090), (0.318, -0.060)), 0),
        (((0.318, 0.090), (0.318, -0.060)), 0),
        (((0.318, 0.090), (0.404, -0.060)), 0),
        (((0.318, 0.090), (0.405, 0.090)), 1),
    ],
)
def test_the_pick_order_follows_the_real_episodes(cells: tuple[tuple[float, float], ...], first: int) -> None:
    assert pick_order(np.array(cells))[0] == first


def test_the_slots_are_labelled_in_pick_priority(robot: MuJoCoRobot) -> None:
    _, data = _reset(robot, 0)
    cells = np.array([data.site(SLOT_SITES[slot]).xpos[:2] for slot in SLOTS])
    assert list(pick_order(cells)) == [0, 1, 2, 3]


def test_configurations_and_the_held_out_split() -> None:
    assert CONFIGURATIONS == ("A+B", "A+C", "A+D", "B+C", "B+D", "C+D")
    assert parse_configuration("c+a") == ("A", "C")
    assert training_configurations() == ("A+B", "A+D", "B+C", "B+D", "C+D")
    assert training_configurations(["B+D", "C+A"]) == ("A+B", "A+D", "B+C", "C+D")
    with pytest.raises(ValueError, match="two different slots"):
        parse_configuration("A+A")
