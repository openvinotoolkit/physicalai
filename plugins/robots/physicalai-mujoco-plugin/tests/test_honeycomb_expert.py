# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The honeycomb expert, evaluator, randomisation and calibration, headless and without rendering."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from physicalai_mujoco_plugin.honeycomb import CONFIGURATIONS, training_configurations
from physicalai_mujoco_plugin.honeycomb.calibration import Calibration
from physicalai_mujoco_plugin.honeycomb.generate import (
    CHANNEL_NAMES,
    EpisodeRunner,
    GenerationPlan,
    RunnerSettings,
    attempt_seed,
    generate,
)
from physicalai_mujoco_plugin.honeycomb.randomise import Randomisation, expert_config

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def runner() -> EpisodeRunner:
    sim = EpisodeRunner(Calibration.load(), RunnerSettings(render=False))
    yield sim
    sim.close()


@pytest.mark.parametrize("configuration", training_configurations())
def test_the_expert_completes_every_training_configuration(runner: EpisodeRunner, configuration: str) -> None:
    meta = runner.run(configuration, attempt_seed(0, configuration, 0), Randomisation.nominal())
    assert meta["success"], meta["outcome"]["details"]
    outcome = meta["outcome"]
    assert outcome["pick_order"] == list(configuration.split("+"))
    assert outcome["grasped"] == [True, True]
    assert outcome["placed"] == [True, True]
    assert 10.0 < meta["duration_s"] < 40.0  # noqa: PLR2004 - the real episodes take 14-24 s


def test_the_expert_succeeds_under_the_default_randomisation(runner: EpisodeRunner) -> None:
    results = [runner.run("B+C", attempt_seed(1, "B+C", j), Randomisation())["success"] for j in range(3)]
    assert sum(results) >= 2  # noqa: PLR2004


def test_a_wrong_configuration_is_reported(runner: EpisodeRunner) -> None:
    runner_meta = runner.run("A+B", 5, Randomisation.nominal())
    assert runner_meta["success"]
    # The expert checks what it finds against the configuration it was given.
    from physicalai_mujoco_plugin.honeycomb.expert import HoneycombExpert  # noqa: PLC0415

    model, data = runner.model, runner.data
    from physicalai_mujoco_plugin.honeycomb import place_blocks  # noqa: PLC0415

    place_blocks(model, data, np.random.default_rng(0), ("C", "D"))
    expert = HoneycombExpert(model, data, 1 / 30, expected=("A", "B"))
    assert expert.step() is None
    assert expert.failure is not None
    assert expert.failure.category == "wrong_target"


def test_episodes_repeat_for_a_seed(runner: EpisodeRunner) -> None:
    first = runner.run("C+D", 11, Randomisation())
    second = runner.run("C+D", 11, Randomisation())
    assert first["variation"] == second["variation"]
    assert first["frames"] == second["frames"]


def test_the_nominal_preset_varies_only_the_blocks() -> None:
    variation = Randomisation.nominal().sample(np.random.default_rng(0))
    assert variation["robot"]["initial_offsets_deg"] == [0.0] * 6
    assert variation["visual"]["exposure"] == 1.0  # noqa: RUF069
    assert expert_config(variation) == expert_config(Randomisation.nominal().sample(np.random.default_rng(1)))
    assert variation["objects"]["max_offset"] > 0


def test_a_randomisation_file_overrides_the_preset(tmp_path: Path) -> None:
    path = tmp_path / "narrow.yaml"
    path.write_text("base: nominal\nobjects:\n  max_offset: 0.004\ntrajectory:\n  speed_scale: [0.9, 1.1]\n")
    randomisation = Randomisation.preset(str(path))
    assert randomisation.objects.max_offset == 0.004  # noqa: RUF069
    assert randomisation.trajectory.speed_scale == (0.9, 1.1)
    path.write_text("objects:\n  colour: 1\n")
    with pytest.raises(ValueError, match="Unknown objects fields"):
        Randomisation.preset(str(path))


def test_the_calibration_matches_the_scene(runner: EpisodeRunner) -> None:
    calibration = Calibration.load()
    model = runner.model
    np.testing.assert_allclose(model.body("honeycomb").pos[:2], calibration.board_xy, atol=1e-6)
    np.testing.assert_allclose(model.geom_size[model.body("block_a").geomadr[0]] * 2000, calibration.block_size_mm)
    assert len(calibration.digest()) == 12  # noqa: PLR2004


def test_the_recorded_channels_are_the_real_datasets(runner: EpisodeRunner) -> None:
    assert tuple(name + ".pos" for name in runner.channels.names) == CHANNEL_NAMES


def test_generation_keeps_the_held_out_configuration_out(tmp_path: Path) -> None:
    plan = GenerationPlan(episodes_per_configuration=1, configurations=CONFIGURATIONS)
    with pytest.raises(ValueError, match="held out"):
        generate(tmp_path, plan, RunnerSettings(render=False))


def test_generation_resumes_and_accepts_the_first_successes(tmp_path: Path) -> None:
    plan = GenerationPlan(episodes_per_configuration=1, configurations=("B+D",), randomisation="nominal")
    settings = RunnerSettings(render=False)
    summary = generate(tmp_path, plan, settings)
    assert summary["configurations"]["B+D"]["accepted"] == [0]
    meta = json.loads((tmp_path / "attempts" / "BD" / "00000" / "meta.json").read_text())
    assert meta["seed"] == attempt_seed(0, "B+D", 0)
    again = generate(tmp_path, plan, settings)
    assert again["attempts"] == 1
    with pytest.raises(ValueError, match="different generation"):
        generate(tmp_path, GenerationPlan(1, ("B+D",), randomisation="default"), settings)
