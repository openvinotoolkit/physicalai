# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate honeycomb_two_blocks demonstrations headlessly with the scripted expert.

Examples (from the repository root, in the venv with the MuJoCo and reBot plugins)::

    # 10 episodes of each training configuration (A+C held out), default randomisation, 8 workers
    MUJOCO_GL=egl python plugins/robots/physicalai-mujoco-plugin/scripts/generate_honeycomb_demos.py \\
        out/honeycomb_debug --size debug --workers 8

    # One episode, with a side-by-side debug video and failed attempts kept
    MUJOCO_GL=egl python .../generate_honeycomb_demos.py out/check --episodes 1 --debug

    # An evaluation set of the held-out configuration
    MUJOCO_GL=egl python .../generate_honeycomb_demos.py out/heldout --episodes 30 \\
        --configurations A+C --allow-held-out

Interrupt it at any time and run the same command again to resume. Then export the accepted
episodes with ``export_honeycomb_lerobot.py``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    """Parse the command line and generate."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from physicalai_mujoco_plugin.honeycomb import CONFIGURATIONS, DEFAULT_HELD_OUT, training_configurations  # noqa: PLC0415
    from physicalai_mujoco_plugin.honeycomb.calibration import DEFAULT_CALIBRATION  # noqa: PLC0415
    from physicalai_mujoco_plugin.honeycomb.generate import (  # noqa: PLC0415
        DATASET_SIZES,
        GenerationPlan,
        RunnerSettings,
        generate,
    )

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="output folder; an existing one is resumed")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--size", choices=DATASET_SIZES, help="episodes per configuration: " + str(DATASET_SIZES))
    size.add_argument("--episodes", type=int, help="successful episodes per configuration")
    parser.add_argument(
        "--held-out",
        action="append",
        metavar="A+C",
        help=f"configuration kept out of training (repeatable; default {' '.join(DEFAULT_HELD_OUT)})",
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        metavar="X+Y",
        help=f"configurations to generate (default: all of {' '.join(CONFIGURATIONS)} not held out)",
    )
    parser.add_argument("--allow-held-out", action="store_true", help="allow generating held-out configurations")
    parser.add_argument("--randomisation", default="default", help="'nominal', 'default' or a YAML file")
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION), help="calibration YAML")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--dataset-version", default="v0")
    parser.add_argument("--max-attempts-factor", type=float, default=3.0)
    parser.add_argument("--no-render", action="store_true", help="skip the cameras (expert statistics only)")
    parser.add_argument("--keep-failed-video", action="store_true")
    parser.add_argument("--debug", action="store_true", help="also write debug.mp4 per attempt; keep failed videos")
    args = parser.parse_args()

    held_out = tuple(args.held_out or DEFAULT_HELD_OUT)
    plan = GenerationPlan(
        episodes_per_configuration=args.episodes or DATASET_SIZES[args.size or "debug"],
        configurations=tuple(args.configurations or training_configurations(held_out)),
        held_out=held_out,
        randomisation=args.randomisation,
        calibration=str(Path(args.calibration).resolve()),
        seed=args.seed,
        dataset_version=args.dataset_version,
        max_attempts_factor=args.max_attempts_factor,
    )
    settings = RunnerSettings(
        render=not args.no_render,
        keep_failed_video=args.keep_failed_video or args.debug,
        debug_video=args.debug,
    )
    summary = generate(args.out, plan, settings, workers=args.workers, allow_held_out=args.allow_held_out)
    print(json.dumps({k: v for k, v in summary.items() if k != "configurations"}, indent=1))  # noqa: T201
    for config, entry in summary["configurations"].items():
        print(  # noqa: T201
            f"{config}: {len(entry['accepted'])} accepted of {entry['attempts']} attempts, failures {entry['failures']}"
        )


if __name__ == "__main__":
    main()
