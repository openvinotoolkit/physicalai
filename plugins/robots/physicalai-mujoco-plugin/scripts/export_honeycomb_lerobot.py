# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export generated honeycomb_two_blocks episodes to a LeRobot dataset shaped like the real one.

Reads a folder written by ``generate_honeycomb_demos.py`` and writes the accepted episodes, the
configurations interleaved, with exactly the real B601-RS dataset's features: ``observation.state``
and ``action`` (7 channels, driver degrees, the real names and order), ``observation.images.overview``
and ``observation.images.wrist`` (640x480 video), at 30 fps, one task. Privileged simulation data
(block poses, the configuration, the randomisation, outcomes) stays out of the features: it goes to
``meta/honeycomb_episodes.jsonl``, one line per episode, and ``meta/honeycomb_generation.json``.

Needs ``lerobot`` (>= 0.4, dataset format v3.0) and ``av`` but not MuJoCo, e.g. the Physical AI
Studio library venv::

    /path/to/physical-ai-studio/library/.venv/bin/python \\
        plugins/robots/physicalai-mujoco-plugin/scripts/export_honeycomb_lerobot.py \\
        out/honeycomb_debug out/lerobot/honeycomb_sim_debug --repo-id local/honeycomb-sim-debug

``--max-per-configuration`` exports fewer episodes than were generated (a subset for scaling runs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CAMERAS = ("overview", "wrist")


def features(channel_names: list[str], width: int, height: int) -> dict[str, dict[str, object]]:
    """Return the real dataset's features.

    Returns:
        The LeRobot feature specification.
    """
    vector = {"dtype": "float32", "shape": (len(channel_names),), "names": list(channel_names)}
    image = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
    return {
        "observation.state": dict(vector),
        "action": dict(vector),
        **{f"observation.images.{camera}": dict(image) for camera in CAMERAS},
    }


def accepted_episodes(source: Path, limit: int | None) -> list[tuple[str, int]]:
    """Return ``(configuration, attempt)`` of the accepted episodes, configurations interleaved.

    Returns:
        The episodes in export order.

    Raises:
        FileNotFoundError: If the generation has not finished (no ``accepted.json``).
    """
    path = source / "accepted.json"
    if not path.exists():
        msg = f"{path} is missing: run (or resume) the generation to completion first"
        raise FileNotFoundError(msg)
    accepted = {config: indices[:limit] for config, indices in json.loads(path.read_text(encoding="utf-8")).items()}
    order = []
    for rank in range(max((len(v) for v in accepted.values()), default=0)):
        order += [(config, indices[rank]) for config, indices in accepted.items() if rank < len(indices)]
    return order


def decode(path: Path) -> list[np.ndarray]:
    """Return every frame of a video as RGB arrays."""
    import av  # noqa: PLC0415

    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def main() -> None:
    """Parse the command line and export."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="generation folder")
    parser.add_argument("target", type=Path, help="new dataset folder")
    parser.add_argument("--repo-id", required=True, help="dataset id, e.g. user/honeycomb-sim-1000")
    parser.add_argument("--max-per-configuration", type=int)
    args = parser.parse_args()

    generation = json.loads((args.source / "generation.json").read_text(encoding="utf-8"))
    settings = generation["settings"]
    held_out = {"".join(sorted(c.split("+"))) for c in generation["plan"]["held_out"]}
    episodes = accepted_episodes(args.source, args.max_per_configuration)
    leaked = sorted({config for config, _ in episodes if "".join(sorted(config.split("+"))) in held_out})
    if leaked:
        msg = f"refusing to export held-out configurations {leaked} into a dataset"
        raise SystemExit(msg)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(generation["fps"]),
        features=features(generation["channel_names"], settings["width"], settings["height"]),
        root=args.target,
        robot_type=generation["robot_type"],
        use_videos=True,
    )
    lines = []
    for episode_index, (config, attempt) in enumerate(episodes):
        folder = args.source / "attempts" / config.replace("+", "") / f"{attempt:05d}"
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        arrays = np.load(folder / "data.npz")
        videos = {camera: decode(folder / f"{camera}.mp4") for camera in CAMERAS}
        count = len(arrays["state"])
        if any(len(frames) != count for frames in videos.values()):
            msg = f"{folder}: {count} state frames but videos of {[len(v) for v in videos.values()]} frames"
            raise SystemExit(msg)
        for i in range(count):
            frame = {
                "observation.state": arrays["state"][i],
                "action": arrays["action"][i],
                "task": meta["task"],
                **{f"observation.images.{camera}": videos[camera][i] for camera in CAMERAS},
            }
            dataset.add_frame(frame)
        dataset.save_episode()
        lines.append({
            "episode_index": episode_index,
            "source": str(folder.relative_to(args.source)),
            **{key: meta[key] for key in ("configuration", "first_pick", "second_pick", "seed", "duration_s")},
            "outcome": meta["outcome"],
            "variation": meta["variation"],
            "calibration": meta["calibration"],
            "versions": meta["versions"],
        })
        print(f"episode {episode_index}: {config} attempt {attempt}, {count} frames")  # noqa: T201
    dataset.finalize()
    meta_dir = args.target / "meta"
    with (meta_dir / "honeycomb_episodes.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(line) + "\n" for line in lines)
    (meta_dir / "honeycomb_generation.json").write_text(json.dumps(generation, indent=1), encoding="utf-8")
    print(f"{len(lines)} episodes written to {args.target}")  # noqa: T201


if __name__ == "__main__":
    main()
