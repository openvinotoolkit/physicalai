# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001, T201

"""Replay one episode of a local LeRobot dataset on a running simulation (``POST /replay``).

The arm follows the recorded joint positions kinematically; free objects do not move. The dataset's
joint names and units must match the simulated robot's (``GET /health``).

    python scripts/replay_episode.py path/to/dataset --episode 0 [--url http://127.0.0.1:8080]

It needs pyarrow and numpy.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def episode_frames(dataset: Path, episode: int, key: str) -> list[list[float]]:
    """Return one episode's *key* column (``observation.state`` or ``action``) as rows of floats.

    Raises:
        SystemExit: If no data file holds the episode.
    """
    for path in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", key])
        index = table.column("episode_index").to_numpy()
        if (index == episode).any():
            values = np.stack(table.column(key).to_numpy(zero_copy_only=False)[index == episode])
            return values.astype(np.float64).round(3).tolist()
    msg = f"episode {episode} not found under {dataset / 'data'}"
    raise SystemExit(msg)


def main() -> None:
    """Send the chosen episode to the simulation and print its answer."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="local LeRobot v3 dataset folder (meta/ and data/)")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="the simulation's HTTP server")
    parser.add_argument("--key", default="observation.state", choices=("observation.state", "action"))
    args = parser.parse_args()

    fps = json.loads((args.dataset / "meta" / "info.json").read_text())["fps"]
    frames = episode_frames(args.dataset, args.episode, args.key)
    body = json.dumps({"joint_positions": frames, "fps": fps}).encode()
    request = urllib.request.Request(f"{args.url}/replay", body, {"Content-Type": "application/json"})  # noqa: S310
    with urllib.request.urlopen(request) as response:  # noqa: S310 - a local simulation the user names
        print(response.read().decode())


if __name__ == "__main__":
    main()
