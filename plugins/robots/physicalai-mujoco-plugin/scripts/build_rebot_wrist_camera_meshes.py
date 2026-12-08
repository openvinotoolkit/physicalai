# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build the reBot B601's wrist camera meshes from Seeed's ``reBot-DevArm``.

The ``rebot_b601`` profile carries an Intel RealSense D405 on Seeed's D405 / 305 mount
(``profiles/rebot_b601.py``), as ``Rebot_Arm_description/Camera/urdf/d405.urdf`` assembles them:

- ``Camera/meshes/mounts/D405_305_Mount.stl``: the printed mount (CERN-OHL-W-2.0, Seeed-Projects);
- ``Camera/meshes/realsense/d405.stl``: the camera body (Apache-2.0, realsense-ros).

This script writes them to ``urdf/rebot_b601/assets/`` in MuJoCo's binary MSH format, in metres and
in their own frames (the URDF links' visual frames); it needs only numpy. Run it from the package
directory on a checkout of ``reBot-DevArm`` at the commit below::

    git clone https://github.com/Seeed-Projects/reBot-DevArm ~/reBot-DevArm
    git -C ~/reBot-DevArm checkout 09cfa74a4b77ab00af4c291f483de755e4046075
    python scripts/build_rebot_wrist_camera_meshes.py ~/reBot-DevArm
"""  # noqa: INP001

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "urdf" / "rebot_b601" / "assets"
SOURCE_COMMIT = "09cfa74a4b77ab00af4c291f483de755e4046075"
MESHES = {
    "d405_mount": (
        "Rebot_Arm_description/Camera/meshes/mounts/D405_305_Mount.stl",
        "8f3b8ebbb55b1376c4d3341562ffde0bfc3ccf9dabdce2e233d8b5bd999ee276",
    ),
    "d405": (
        "Rebot_Arm_description/Camera/meshes/realsense/d405.stl",
        "a248f41149d12b28311829feecbe7a80cf1481fd05e0f5df2c4c7ecd556edd48",
    ),
}
"""Output name: path in the checkout and its SHA-256 (as ``Camera/source.json`` records it)."""


def read_binary_stl(path: Path) -> np.ndarray:
    """Return the triangles of a binary STL, ``(n, 3, 3)`` float64 in the file's units.

    Raises:
        ValueError: If the file is not a binary STL.
    """
    data = path.read_bytes()
    count = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    if len(data) != 84 + 50 * count:
        msg = f"{path} is not a binary STL"
        raise ValueError(msg)
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    return np.frombuffer(data, dtype=record, count=count, offset=84)["vertices"].astype(np.float64)


def write_msh(triangles: np.ndarray, path: Path) -> tuple[int, int]:
    """Write triangles as MuJoCo's MSH, shared vertices merged at 0.01 mm.

    Returns:
        The vertex and face counts written.
    """
    grid = np.round(triangles.reshape(-1, 3) * 1e5).astype(np.int64)
    unique, inverse = np.unique(grid, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    header = np.array([len(unique), 0, 0, len(faces)], dtype="<i4")
    path.write_bytes(header.tobytes() + (unique / 1e5).astype("<f4").tobytes() + faces.astype("<i4").tobytes())
    return len(unique), len(faces)


def main() -> None:
    """Convert the meshes of a ``reBot-DevArm`` checkout."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkout", type=Path, help=f"reBot-DevArm at {SOURCE_COMMIT}")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (relative, sha256) in MESHES.items():
        source = args.checkout / relative
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != sha256:
            msg = f"{source} has SHA-256 {digest}, expected {sha256}: check out {SOURCE_COMMIT}"
            raise SystemExit(msg)
        vertices, faces = write_msh(read_binary_stl(source) * 0.001, OUT / f"{name}.msh")
        print(f"{name}.msh: {vertices} vertices, {faces} faces")  # noqa: T201


if __name__ == "__main__":
    main()
