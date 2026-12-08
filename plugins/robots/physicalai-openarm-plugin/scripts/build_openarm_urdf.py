# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build the OpenArm v2 URDFs and meshes in ``urdf/openarm/`` from Enactic's ``openarm-mujoco`` model.

The source is ``v2/openarm_bimanual.xml`` and its visual meshes in the ``openarm-mujoco`` 2.3.0
source archive on PyPI (Apache-2.0, Copyright 2026 Enactic, Inc.), the same model the MuJoCo
plugin's OpenArm twin runs, whose joints the real arms' readings drive as
``radians(degrees)``. Each MJCF body becomes a link and each hinge a ``revolute`` joint with the
MJCF's axis, range and actuator force range; body and geom poses carry over unchanged, so the
URDF's forward kinematics are the twin's.

Visuals: every visual geom is one binary STL, decimated, coloured by its MJCF material. The left
arm's meshes are mirrored copies (the MJCF mirrors them with ``scale="1 -1 1"``), written mirrored
so that no viewer has to handle a negative scale. There are no collision geometries; the URDFs are
for display.

The gripper: the driver reports the gripper motor in degrees, 0 (closed) to 65 (open) on the left
and 0 to -65 on the right. Each side has a virtual ``openarm_<side>_gripper_joint`` (``revolute``,
moving nothing) in those units, which Studio sets to ``radians(reading)`` like any revolute joint,
and both fingers ``mimic`` it with ``45 / 65`` as multiplier: the model's fingers turn 0 to 45
degrees (left; -45 right) from closed to open. That map is linear, like the MuJoCo plugin's.

Run it from the package directory with the source archive (its SHA-256 is checked):

    curl -LO https://files.pythonhosted.org/packages/d7/cf/d4ce0f428aef402af4adbdb0d2c22392b644c7d9853d066fb5652d757735/openarm_mujoco-2.3.0.tar.gz
    uv run --no-project --with trimesh==4.8.3 --with fast-simplification==0.2.0 --with numpy --with defusedxml \
        python scripts/build_openarm_urdf.py openarm_mujoco-2.3.0.tar.gz
"""  # noqa: INP001

from __future__ import annotations

import argparse
import hashlib
import io
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import quoteattr  # nosec B406 - escapes the attribute values written here

import numpy as np
import trimesh
from defusedxml.ElementTree import fromstring

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element  # nosec B405 - type annotations only

OUT = Path(__file__).resolve().parent.parent / "urdf" / "openarm"
SOURCE_SHA256 = "2e32cfac261d3f4dcbb5ebfa7e2ba2d7205dd5a9655798cff13170a0cf1b5339"
SOURCE_ROOT = "openarm_mujoco-2.3.0/v2"

GRIPPER_OPEN_DEG = 65.0
"""How far the gripper motor turns from closed to open (the driver's limits): +65 left, -65 right."""
FINGER_OPEN_DEG = 45.0
"""How far the model's fingers turn from closed to open: +45 degrees left, -45 right."""
GRIPPER_VELOCITY = 5.0
"""Gripper joint velocity limit, rad/s, as Enactic's ``openarm_description`` pinch gripper."""
ARM_VELOCITY = {1: 16.755, 2: 16.755, 3: 5.4454, 4: 5.4454, 5: 20.944, 6: 20.944, 7: 20.944}
"""Joint velocity limits, rad/s, from Enactic's ``openarm_description`` (``arm/openarm_v2.0``); the MJCF has none."""

MOUNT_HEIGHT = 0.335
"""Height of the shoulder frame above the URDF origin: the OpenArm Cell's, whose lifter holds the shoulders
335 mm above the table top at the bottom of its travel (the MuJoCo plugin's ``openarm_cell`` scene). The table
top is Studio's floor, so arms that hang straight down (all joints at zero) reach below it."""
LIFTER = ((0.0915, 0.062, 0.122), (-0.01575, 0.0, 0.0))
"""The Cell's lifter carriage, between the two arm bases: box size and centre in the shoulder frame."""
FACE_RATIO = 0.3
"""Share of each visual mesh's faces kept by decimation."""
MIN_FACES = 400
"""Meshes with fewer faces than this are kept whole."""

MATERIALS = {
    "matte_black": (0.247, 0.247, 0.247, 1.0),
    "pale_silver": (0.752941, 0.752941, 0.752941, 1.0),
    "metal_silver": (0.65, 0.65, 0.65, 1.0),
    "mount_grey": (0.35, 0.36, 0.38, 1.0),
}


@dataclass(frozen=True)
class Visual:
    """One visual geom: its STL (relative to the URDF), material and pose in the link."""

    mesh: str
    material: str
    pos: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class Body:
    """One MJCF body of an arm, with the hinge that moves it (if any)."""

    name: str
    parent: str | None
    pos: np.ndarray
    rotation: np.ndarray
    joint: str | None
    axis: np.ndarray | None
    joint_range: tuple[float, float] | None
    effort: float | None
    inertial: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None
    """Mass, centre of mass, principal axes (rotation) and principal moments."""
    visuals: tuple[Visual, ...]


def _vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    return np.array([float(value) for value in text.split()] if text else default, dtype=np.float64)


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) to a rotation matrix.

    Returns:
        The 3x3 rotation matrix.
    """
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_rpy(rotation: np.ndarray) -> tuple[float, float, float]:
    """Rotation matrix to URDF roll, pitch, yaw (fixed-axis x, y, z).

    Returns:
        Roll, pitch and yaw in radians.
    """
    pitch = math.asin(-max(-1.0, min(1.0, rotation[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:  # noqa: PLR2004
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:  # gimbal lock: put it all in yaw
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
    return roll, pitch, yaw


def _fmt(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _origin(pos: np.ndarray, rotation: np.ndarray | None = None) -> str:
    rpy = (0.0, 0.0, 0.0) if rotation is None else matrix_to_rpy(rotation)
    return f'<origin xyz="{" ".join(_fmt(v) for v in pos)}" rpy="{" ".join(_fmt(v) for v in rpy)}"/>'


class Source:
    """The hash-checked source archive's MJCF and meshes."""

    def __init__(self, archive: Path) -> None:
        """Open *archive* and check its SHA-256.

        Raises:
            ValueError: The archive is not the pinned ``openarm-mujoco`` 2.3.0 sdist.
        """
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != SOURCE_SHA256:
            msg = f"{archive} has SHA-256 {digest}, expected {SOURCE_SHA256} (openarm_mujoco-2.3.0.tar.gz)"
            raise ValueError(msg)
        self._tar = tarfile.open(archive, "r:gz")  # noqa: SIM115 - read for the whole build

    def read(self, relative: str) -> bytes:
        """Return the bytes of ``v2/<relative>``.

        Raises:
            FileNotFoundError: The archive has no such file.
        """
        member = self._tar.extractfile(f"{SOURCE_ROOT}/{relative}")
        if member is None:
            raise FileNotFoundError(relative)
        return member.read()


def parse_arm(root: Element, side: str) -> tuple[list[Body], dict[str, tuple[str, np.ndarray]]]:
    """Read one arm's bodies, from ``openarm_<side>_base_link`` down, and the meshes they use.

    Returns:
        The bodies, parents first, and the mesh assets by name: (file, scale).

    Raises:
        ValueError: The MJCF has no such arm.
    """
    meshes = {
        mesh.get("name", ""): (mesh.get("file", ""), _vec(mesh.get("scale"), (1.0, 1.0, 1.0)))
        for mesh in root.iter("mesh")
    }
    actuator_range: dict[str, float] = {}
    for joint in root.iter("joint"):
        if joint.get("actuatorfrcrange"):
            actuator_range[joint.get("name", "")] = float(joint.get("actuatorfrcrange", "0 0").split()[1])
    start = next((body for body in root.iter("body") if body.get("name") == f"openarm_{side}_base_link"), None)
    if start is None:
        msg = f"The MJCF has no openarm_{side}_base_link"
        raise ValueError(msg)
    bodies: list[Body] = []

    def walk(element: Element, parent: str | None) -> None:
        name = element.get("name", "")
        joints = element.findall("joint")
        joint = joints[0] if joints else None
        inertial = element.find("inertial")
        visuals = tuple(
            Visual(
                mesh=geom.get("mesh", ""),
                material=geom.get("material", "matte_black"),
                pos=_vec(geom.get("pos"), (0.0, 0.0, 0.0)),
                rotation=quat_to_matrix(_vec(geom.get("quat"), (1.0, 0.0, 0.0, 0.0))),
            )
            for geom in element.findall("geom")
            if geom.get("class") == "visual"
        )
        bodies.append(
            Body(
                name=name,
                parent=parent,
                pos=_vec(element.get("pos"), (0.0, 0.0, 0.0)),
                rotation=quat_to_matrix(_vec(element.get("quat"), (1.0, 0.0, 0.0, 0.0))),
                joint=None if joint is None else joint.get("name"),
                axis=None if joint is None else _vec(joint.get("axis"), (0.0, 0.0, 1.0)),
                joint_range=None if joint is None else tuple(_vec(joint.get("range"), (0.0, 0.0))),  # type: ignore[arg-type]
                effort=None if joint is None else actuator_range.get(joint.get("name", "")),
                inertial=None
                if inertial is None
                else (
                    float(inertial.get("mass", "0")),
                    _vec(inertial.get("pos"), (0.0, 0.0, 0.0)),
                    quat_to_matrix(_vec(inertial.get("quat"), (1.0, 0.0, 0.0, 0.0))),
                    _vec(inertial.get("diaginertia"), (0.0, 0.0, 0.0)),
                ),
                visuals=visuals,
            )
        )
        for child in element.findall("body"):
            walk(child, name)

    walk(start, None)
    return bodies, meshes


def build_mesh(source: Source, file: str, scale: np.ndarray, out: Path) -> tuple[int, int]:
    """Load one OBJ, scale (mirror) it, decimate it and write it as binary STL.

    Returns:
        The face counts before and after decimation.
    """
    loaded = trimesh.load(io.BytesIO(source.read(f"assets/{file}")), file_type="obj", force="mesh", process=False)
    mesh = trimesh.Trimesh(np.asarray(loaded.vertices), np.asarray(loaded.faces), process=True)
    mesh.merge_vertices()
    before = len(mesh.faces)
    if before > MIN_FACES:
        mesh = mesh.simplify_quadric_decimation(face_count=max(MIN_FACES, int(before * FACE_RATIO)))
    if np.prod(scale) < 0:
        # Mirror, then turn the faces back so their normals still point out.
        mesh = trimesh.Trimesh(np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces)[:, ::-1], process=True)
    else:
        mesh = trimesh.Trimesh(np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces), process=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out, file_type="stl")
    return before, len(mesh.faces)


class UrdfWriter:
    """Writes one URDF from arms parsed out of the MJCF."""

    def __init__(self, robot: str) -> None:
        """Start a URDF for robot *robot*."""
        self.robot = robot
        self.parts: list[str] = []

    def link(self, name: str, body: Body | None = None, extra_visuals: tuple[str, ...] = ()) -> None:
        """Add link *name*, with the visuals and inertial of *body*."""
        lines = [f"  <link name={quoteattr(name)}>"]
        if body is not None and body.inertial is not None:
            mass, com, axes, moments = body.inertial
            lines += [
                "    <inertial>",
                f"      {_origin(com, axes)}",
                f'      <mass value="{_fmt(mass)}"/>',
                f'      <inertia ixx="{moments[0]:.6g}" ixy="0" ixz="0" iyy="{moments[1]:.6g}" iyz="0"'
                f' izz="{moments[2]:.6g}"/>',
                "    </inertial>",
            ]
        for visual in () if body is None else body.visuals:
            lines += [
                "    <visual>",
                f"      {_origin(visual.pos, visual.rotation)}",
                f'      <geometry><mesh filename="meshes/{visual.mesh}.stl"/></geometry>',
                f"      <material name={quoteattr(visual.material)}/>",
                "    </visual>",
            ]
        lines += [*extra_visuals, "  </link>"]
        self.parts.append("\n".join(lines))

    def joint(
        self,
        name: str,
        kind: str,
        parent: str,
        child: str,
        origin: str,
        *,
        axis: np.ndarray | None = None,
        limit: tuple[float, float, float, float] | None = None,
        mimic: tuple[str, float] | None = None,
    ) -> None:
        """Add joint *name*; ``limit`` is (lower, upper, effort, velocity)."""
        lines = [
            f"  <joint name={quoteattr(name)} type={quoteattr(kind)}>",
            f"    {origin}",
            f"    <parent link={quoteattr(parent)}/>",
            f"    <child link={quoteattr(child)}/>",
        ]
        if axis is not None:
            lines.append(f'    <axis xyz="{" ".join(_fmt(v) for v in axis)}"/>')
        if limit is not None:
            lower, upper, effort, velocity = limit
            lines.append(
                f'    <limit lower="{_fmt(lower)}" upper="{_fmt(upper)}" effort="{_fmt(effort)}"'
                f' velocity="{_fmt(velocity)}"/>'
            )
        if mimic is not None:
            lines.append(f'    <mimic joint={quoteattr(mimic[0])} multiplier="{mimic[1]:.9f}" offset="0"/>')
        lines.append("  </joint>")
        self.parts.append("\n".join(lines))

    def text(self) -> str:
        """Return the URDF document."""
        materials = "\n".join(
            f'  <material name="{name}"><color rgba="{" ".join(_fmt(v) for v in rgba)}"/></material>'
            for name, rgba in MATERIALS.items()
        )
        header = (
            '<?xml version="1.0"?>\n'
            "<!-- Generated by scripts/build_openarm_urdf.py from openarm-mujoco 2.3.0 (v2/openarm_bimanual.xml),\n"
            "     Copyright 2026 Enactic, Inc., Apache-2.0. Do not edit by hand. -->\n"
            f"<robot name={quoteattr(self.robot)}>\n"
        )
        return header + materials + "\n" + "\n".join(self.parts) + "\n</robot>\n"


def _box(size: tuple[float, float, float], pos: tuple[float, float, float]) -> str:
    return (
        "    <visual>\n"
        f"      {_origin(np.array(pos))}\n"
        f'      <geometry><box size="{" ".join(_fmt(v) for v in size)}"/></geometry>\n'
        '      <material name="mount_grey"/>\n'
        "    </visual>"
    )


def add_arm(
    urdf: UrdfWriter,
    bodies: list[Body],
    side: str,
    *,
    prefix: str,
    parent: str,
    base_offset: np.ndarray,
) -> None:
    """Add one arm, its links and joints renamed from ``openarm_<side>_`` to *prefix*, under *parent*."""

    def rename(name: str) -> str:
        return prefix + name.removeprefix(f"openarm_{side}_")

    for index, body in enumerate(bodies):
        link = rename(body.name)
        urdf.link(link, body)
        parent_link = parent if body.parent is None else rename(body.parent)
        pos = body.pos + base_offset if body.parent is None else body.pos
        origin = _origin(pos, body.rotation)
        if body.joint is None:
            urdf.joint(f"{link}_fixed" if index else f"{prefix}mount_joint", "fixed", parent_link, link, origin)
            continue
        joint = rename(body.joint)
        lower, upper = body.joint_range or (0.0, 0.0)
        effort = body.effort or 0.0
        if "finger_joint" in joint:
            urdf.joint(
                joint,
                "revolute",
                parent_link,
                link,
                origin,
                axis=body.axis,
                limit=(lower, upper, effort, GRIPPER_VELOCITY),
                mimic=(f"{prefix}gripper_joint", FINGER_OPEN_DEG / GRIPPER_OPEN_DEG),
            )
            continue
        number = int(joint.rsplit("joint", 1)[1])
        urdf.joint(
            joint,
            "revolute",
            parent_link,
            link,
            origin,
            axis=body.axis,
            limit=(lower, upper, effort, ARM_VELOCITY[number]),
        )
        if number == 7:  # noqa: PLR2004 - the gripper hangs from the last arm link
            motor = f"{prefix}gripper_motor"
            urdf.link(motor)
            sign = 1.0 if side == "left" else -1.0
            opened = math.radians(GRIPPER_OPEN_DEG) * sign
            urdf.joint(
                f"{prefix}gripper_joint",
                "revolute",
                link,
                motor,
                _origin(np.zeros(3)),
                axis=np.array([1.0, 0.0, 0.0]),
                limit=(min(0.0, opened), max(0.0, opened), effort, GRIPPER_VELOCITY),
            )


def build(archive: Path, out: Path) -> None:
    """Write the meshes and the URDFs to *out*."""
    source = Source(archive)
    root = fromstring(source.read("openarm_bimanual.xml"))
    arms = {side: parse_arm(root, side) for side in ("left", "right")}

    total_before = total_after = 0
    for bodies, meshes in arms.values():
        for body in bodies:
            for visual in body.visuals:
                file, scale = meshes[visual.mesh]
                before, after = build_mesh(source, file, scale, out / "meshes" / f"{visual.mesh}.stl")
                total_before += before
                total_after += after
    print(f"meshes: {total_before} -> {total_after} faces")  # noqa: T201

    mount = np.array([0.0, 0.0, MOUNT_HEIGHT])
    size, centre = LIFTER

    bimanual = UrdfWriter("openarm_v2_bimanual")
    bimanual.link("base_link", extra_visuals=(_box(size, tuple(np.array(centre) + mount)),))
    for side, (bodies, _) in arms.items():
        add_arm(bimanual, bodies, side, prefix=f"openarm_{side}_", parent="base_link", base_offset=mount)
    (out / "openarm_bimanual.urdf").write_text(bimanual.text(), encoding="utf-8")

    for side, (bodies, _) in arms.items():
        single = UrdfWriter(f"openarm_v2_{side}")
        # The MJCF puts each arm's base 31 mm to its side of the shoulder frame; one arm hangs above the origin.
        shift = mount - bodies[0].pos
        single.link("base_link")
        add_arm(single, bodies, side, prefix="openarm_", parent="base_link", base_offset=shift)
        (out / f"openarm_{side}.urdf").write_text(single.text(), encoding="utf-8")


def main() -> None:
    """Build the URDFs from the archive given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("archive", type=Path, help="openarm_mujoco-2.3.0.tar.gz from PyPI")
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: urdf/openarm)")
    args = parser.parse_args()
    build(args.archive, args.out)


if __name__ == "__main__":
    main()
