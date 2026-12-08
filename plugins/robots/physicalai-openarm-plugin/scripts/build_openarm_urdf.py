# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build the OpenArm v2 URDFs and meshes in ``urdf/openarm/`` from Enactic's ``openarm-mujoco`` model.

The source is ``v2/openarm_bimanual.xml`` and its visual meshes in the ``openarm-mujoco`` 2.3.0
source archive on PyPI (Apache-2.0, Copyright 2026 Enactic, Inc.), the same model the MuJoCo
plugin's OpenArm twin runs, whose joints the real arms' readings drive as
``radians(degrees)``. Each MJCF body becomes a link and each hinge a ``revolute`` joint with the
MJCF's axis, range and actuator force range; body and geom poses carry over unchanged, so the
URDF's forward kinematics are the twin's.

Visuals: every visual geom is one COLLADA (``.dae``) mesh, decimated and smooth-shaded (normals
split at creases sharper than 30 degrees), with its MJCF material as a Phong material: the
colour, the specular and the shininess the MuJoCo plugin draws it with. Studio's urdf-loader
reads COLLADA with its own materials and normals; STL would leave every face flat and take the
colour from the URDF, which it brightens (it reads URDF colours as linear, COLLADA ones as sRGB).
The left arm's meshes are mirrored copies (the MJCF mirrors them with ``scale="1 -1 1"``), written
mirrored so that no viewer has to handle a negative scale. There are no collision geometries; the
URDFs are for display.

Wrist cameras: the ``_d405`` URDFs add the Intel RealSense D405 on its printed mount
(``scripts/assets/d405_wrist_mount.stl``, millimetres; the left mount is its mirror image) on each
hand: the mount's round base sits on the hand's round +x face, as on our arms. The pose comes from
the calibration of our two arms from board recordings (``MOUNT_FIT``, ``CAMERA_FIT``), made
symmetric: the left arm's poses are mirrored into the right arm's frame and averaged with the right
arm's, the base is then turned and moved to sit flush and centred on the face, and the left arm
gets the mirror image, so the published model carries no per-unit calibration error. Each camera
sits on an ``openarm_<side>_wrist_camera`` link: the camera's optical frame (z forward, x right,
y down). The other URDFs are the stock arm.

The gripper: the driver reports the gripper motor in degrees, 0 (closed) to 65 (open) on the left
and 0 to -65 on the right. Each side has a virtual ``openarm_<side>_gripper_joint`` (``revolute``,
moving nothing) in those units, which Studio sets to ``radians(reading)`` like any revolute joint,
and both fingers ``mimic`` it with ``45 / 65`` as multiplier: the model's fingers turn 0 to 45
degrees (left; -45 right) from closed to open. That map is linear, like the MuJoCo plugin's.

Joint limits: the arm joints and the gripper take the driver's limits (``LEFT_JOINT_LIMITS_DEG`` and
``RIGHT_JOINT_LIMITS_DEG`` in ``constants.py``), so Studio's joint controls, which read them from the
URDF, offer exactly the targets the driver accepts. Enactic's MJCF ranges differ (joint 2, for one,
is -190 to 10 degrees on the left), and the joint convention is the same (the real arms' readings drive
the MJCF as ``radians(degrees)``), so only the limit values change. The fingers keep the MJCF's range.

Run it from the package directory with the source archive (its SHA-256 is checked):

    curl -LO https://files.pythonhosted.org/packages/d7/cf/d4ce0f428aef402af4adbdb0d2c22392b644c7d9853d066fb5652d757735/openarm_mujoco-2.3.0.tar.gz
    uv run --no-project --with trimesh==4.8.3 --with fast-simplification==0.2.0 --with numpy --with scipy \
        --with networkx --with defusedxml python scripts/build_openarm_urdf.py openarm_mujoco-2.3.0.tar.gz
"""  # noqa: INP001

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

CONSTANTS = Path(__file__).resolve().parent.parent / "src" / "physicalai_openarm_plugin" / "constants.py"
"""The driver's constants: joint order and per-side joint limits."""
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

CREASE_DEG = 30.0
"""Faces meeting at a sharper angle than this keep a hard edge; the rest are shaded smooth."""
SPECULAR_SCALE = 0.5
"""COLLADA specular colour per unit of MuJoCo ``specular`` (MuJoCo's lights add their own 0.3 to 0.5)."""
SHININESS_SCALE = 128.0
"""Phong exponent per unit of MuJoCo ``shininess``, as MuJoCo's own renderer uses it."""


@dataclass(frozen=True)
class Material:
    """A Phong material: sRGB diffuse colour, specular grey level and exponent."""

    name: str
    rgb: tuple[float, float, float]
    specular: float
    shininess: float


CELL_BLACK = Material("cell_black", (0.247, 0.247, 0.247), 0.5 * SPECULAR_SCALE, 0.5 * SHININESS_SCALE)
"""The Cell's lifter, which the arm's MJCF does not draw: ``cell_black`` of the MuJoCo plugin's ``openarm_cell``."""

D405_ASSET = Path(__file__).resolve().parent / "assets" / "d405_wrist_mount.stl"
MOUNT_FIT = {
    "left": ((0.06697, -0.00879, -0.07833), (0.039412, -0.422902, 0.084006, -0.901412)),
    "right": ((0.07671, 0.02649, -0.08091), (0.029416, 0.423714, 0.062699, 0.903144)),
}
"""The mount part's frame (the STL's, in metres; mirrored in y on the left) in ``openarm_<side>_ee_base_link``:
position and quaternion (w, x, y, z), as calibrated on our arms (vials cell, 8 Dec 2026)."""
CAMERA_FIT = {
    "left": ((0.09839, -0.00586, -0.09395), (0.665263, -0.239635, 0.358438, -0.609526)),
    "right": ((0.10812, 0.02430, -0.09664), (0.617819, -0.343946, 0.255276, -0.659419)),
}
"""The D405's camera frame in ``openarm_<side>_ee_base_link`` from the same calibration, in MuJoCo's camera
convention (x right, y up, looking along -z)."""
HAND_FACE = np.array([0.0451, -0.00109, -0.06607])
"""Centre of the right hand's round +x end face (``ee_base_link_00``), where the mount's base sits."""
MOUNT_BASE = np.array([0.03199, 0.02091, -0.02099])
"""Centre of the mount's base (the face that touches the hand) in the part frame, metres."""
MOUNT_BASE_NORMAL = np.array([-0.64, 0.0, 0.77])
"""The base's normal in the part frame, from the hand into the mount."""
MIRROR = np.diag([1.0, -1.0, 1.0])
"""Mirror in y: the left arm is the right arm's mirror image."""
D405_PARTS = (
    ("d405_mount", Material("d405_mount_black", (0.04, 0.04, 0.045), 0.1, 20.0)),
    ("d405_body", Material("d405_body_grey", (0.2, 0.2, 0.22), 0.3, 40.0)),
    ("d405_glass", Material("d405_glass", (0.01, 0.01, 0.02), 0.8, 90.0)),
)


@dataclass(frozen=True)
class Visual:
    """One visual geom: its mesh name, material name and pose in the link."""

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


def parse_materials(root: Element) -> dict[str, Material]:
    """Read the MJCF's materials, with MuJoCo's defaults for what they leave out.

    Returns:
        The materials by name.
    """
    materials = {}
    for element in root.iter("material"):
        name = element.get("name", "")
        rgba = _vec(element.get("rgba"), (1.0, 1.0, 1.0, 1.0))
        materials[name] = Material(
            name,
            (float(rgba[0]), float(rgba[1]), float(rgba[2])),
            float(element.get("specular", "0.5")) * SPECULAR_SCALE,
            float(element.get("shininess", "0.5")) * SHININESS_SCALE,
        )
    return materials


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


def _numbers(values: np.ndarray, decimals: int) -> str:
    return " ".join(_fmt_short(value, decimals) for value in np.asarray(values).ravel())


def _fmt_short(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def write_dae(path: Path, parts: list[tuple[trimesh.Trimesh, Material]]) -> None:
    """Write *parts* as one COLLADA 1.4.1 file: one geometry each, with vertex normals and a Phong material.

    Positions are rounded to 0.01 mm and normals to 0.001; the file is in metres, Z up.
    """
    effects, materials, geometries, nodes = [], [], [], []
    for index, (mesh, material) in enumerate(parts):
        r, g, b = material.rgb
        spec = material.specular
        effects.append(
            f'<effect id="e{index}"><profile_COMMON><technique sid="common"><phong>'
            f"<diffuse><color>{_fmt(r)} {_fmt(g)} {_fmt(b)} 1</color></diffuse>"
            f"<specular><color>{_fmt(spec)} {_fmt(spec)} {_fmt(spec)} 1</color></specular>"
            f"<shininess><float>{_fmt(material.shininess)}</float></shininess>"
            "</phong></technique></profile_COMMON></effect>"
        )
        materials.append(f'<material id="m{index}" name={quoteattr(material.name)}><instance_effect url="#e{index}"/></material>')
        vertices = np.asarray(mesh.vertices)
        normals = np.asarray(mesh.vertex_normals)
        faces = np.asarray(mesh.faces)
        count = len(vertices)
        geometries.append(
            f'<geometry id="g{index}"><mesh>'
            f'<source id="g{index}p"><float_array id="g{index}pa" count="{count * 3}">{_numbers(vertices, 5)}</float_array>'
            f'<technique_common><accessor source="#g{index}pa" count="{count}" stride="3">'
            '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
            "</accessor></technique_common></source>"
            f'<source id="g{index}n"><float_array id="g{index}na" count="{count * 3}">{_numbers(normals, 3)}</float_array>'
            f'<technique_common><accessor source="#g{index}na" count="{count}" stride="3">'
            '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
            "</accessor></technique_common></source>"
            f'<vertices id="g{index}v"><input semantic="POSITION" source="#g{index}p"/>'
            f'<input semantic="NORMAL" source="#g{index}n"/></vertices>'
            f'<triangles material="m{index}" count="{len(faces)}"><input semantic="VERTEX" source="#g{index}v" offset="0"/>'
            f"<p>{' '.join(str(int(v)) for v in faces.ravel())}</p></triangles>"
            "</mesh></geometry>"
        )
        nodes.append(
            f'<node id="n{index}"><instance_geometry url="#g{index}"><bind_material><technique_common>'
            f'<instance_material symbol="m{index}" target="#m{index}"/></technique_common></bind_material>'
            "</instance_geometry></node>"
        )
    text = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">\n'
        '<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>\n'
        f"<library_effects>{''.join(effects)}</library_effects>\n"
        f"<library_materials>{''.join(materials)}</library_materials>\n"
        f"<library_geometries>\n{chr(10).join(geometries)}\n</library_geometries>\n"
        f'<library_visual_scenes><visual_scene id="scene">{"".join(nodes)}</visual_scene></library_visual_scenes>\n'
        '<scene><instance_visual_scene url="#scene"/></scene>\n'
        "</COLLADA>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def smooth(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Split *mesh*'s vertices at creases, so that its vertex normals shade the rest smooth.

    Returns:
        The split mesh.
    """
    return trimesh.graph.smooth_shade(mesh, angle=math.radians(CREASE_DEG), facet_minarea=None)


def build_mesh(source: Source, file: str, scale: np.ndarray, material: Material, out: Path) -> tuple[int, int]:
    """Load one OBJ, scale (mirror) it, decimate it and write it as COLLADA with *material*.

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
    write_dae(out, [(smooth(mesh), material)])
    return before, len(mesh.faces)


def _quat(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix to a unit quaternion (w, x, y, z) with w >= 0.

    Returns:
        The quaternion.
    """
    w = math.sqrt(max(0.0, 1.0 + np.trace(rotation))) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) / 2, rotation[2, 1] - rotation[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2])) / 2, rotation[0, 2] - rotation[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2])) / 2, rotation[1, 0] - rotation[0, 1])
    quat = np.array([w, x, y, z])
    return quat / np.linalg.norm(quat)


def _mean_rotation(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The rotation halfway between two close ones (normalised mean of their quaternions).

    Returns:
        The rotation matrix.
    """
    a, b = _quat(first), _quat(second)
    return quat_to_matrix(a + (b if a @ b >= 0 else -b))


def _align(vector: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The smallest rotation that turns *vector* onto *target*.

    Returns:
        The rotation matrix.
    """
    a, b = vector / np.linalg.norm(vector), target / np.linalg.norm(target)
    axis, cos = np.cross(a, b), float(a @ b)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + cos)


def d405_mount(side: str) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """The symmetric mount and camera poses in ``openarm_<side>_ee_base_link`` (see the module docstring).

    Returns:
        The mount part frame (position, rotation; the left part is mirrored in y) and the camera's optical
        frame (position, rotation with columns x right, y down, z forward).
    """
    flip_x = np.diag([-1.0, 1.0, 1.0])  # keeps a mirrored camera frame right-handed: its x still points right
    fits = {}
    for fit_side in ("left", "right"):
        part_pos, part_quat = (np.array(v, dtype=np.float64) for v in MOUNT_FIT[fit_side])
        cam_pos, cam_quat = (np.array(v, dtype=np.float64) for v in CAMERA_FIT[fit_side])
        part_rot, cam_rot = quat_to_matrix(part_quat), quat_to_matrix(cam_quat)
        if fit_side == "left":  # into the right arm's frame
            part_pos, part_rot = MIRROR @ part_pos, MIRROR @ part_rot @ MIRROR
            cam_pos, cam_rot = MIRROR @ cam_pos, MIRROR @ cam_rot @ flip_x
        # The camera in the part frame: the same for both arms on a symmetric mount.
        fits[fit_side] = (part_pos, part_rot, part_rot.T @ (cam_pos - part_pos), part_rot.T @ cam_rot)
    (pos_l, rot_l, cam_pos_l, cam_rot_l), (pos_r, rot_r, cam_pos_r, cam_rot_r) = fits["left"], fits["right"]
    part_rot = _mean_rotation(rot_l, rot_r)
    part_rot = _align(part_rot @ MOUNT_BASE_NORMAL, np.array([1.0, 0.0, 0.0])) @ part_rot  # base flush on the face
    part_pos = HAND_FACE - part_rot @ MOUNT_BASE  # base centred on the face
    cam_in_part = ((cam_pos_l + cam_pos_r) / 2, _mean_rotation(cam_rot_l, cam_rot_r))
    cam_pos, cam_rot = part_pos + part_rot @ cam_in_part[0], part_rot @ cam_in_part[1]
    if side == "left":
        part_pos, part_rot = MIRROR @ part_pos, MIRROR @ part_rot @ MIRROR
        cam_pos, cam_rot = MIRROR @ cam_pos, MIRROR @ cam_rot @ flip_x
    optical = cam_rot @ np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (y up, z back) -> optical (y down, z forward)
    return (part_pos, part_rot), (cam_pos, optical)


def d405_pose(side: str) -> tuple[np.ndarray, np.ndarray]:
    """The D405's optical frame in ``openarm_<side>_ee_base_link``.

    Returns:
        The lens position and the rotation matrix (columns x right, y down, z forward).
    """
    return d405_mount(side)[1]


def build_d405(side: str, out: Path) -> None:
    """Write *side*'s D405 on its mount, in the camera's optical frame, as one COLLADA file."""
    (part_pos, part_rot), (cam_pos, optical) = d405_mount(side)
    part = trimesh.load(D405_ASSET, force="mesh")
    vertices, faces = np.asarray(part.vertices) / 1000.0, np.asarray(part.faces)
    if side == "left":  # the left mount is the mirror image: mirror the part, then turn its faces back
        vertices, faces = vertices @ MIRROR, faces[:, ::-1]
    mount_vertices = ((vertices @ part_rot.T + part_pos) - cam_pos) @ optical
    mount = trimesh.Trimesh(mount_vertices, faces, process=True)
    # The camera (42 x 42 x 23 mm) behind its lens face, and the lens window in front, in the optical frame.
    body = trimesh.creation.box(extents=(0.042, 0.042, 0.023), transform=trimesh.transformations.translation_matrix((0, 0, -0.0115)))
    glass = trimesh.creation.box(extents=(0.034, 0.016, 0.001), transform=trimesh.transformations.translation_matrix((0, 0, 0.0003)))
    meshes = {"d405_mount": smooth(mount), "d405_body": smooth(body), "d405_glass": smooth(glass)}
    write_dae(out, [(meshes[name], material) for name, material in D405_PARTS])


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
                f'      <geometry><mesh filename="meshes/{visual.mesh}.dae"/></geometry>',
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
                # 9 decimals: Studio shows these in degrees, and 1.570796 rad would read 89.99998.
                f'    <limit lower="{_fmt_short(lower, 9)}" upper="{_fmt_short(upper, 9)}" effort="{_fmt(effort)}"'
                f' velocity="{_fmt(velocity)}"/>'
            )
        if mimic is not None:
            lines.append(f'    <mimic joint={quoteattr(mimic[0])} multiplier="{mimic[1]:.9f}" offset="0"/>')
        lines.append("  </joint>")
        self.parts.append("\n".join(lines))

    def text(self) -> str:
        """Return the URDF document."""
        header = (
            '<?xml version="1.0"?>\n'
            "<!-- Generated by scripts/build_openarm_urdf.py from openarm-mujoco 2.3.0 (v2/openarm_bimanual.xml),\n"
            "     Copyright 2026 Enactic, Inc., Apache-2.0. Do not edit by hand. -->\n"
            f"<robot name={quoteattr(self.robot)}>\n"
        )
        return header + "\n".join(self.parts) + "\n</robot>\n"


def _mesh_visual(mesh: str, pos: np.ndarray | None = None, rotation: np.ndarray | None = None) -> str:
    return (
        "    <visual>\n"
        f"      {_origin(np.zeros(3) if pos is None else pos, rotation)}\n"
        f'      <geometry><mesh filename="meshes/{mesh}.dae"/></geometry>\n'
        "    </visual>"
    )


def driver_limits(side: str) -> dict[int, tuple[float, float]]:
    """Read the driver's joint limits for *side* from ``constants.py``, in radians.

    Returns:
        ``(lower, upper)`` by joint number: 1 to 7 for the arm, 8 for the gripper.

    Raises:
        ValueError: The gripper's travel is not :data:`GRIPPER_OPEN_DEG`, which the finger mimic assumes.
    """
    spec = importlib.util.spec_from_file_location("openarm_constants", CONSTANTS)
    if spec is None or spec.loader is None:
        msg = f"Cannot load {CONSTANTS}"
        raise ValueError(msg)
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    limits = constants.LEFT_JOINT_LIMITS_DEG if side == "left" else constants.RIGHT_JOINT_LIMITS_DEG
    lower, upper = limits["gripper"]
    if upper - lower != GRIPPER_OPEN_DEG:
        msg = f"The {side} gripper's limits {lower}..{upper} do not span {GRIPPER_OPEN_DEG} degrees"
        raise ValueError(msg)
    return {
        number: (math.radians(limits[name][0]), math.radians(limits[name][1]))
        for number, name in enumerate(constants.OPENARM_JOINT_ORDER, start=1)
    }


def add_arm(
    urdf: UrdfWriter,
    bodies: list[Body],
    side: str,
    *,
    prefix: str,
    parent: str,
    base_offset: np.ndarray,
    wrist_camera: bool,
) -> None:
    """Add one arm, its links and joints renamed from ``openarm_<side>_`` to *prefix*, under *parent*.

    With *wrist_camera*, the D405 on its mount hangs from the hand at ``<prefix>wrist_camera``.
    """

    def rename(name: str) -> str:
        return prefix + name.removeprefix(f"openarm_{side}_")

    limits = driver_limits(side)

    for index, body in enumerate(bodies):
        link = rename(body.name)
        urdf.link(link, body)
        parent_link = parent if body.parent is None else rename(body.parent)
        pos = body.pos + base_offset if body.parent is None else body.pos
        origin = _origin(pos, body.rotation)
        if body.joint is None:
            urdf.joint(f"{link}_fixed" if index else f"{prefix}mount_joint", "fixed", parent_link, link, origin)
            continue
        if wrist_camera and body.name.endswith("_ee_base_link"):
            camera = f"{prefix}wrist_camera"
            urdf.link(camera, extra_visuals=(_mesh_visual(f"d405_wrist_{side}"),))
            urdf.joint(f"{camera}_joint", "fixed", link, camera, _origin(*d405_pose(side)))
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
            limit=(*limits[number], effort, ARM_VELOCITY[number]),
        )
        if number == 7:  # noqa: PLR2004 - the gripper hangs from the last arm link
            motor = f"{prefix}gripper_motor"
            urdf.link(motor)
            urdf.joint(
                f"{prefix}gripper_joint",
                "revolute",
                link,
                motor,
                _origin(np.zeros(3)),
                axis=np.array([1.0, 0.0, 0.0]),
                limit=(*limits[8], effort, GRIPPER_VELOCITY),
            )


def build(archive: Path, out: Path) -> None:
    """Write the meshes and the URDFs to *out*."""
    source = Source(archive)
    root = fromstring(source.read("openarm_bimanual.xml"))
    materials = parse_materials(root)
    arms = {side: parse_arm(root, side) for side in ("left", "right")}

    total_before = total_after = 0
    for bodies, meshes in arms.values():
        for body in bodies:
            for visual in body.visuals:
                file, scale = meshes[visual.mesh]
                material = materials[visual.material]
                before, after = build_mesh(source, file, scale, material, out / "meshes" / f"{visual.mesh}.dae")
                total_before += before
                total_after += after
    print(f"meshes: {total_before} -> {total_after} faces")  # noqa: T201
    for side in ("left", "right"):
        build_d405(side, out / "meshes" / f"d405_wrist_{side}.dae")
    size, centre = LIFTER
    write_dae(out / "meshes" / "cell_lifter.dae", [(smooth(trimesh.creation.box(extents=size)), CELL_BLACK)])

    mount = np.array([0.0, 0.0, MOUNT_HEIGHT])
    for suffix, wrist_camera in (("", False), ("_d405", True)):
        bimanual = UrdfWriter("openarm_v2_bimanual")
        bimanual.link("base_link", extra_visuals=(_mesh_visual("cell_lifter", np.array(centre) + mount),))
        for side, (bodies, _) in arms.items():
            add_arm(
                bimanual,
                bodies,
                side,
                prefix=f"openarm_{side}_",
                parent="base_link",
                base_offset=mount,
                wrist_camera=wrist_camera,
            )
        (out / f"openarm_bimanual{suffix}.urdf").write_text(bimanual.text(), encoding="utf-8")

        for side, (bodies, _) in arms.items():
            single = UrdfWriter(f"openarm_v2_{side}")
            # The MJCF puts each arm's base 31 mm to its side of the shoulder frame; one arm hangs above the origin.
            shift = mount - bodies[0].pos
            single.link("base_link")
            add_arm(
                single,
                bodies,
                side,
                prefix="openarm_",
                parent="base_link",
                base_offset=shift,
                wrist_camera=wrist_camera,
            )
            (out / f"openarm_{side}{suffix}.urdf").write_text(single.text(), encoding="utf-8")


def main() -> None:
    """Build the URDFs from the archive given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("archive", type=Path, help="openarm_mujoco-2.3.0.tar.gz from PyPI")
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: urdf/openarm)")
    args = parser.parse_args()
    build(args.archive, args.out)


if __name__ == "__main__":
    main()
