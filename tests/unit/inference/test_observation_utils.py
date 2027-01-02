# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physicalai.inference.utils import (
    ModalityIoSpec,
    NormalizedObservation,
    contained_path,
    extract_images,
    extract_task,
    normalize_observation,
    pack_action_chunk,
    split_observation,
    to_hwc_uint8,
)


def test_contained_path_validates_files_dirs_escapes_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "pkg"
    sub = root / "model"
    sub.mkdir(parents=True)
    weights = sub / "weights.bin"
    weights.write_bytes(b"ok")
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    link = root / "link.bin"
    link.symlink_to(weights)
    escape_link = root / "escape.txt"
    escape_link.symlink_to(outside)

    assert contained_path(root, "model/weights.bin", kind="file") == weights.resolve()
    assert contained_path(root, "model", kind="dir") == sub.resolve()
    assert contained_path(root, "link.bin", kind="file", allow_symlinks=True) == weights.resolve()

    with pytest.raises(ValueError, match="Symbolic link"):
        contained_path(root, "link.bin", kind="file")
    with pytest.raises(ValueError, match="escapes"):
        contained_path(root, "escape.txt", kind="file", allow_symlinks=True)
    with pytest.raises(ValueError, match="escapes"):
        contained_path(root, "../secret.txt")
    with pytest.raises(ValueError, match="relative"):
        contained_path(root, str(weights))
    with pytest.raises(ValueError, match="Expected file"):
        contained_path(root, "model", kind="file")
    with pytest.raises(ValueError, match="Expected directory"):
        contained_path(root, "model/weights.bin", kind="dir")


def test_extract_images_and_to_hwc_uint8() -> None:
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    assert set(extract_images({"images": {"top": img}, "observation.images.wrist": img})) == {"top", "wrist"}
    assert extract_images({"images": img}, default_camera="main") == {"main": img}

    # 4D CHW float [0, 1] -> contiguous (H, W, 3) uint8
    chw = np.full((1, 3, 4, 6), 0.5, dtype=np.float32)
    out = to_hwc_uint8(chw)
    assert out.shape == (4, 6, 3)
    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]
    assert int(out[0, 0, 0]) == 128

    # Grayscale -> RGB and RGBA -> RGB
    assert to_hwc_uint8(np.ones((4, 6, 1), dtype=np.uint8)).shape == (4, 6, 3)
    assert to_hwc_uint8(np.ones((4, 6, 4), dtype=np.uint8)).shape == (4, 6, 3)

    # Explicit layout disambiguates CHW images whose width matches a channel count
    ambiguous_chw = np.zeros((3, 8, 4), dtype=np.uint8)
    assert to_hwc_uint8(ambiguous_chw, layout="chw").shape == (8, 4, 3)
    assert to_hwc_uint8(ambiguous_chw, layout="hwc").shape == (3, 8, 3)
    with pytest.raises(ValueError, match="Invalid image layout"):
        to_hwc_uint8(ambiguous_chw, layout="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="finite"):
        to_hwc_uint8(np.array([[[np.nan, 0.0, 0.0]]], dtype=np.float32))
    with pytest.raises(ValueError, match="1, 3, or 4"):
        to_hwc_uint8(np.zeros((8, 6, 2), dtype=np.uint8))


def test_extract_task() -> None:
    assert extract_task({"task": "pick cube"}) == "pick cube"
    assert extract_task({"task": np.array(["pick cube"])}) == "pick cube"
    assert extract_task({"task": ["pick cube"]}) == "pick cube"
    with pytest.raises(KeyError, match="task"):
        extract_task({})


def test_modality_io_spec_split_and_pack_roundtrip(tmp_path: Path) -> None:
    modality_file = tmp_path / "modality.json"
    modality_file.write_text(
        json.dumps({
            "video": {"cam_top": {"original_key": "observation.images.top"}},
            "state": {"arm": {"start": 0, "end": 3}, "grip": {"start": 3, "end": 4}},
            "action": {"arm": {"start": 0, "end": 3}, "grip": {"start": 3, "end": 4}},
        }),
        encoding="utf-8",
    )
    io = ModalityIoSpec.from_modality_json(modality_file)
    assert ModalityIoSpec.from_dict(io.to_dict()) == io
    assert io.state_dim == 4
    assert io.action_dim == 4

    obs = {
        "images": np.full((8, 8, 3), 12, dtype=np.uint8),  # Single-camera fallback
        "observation.state": np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
        "task": "stack blocks",
    }
    split = split_observation(obs, io)
    assert split["video"]["cam_top"].shape == (8, 8, 3)
    np.testing.assert_allclose(split["state"]["arm"], [[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(split["state"]["grip"], [[4.0]])
    assert split["task"] == "stack blocks"

    packed = pack_action_chunk(
        {
            "arm": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
            "grip": np.array([[0.1], [0.9]], dtype=np.float32),
        },
        io,
    )
    assert packed.shape == (1, 2, 4)
    np.testing.assert_allclose(packed[0, 1], [4.0, 5.0, 6.0, 0.9])

    with pytest.raises(ValueError, match="Overlapping"):
        ModalityIoSpec(cameras={}, state={"a": (0, 3), "b": (2, 4)}, action={"x": (0, 1)})
    with pytest.raises(ValueError, match="non-finite"):
        pack_action_chunk(
            {"arm": np.array([[np.nan, 0.0, 0.0]], dtype=np.float32), "grip": np.array([[0.0]], dtype=np.float32)},
            io,
        )


def test_inference_package_never_imports_isolate() -> None:
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, physicalai.inference, physicalai.inference.utils, physicalai.inference.postprocessors; "
            "print('physicalai.isolate' in sys.modules)",
        ],
        text=True,
    )
    assert out.strip() == "False"


@pytest.mark.parametrize(
    ("name", "incoming"),
    [
        (
            "nested_images_and_short_keys",
            {
                "images": {"top": "TOP_IMG", "wrist": "WRIST_IMG"},
                "state": "STATE_VEC",
                "task": "pick cube",
                "images.top_is_pad": "PAD_MASK",
                "inference_delay": 2,
            },
        ),
        (
            "dotted_images_keys",
            {
                "images.top": "TOP_IMG",
                "images.wrist": "WRIST_IMG",
                "state": "STATE_VEC",
                "task": "pick cube",
                "images.top_is_pad": "PAD_MASK",
                "inference_delay": 2,
            },
        ),
        (
            "observation_prefixed_keys",
            {
                "observation.images.top": "TOP_IMG",
                "observation.images.wrist": "WRIST_IMG",
                "observation.state": "STATE_VEC",
                "observation.task": "pick cube",
                "images.top_is_pad": "PAD_MASK",
                "inference_delay": 2,
            },
        ),
    ],
)
def test_normalize_observation_equivalent_layouts(name: str, incoming: dict[str, object]) -> None:
    """All equivalent observation dictionary layouts normalize to the same canonical contract."""
    obs = normalize_observation(incoming)
    assert obs == NormalizedObservation(
        images={"top": "TOP_IMG", "wrist": "WRIST_IMG"},
        bare_image=None,
        state="STATE_VEC",
        task="pick cube",
        is_pad={"images.top_is_pad": "PAD_MASK"},
        extras={"inference_delay": 2},
    ), f"Layout {name!r} did not normalize as expected."
    assert obs.to_flat_dict() == {
        "images.top": "TOP_IMG",
        "images.wrist": "WRIST_IMG",
        "state": "STATE_VEC",
        "task": "pick cube",
        "images.top_is_pad": "PAD_MASK",
        "inference_delay": 2,
    }


def test_normalize_observation_bare_image_and_conflicts() -> None:
    img = np.zeros((3, 8, 8), dtype=np.uint8)
    bare_without_cam = normalize_observation({"images": img, "is_pad": True})
    assert bare_without_cam.images == {}
    assert bare_without_cam.bare_image is img
    assert bare_without_cam.is_pad == {"is_pad": True}
    assert bare_without_cam.to_flat_dict() == {"images": img, "is_pad": True}

    bare_with_cam = normalize_observation({"images": img}, default_camera="main")
    assert bare_with_cam.images == {"main": img}
    assert bare_with_cam.bare_image is None

    with pytest.raises(TypeError, match="Expected observation mapping"):
        normalize_observation(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Conflicting image keys"):
        normalize_observation({"images": {"top": img}, "images.top": img})
    with pytest.raises(ValueError, match="Conflicting image keys"):
        normalize_observation({"images": img, "images.top": img})
    with pytest.raises(ValueError, match="Conflicting image keys"):
        normalize_observation({"images": img, "images.top": img}, default_camera="main")
    with pytest.raises(ValueError, match="Conflicting state keys"):
        normalize_observation({"state": [1.0], "observation.state": [2.0]})
    with pytest.raises(ValueError, match="Conflicting task keys"):
        normalize_observation({"task": "a", "observation.task": "b"})

    mixed_non_strict = normalize_observation({"images": img, "images.top": img}, strict_conflicts=False)
    assert mixed_non_strict.bare_image is img
    assert mixed_non_strict.images == {"top": img}
    assert mixed_non_strict.to_flat_dict() == {"images": img, "images.top": img}

    merged_nested_and_dotted = normalize_observation({"images": {"top": "TOP"}, "images.wrist": "WRIST"})
    assert merged_nested_and_dotted.images == {"top": "TOP", "wrist": "WRIST"}
    assert merged_nested_and_dotted.to_flat_dict() == {"images.top": "TOP", "images.wrist": "WRIST"}
