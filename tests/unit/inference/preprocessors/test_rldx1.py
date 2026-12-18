# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the runtime RLDX-1 frozen-geometry preprocessor."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from physicalai.inference.constants import NOISE, TASK
from physicalai.inference.preprocessors.rldx1 import IMAGE_GRID_THW, PIXEL_VALUES, Rldx1Preprocessor


def test_single_sample_pixel_values_match_export_surface() -> None:
    """Single-sample inference emits the flattened patch matrix expected by export."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)
    image = np.zeros((1, 1, 32, 32, 3), dtype=np.uint8)

    outputs = preprocessor({"images": image, "task": "Pick up block"})

    assert outputs[PIXEL_VALUES].shape == (4, 1536)
    assert outputs[IMAGE_GRID_THW].shape == (1, 1, 3)


def test_batched_pixel_values_keep_batch_axis() -> None:
    """Batched calls preserve the leading batch axis for each sample's patch matrix."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)
    images = np.zeros((2, 1, 32, 32, 3), dtype=np.uint8)

    outputs = preprocessor({"images": images, "task": ["Pick", "Place"]})

    assert outputs[PIXEL_VALUES].shape == (2, 4, 1536)
    assert outputs[IMAGE_GRID_THW].shape == (2, 1, 3)


def test_state_is_zero_padded_to_max_state_dim() -> None:
    """Short state vectors fill the leading slots and zero-pad the tail."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1, max_state_dim=64)
    image = np.zeros((1, 1, 32, 32, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32).reshape(1, 1, 8)

    outputs = preprocessor({"images": image, "task": "Pick up block", "state": state})

    assert outputs["state"].shape == (1, 1, 64)
    np.testing.assert_array_equal(outputs["state"][0, 0, :8], state[0, 0])
    np.testing.assert_array_equal(outputs["state"][0, 0, 8:], np.zeros(56, dtype=np.float32))


def test_state_without_time_axis_is_coerced_and_padded() -> None:
    """A ``(B, D)`` state input becomes ``(B, 1, max_state_dim)``."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1, max_state_dim=64)
    image = np.zeros((1, 1, 32, 32, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32).reshape(1, 8)

    outputs = preprocessor({"images": image, "task": "Pick up block", "state": state})

    assert outputs["state"].shape == (1, 1, 64)
    np.testing.assert_array_equal(outputs["state"][0, 0, :8], state[0])


def test_task_only_mode_emits_normalized_text_without_markers() -> None:
    """Preprocessor emits normalized natural language for downstream tokenization."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)
    image = np.zeros((1, 1, 32, 32, 3), dtype=np.uint8)

    outputs = preprocessor({"images": image, "task": "Put the mug on the plate."})

    assert outputs[TASK] == ["put the mug on the plate"]


def test_runtime_resizes_raw_frames_to_export_resolution() -> None:
    """Older manifests still succeed when runtime receives raw camera resolution."""
    preprocessor = Rldx1Preprocessor(image_resolution=(192, 288), num_views=2, num_frames=4)
    images = {
        "arm": np.zeros((1, 4, 480, 640, 3), dtype=np.uint8),
        "overhead": np.zeros((1, 4, 480, 640, 3), dtype=np.uint8),
    }

    outputs = preprocessor({"images": images, "task": "Pick up block"})

    # 192x288 with patch_size=16 gives grid_h=12, grid_w=18.
    assert outputs[PIXEL_VALUES].shape == (8 * 12 * 18, 1536)
    np.testing.assert_array_equal(outputs[IMAGE_GRID_THW], np.array([[[1, 12, 18]] * 8], dtype=np.int64))


def test_runtime_stage3_params_resize_shape_matches_export_geometry() -> None:
    """Area-budget resizing path matches Stage-3-style manifest parameters."""
    preprocessor = Rldx1Preprocessor(
        image_resolution=(192, 288),
        num_views=2,
        num_frames=4,
        image_max_area=65536,
        image_resize_m=32,
    )
    images = {
        "arm": np.zeros((1, 4, 480, 640, 3), dtype=np.uint8),
        "overhead": np.zeros((1, 4, 480, 640, 3), dtype=np.uint8),
    }

    outputs = preprocessor({"images": images, "task": "Pick up block"})

    assert outputs[PIXEL_VALUES].shape == (8 * 12 * 18, 1536)
    np.testing.assert_array_equal(outputs[IMAGE_GRID_THW], np.array([[[1, 12, 18]] * 8], dtype=np.int64))


def test_runtime_stage3_resize_then_center_crops_like_studio() -> None:
    """640x480 resizes to 296x222 (area 65536) and center-crops to 288x192, without squashing."""
    preprocessor = Rldx1Preprocessor(
        image_resolution=(192, 288),
        num_views=1,
        num_frames=1,
        image_max_area=65536,
        image_resize_m=32,
    )
    frame = np.random.default_rng(0).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)

    expected = cv2.resize(frame, (296, 222), interpolation=cv2.INTER_AREA)[15:207, 4:292]

    np.testing.assert_array_equal(preprocessor._resize_frame(frame), expected)  # noqa: SLF001

def test_noise_is_drawn_fresh_per_call_when_configured() -> None:
    """With ``noise_shape`` set, every call gets new ``N(0, 1)`` noise; caller-provided noise is kept."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1, noise_shape=(16, 8), seed=0)
    images = np.zeros((2, 1, 32, 32, 3), dtype=np.uint8)

    first = preprocessor({"images": images, "task": ["a", "b"]})[NOISE]
    second = preprocessor({"images": images, "task": ["a", "b"]})[NOISE]
    given = np.ones((2, 16, 8), dtype=np.float32)
    kept = preprocessor({"images": images, "task": ["a", "b"], NOISE: given})[NOISE]

    assert first.shape == (2, 16, 8)
    assert first.dtype == np.float32
    assert not np.array_equal(first, second)
    assert kept is given


def test_no_noise_without_noise_shape() -> None:
    """Exports that sample noise in the graph get no ``noise`` input."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)

    outputs = preprocessor({"images": np.zeros((1, 1, 32, 32, 3), dtype=np.uint8), "task": "a"})

    assert NOISE not in outputs

@pytest.mark.parametrize(
    "shape",
    [(1, 1, 32, 32, 3), (1, 1, 3, 32, 32), (1, 32, 32, 3), (1, 3, 32, 32)],
    ids=["BTHWC", "BTCHW", "BHWC", "BCHW"],
)
def test_float_images_are_not_modified_in_place(shape: tuple[int, ...]) -> None:
    """Scaling float frames to uint8 leaves the caller's image array unchanged."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)
    image = np.full(shape, 0.5, dtype=np.float32)
    original = image.copy()

    preprocessor({"images": image, "task": "Pick up block"})

    np.testing.assert_array_equal(image, original)


def test_read_only_float_images_are_accepted() -> None:
    """Read-only float frames are scaled without writing to the input."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)
    image = np.full((1, 1, 32, 32, 3), 0.5, dtype=np.float32)
    image.flags.writeable = False

    outputs = preprocessor({"images": image, "task": "Pick up block"})

    assert outputs[PIXEL_VALUES].shape == (4, 1536)


def test_float_images_match_their_uint8_equivalent() -> None:
    """A float frame in [0, 1] produces the same pixel values as its uint8 version."""
    preprocessor = Rldx1Preprocessor(image_resolution=(32, 32), num_views=1, num_frames=1)
    rng = np.random.default_rng(0)
    image_uint8 = rng.integers(0, 256, size=(1, 1, 32, 32, 3), dtype=np.uint8)
    image_float = image_uint8.astype(np.float32) / 255.0

    from_float = preprocessor({"images": image_float, "task": "Pick up block"})
    from_uint8 = preprocessor({"images": image_uint8, "task": "Pick up block"})

    np.testing.assert_allclose(from_float[PIXEL_VALUES], from_uint8[PIXEL_VALUES], atol=1e-2)
