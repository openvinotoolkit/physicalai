# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for pure-NumPy deployment preprocessors and postprocessors."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from physicalai.inference.component_factory import component_registry, instantiate_component
from physicalai.inference.manifest import ComponentSpec
from physicalai.inference.model import InferenceModel
from physicalai.inference.postprocessors import ActionMappingPostprocessor, Postprocessor
from physicalai.inference.preprocessors import (
    ImageTransformPreprocessor,
    Preprocessor,
    RenameKeysPreprocessor,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_rename_keys_preprocessor_remaps_without_mutation() -> None:
    proc = RenameKeysPreprocessor(mapping={"images.agentview": "images.front_view"})
    original = {
        "images.agentview": np.zeros((2, 2, 3), dtype=np.uint8),
        "state": np.ones((7,), dtype=np.float32),
    }
    result = proc(original)

    assert "images.front_view" in result
    assert "images.agentview" not in result
    assert "state" in result
    assert "images.agentview" in original


def test_image_transform_preprocessor_bchw_to_bhwc_uint8_flips_and_swap_rb() -> None:
    # 1x3x2x2 float32 BCHW with distinct R, G, B planes
    img = np.zeros((1, 3, 2, 2), dtype=np.float32)
    img[0, 0, 0, 0] = 1.0  # R at top-left
    img[0, 2, 1, 1] = 0.5  # B at bottom-right

    proc = ImageTransformPreprocessor(
        keys=["images.front_view"],
        layout="BCHW_to_BHWC",
        dtype="uint8",
        flip_vertical=True,
        flip_horizontal=True,
        swap_rb=True,
    )
    out = proc({"images.front_view": img, "other": np.array([1])})["images.front_view"]

    assert out.shape == (1, 2, 2, 3)
    assert out.dtype == np.uint8
    # Top-left R (255) flipped both axes -> bottom-right, swapped R<->B -> channel 2
    assert out[0, 1, 1, 2] == 255
    # Bottom-right B (128) flipped both axes -> top-left, swapped R<->B -> channel 0
    assert out[0, 0, 0, 0] == 128


def test_image_transform_preprocessor_bhwc_to_bchw_float32() -> None:
    img = np.full((1, 4, 4, 3), 255, dtype=np.uint8)
    proc = ImageTransformPreprocessor(keys=["cam"], layout="BHWC_to_BCHW", dtype="float32")
    out = proc({"cam": img})["cam"]

    assert out.shape == (1, 3, 4, 4)
    assert out.dtype == np.float32
    assert np.allclose(out, 1.0)


def test_image_transform_preprocessor_rejects_invalid_options() -> None:
    with pytest.raises(ValueError, match="Unsupported layout"):
        ImageTransformPreprocessor(keys=["cam"], layout="INVALID")
    with pytest.raises(ValueError, match="Unsupported dtype"):
        ImageTransformPreprocessor(keys=["cam"], dtype="int16")

    bchw_proc = ImageTransformPreprocessor(keys=["cam"], layout="BCHW_to_BHWC")
    with pytest.raises(ValueError, match="requires a 4D array"):
        bchw_proc({"cam": np.zeros((3, 4, 4), dtype=np.uint8)})
    with pytest.raises(KeyError, match="expected key 'cam'"):
        bchw_proc({"other": np.zeros((1, 3, 4, 4), dtype=np.uint8)})


def test_action_mapping_postprocessor_unpads_reorders_and_gripper_modes() -> None:
    raw = np.arange(10, dtype=np.float32).reshape(1, 10)
    raw[0, 6] = 0.8

    proc = ActionMappingPostprocessor(
        indices=(0, 2, 1, 6),
        gripper_index=3,
        gripper_mode="zero_one_to_pm_one",
    )
    out = proc({"action": raw})["action"]

    assert out.shape == (1, 4)
    assert np.allclose(out[0, :3], [0.0, 2.0, 1.0])
    assert np.isclose(out[0, 3], 0.6)

    binarizer = ActionMappingPostprocessor(gripper_index=0, gripper_mode="binarize")
    assert np.allclose(binarizer({"action": np.array([[0.49, 0.5]])})["action"][:, 0], [0.0])

    pm_to_01 = ActionMappingPostprocessor(gripper_index=0, gripper_mode="pm_one_to_zero_one")
    assert np.allclose(pm_to_01({"action": np.array([[-1.0]])})["action"][:, 0], [0.0])


def test_action_mapping_postprocessor_delta_to_absolute_clip_and_finite() -> None:
    proc = ActionMappingPostprocessor(
        delta_to_absolute_dims=(0, 1),
        clip_low=-1.0,
        clip_high=1.0,
    )
    proc.set_observation_context({"state": np.array([[0.5, 0.8, 0.0]], dtype=np.float32)})
    out = proc({"action": np.array([[0.2, 0.5, -0.3]], dtype=np.float32)})["action"]

    assert np.allclose(out, [[0.7, 1.0, -0.3]])

    with pytest.raises(ValueError, match="Non-finite"):
        proc({"action": np.array([[np.nan, 0.0, 0.0]], dtype=np.float32)})

    no_ctx = ActionMappingPostprocessor(delta_to_absolute_dims=(0,))
    with pytest.raises(ValueError, match="requires observation context"):
        no_ctx({"action": np.zeros((1, 2), dtype=np.float32)})
    no_ctx.set_observation_context({"other": np.zeros((1, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="requires 'state'"):
        no_ctx({"action": np.zeros((1, 2), dtype=np.float32)})


def test_action_mapping_postprocessor_delta_broadcasts_over_action_chunk() -> None:
    proc = ActionMappingPostprocessor(delta_to_absolute_dims=(0, 1))
    # B=2, D=3 state with B=2, T=2, D=3 chunk: must add per-batch state, not across T
    proc.set_observation_context({"state": np.array([[1.0, 10.0, 0.0], [2.0, 20.0, 0.0]], dtype=np.float32)})
    chunk = np.full((2, 2, 3), 0.5, dtype=np.float32)
    out = proc({"action": chunk})["action"]

    expected = np.array(
        [
            [[1.5, 10.5, 0.5], [1.5, 10.5, 0.5]],
            [[2.5, 20.5, 0.5], [2.5, 20.5, 0.5]],
        ],
        dtype=np.float32,
    )
    assert np.allclose(out, expected)


def test_action_mapping_postprocessor_delta_uses_latest_obs_history_step() -> None:
    proc = ActionMappingPostprocessor(delta_to_absolute_dims=(0, 1))
    # B=2, n_obs=2, D=3 state history: must use latest step ([:, -1, :]) for (B=2, T=2, D=3) chunk
    obs_history = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 10.0, 0.0]],
            [[0.0, 0.0, 0.0], [2.0, 20.0, 0.0]],
        ],
        dtype=np.float32,
    )
    proc.set_observation_context({"state": obs_history})
    chunk = np.full((2, 2, 3), 0.5, dtype=np.float32)
    out = proc({"action": chunk})["action"]

    expected = np.array(
        [
            [[1.5, 10.5, 0.5], [1.5, 10.5, 0.5]],
            [[2.5, 20.5, 0.5], [2.5, 20.5, 0.5]],
        ],
        dtype=np.float32,
    )
    assert np.allclose(out, expected)


def test_inference_model_passes_raw_observation_to_postprocessor() -> None:
    class _MutateStatePreprocessor(Preprocessor):
        def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            out = dict(inputs)
            out["state"] = (inputs["state"] - 1.0) / 0.1
            return out

    class _DummyRunner:
        def run(self, _adapter, _prepared):
            return {"action": np.array([[0.01, 0.0]], dtype=np.float32)}

    model = InferenceModel.__new__(InferenceModel)
    model.callbacks = []
    model.preprocessors = [_MutateStatePreprocessor()]
    model.postprocessors = [ActionMappingPostprocessor(delta_to_absolute_dims=(0,))]
    model.adapter = type("_DummyAdapter", (), {"input_names": []})()
    model.runner = _DummyRunner()  # pyrefly: ignore[bad-assignment]
    model._trained_state = None
    model._camera_order = []
    model._input_features = []

    out = model({"state": np.array([[1.5, 0.0]], dtype=np.float32)})
    assert np.isclose(out["action"][0, 0], 1.51)


def test_component_registry_instantiates_deployment_processors() -> None:
    assert "rename_keys" in component_registry
    assert "image_transform" in component_registry
    assert "action_mapping" in component_registry

    rename = instantiate_component(
        Preprocessor,
        ComponentSpec.model_validate({"type": "rename_keys", "mapping": {"a": "b"}}),
    )
    assert isinstance(rename, RenameKeysPreprocessor)

    img = instantiate_component(
        Preprocessor,
        ComponentSpec.model_validate({"type": "image_transform", "keys": ["b"], "layout": "BCHW_to_BHWC"}),
    )
    assert isinstance(img, ImageTransformPreprocessor)

    act = instantiate_component(
        Postprocessor,
        ComponentSpec.model_validate({"type": "action_mapping", "indices": [0, 1]}),
    )
    assert isinstance(act, ActionMappingPostprocessor)


def test_inference_model_manifest_processor_composition(tmp_path: Path) -> None:
    manifest_data = {
        "model": {
            "preprocessors": [{"type": "rename_keys", "mapping": {"x": "y"}}],
            "postprocessors": [{"type": "action_mapping", "indices": [0, 1]}],
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

    pre = [
        RenameKeysPreprocessor(mapping={"raw": "x"}),
        *InferenceModel.manifest_preprocessors(tmp_path),
    ]
    post = [
        *InferenceModel.manifest_postprocessors(tmp_path),
        ActionMappingPostprocessor(clip_low=-1.0, clip_high=1.0),
    ]

    assert len(pre) == 2
    assert len(post) == 2
    assert isinstance(pre[1], RenameKeysPreprocessor)
    assert isinstance(post[0], ActionMappingPostprocessor)
