# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from physicalai.inference.callbacks import Rldx1VtcWindowCallback
from physicalai.inference.component_factory import (
    ComponentRegistry,
    component_registry,
    instantiate_component,
    resolve_artifact,
)
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import (
    CameraSpec,
    ComponentSpec,
    HardwareSpec,
    Manifest,
    MetadataSpec,
    ModelSpec,
    ObservationHistorySpec,
    OrderedTensorSpec,
    PolicySource,
    PolicySpec,
    RobotSpec,
    TensorSpec,
    _policy_name_from_class_path,
)
from physicalai.inference.postprocessors import XR0Postprocessor
from physicalai.inference.preprocessors import StatsNormalizer, XR0Preprocessor
from physicalai.inference.runners import SinglePass


class TestTensorSpec:
    def test_from_dict_defaults(self) -> None:
        spec = TensorSpec.model_validate({"shape": [14]})
        assert spec.shape == [14]
        assert spec.dtype == "float32"

    def test_from_dict_explicit_dtype(self) -> None:
        spec = TensorSpec.model_validate({"shape": [3, 480, 640], "dtype": "uint8"})
        assert spec.shape == [3, 480, 640]
        assert spec.dtype == "uint8"


class TestOrderedTensorSpec:
    def test_defaults_to_empty_order(self) -> None:
        spec = OrderedTensorSpec(shape=[14])
        assert spec.order == []
        assert spec.dtype == "float32"

    def test_with_explicit_order(self) -> None:
        joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
        spec = OrderedTensorSpec(shape=[6], order=joints)
        assert spec.order == joints
        assert spec.shape == [6]

    def test_inherits_shape_validator(self) -> None:
        with pytest.raises(ValidationError):
            OrderedTensorSpec(shape=[-1, 3])

    def test_inherits_dtype_validator(self) -> None:
        with pytest.raises(ValidationError):
            OrderedTensorSpec(shape=[3], dtype="")

    def test_is_subclass_of_tensor_spec(self) -> None:
        spec = OrderedTensorSpec(shape=[6], order=["a", "b", "c", "d", "e", "f"])
        assert isinstance(spec, TensorSpec)

    def test_exclude_defaults_omits_empty_order(self) -> None:
        spec = OrderedTensorSpec(shape=[14])
        data = spec.model_dump(exclude_defaults=True)
        assert "order" not in data
        assert data["shape"] == [14]

    def test_exclude_defaults_keeps_nonempty_order(self) -> None:
        spec = OrderedTensorSpec(shape=[2], order=["j1", "j2"])
        data = spec.model_dump(exclude_defaults=True)
        assert data["order"] == ["j1", "j2"]


class TestRobotSpec:
    def test_from_dict_minimal(self) -> None:
        spec = RobotSpec.model_validate({"name": "main"})
        assert spec.name == "main"
        assert spec.type == ""
        assert spec.state is None
        assert spec.action is None

    def test_from_dict_full(self) -> None:
        spec = RobotSpec.model_validate({
            "name": "main",
            "type": "Koch v1.1",
            "state": {"shape": [14], "dtype": "float32"},
            "action": {"shape": [14], "dtype": "float32"},
        })
        assert spec.name == "main"
        assert spec.type == "Koch v1.1"
        assert spec.state is not None
        assert isinstance(spec.state, OrderedTensorSpec)
        assert spec.state.shape == [14]
        assert spec.state.order == []
        assert spec.action is not None
        assert isinstance(spec.action, OrderedTensorSpec)

    def test_from_dict_with_order(self) -> None:
        joints = ["j1", "j2", "j3"]
        spec = RobotSpec.model_validate({
            "name": "main",
            "state": {"shape": [3], "order": joints},
            "action": {"shape": [3], "order": ["a1", "a2", "a3"]},
        })
        assert spec.state is not None
        assert spec.state.order == joints
        assert spec.action is not None
        assert spec.action.order == ["a1", "a2", "a3"]


class TestCameraSpec:
    def test_from_dict_minimal(self) -> None:
        spec = CameraSpec.model_validate({"name": "top"})
        assert spec.name == "top"
        assert spec.shape == []
        assert spec.dtype == "uint8"

    def test_from_dict_full(self) -> None:
        spec = CameraSpec.model_validate({"name": "wrist", "shape": [3, 480, 640], "dtype": "uint8"})
        assert spec.name == "wrist"
        assert spec.shape == [3, 480, 640]


class TestPolicySource:
    def test_defaults(self) -> None:
        source = PolicySource()
        assert source.repo_id == ""
        assert source.class_path == ""

    def test_from_dict(self) -> None:
        source = PolicySource.model_validate({
            "repo_id": "lerobot/act_aloha",
            "class_path": "physicalai.policies.act.ACT",
        })
        assert source.repo_id == "lerobot/act_aloha"
        assert source.class_path == "physicalai.policies.act.ACT"


class TestPolicySpec:
    def test_from_dict_defaults(self) -> None:
        spec = PolicySpec.model_validate({})
        assert spec.name == ""
        assert spec.source.repo_id == ""
        assert spec.source.class_path == ""

    def test_from_dict_full(self) -> None:
        spec = PolicySpec.model_validate({
            "name": "act",
            "source": {
                "repo_id": "lerobot/act_aloha",
                "class_path": "physicalai.policies.act.ACT",
            },
        })
        assert spec.name == "act"
        assert spec.source.repo_id == "lerobot/act_aloha"
        assert spec.source.class_path == "physicalai.policies.act.ACT"


class TestComponentSpec:
    def test_class_path_mode(self) -> None:
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.runners.SinglePass",
            "init_args": {},
        })
        assert spec.class_path == "physicalai.inference.runners.SinglePass"
        assert spec.init_args == {}
        assert spec.type == ""

    def test_class_path_with_init_args(self) -> None:
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.runners.SinglePass",
            "init_args": {"foo": "bar"},
        })
        assert spec.init_args == {"foo": "bar"}

    def test_type_mode_no_extra_params(self) -> None:
        spec = ComponentSpec.model_validate({"type": "single_pass"})
        assert spec.type == "single_pass"
        assert spec.flat_params == {}

    def test_requires_type_or_class_path(self) -> None:
        with pytest.raises(ValidationError, match="requires either"):
            ComponentSpec.model_validate({})

    def test_class_path_takes_precedence(self) -> None:
        spec = ComponentSpec.model_validate({
            "type": "single_pass",
            "class_path": "physicalai.inference.runners.SinglePass",
            "init_args": {"foo": "bar"},
        })
        assert spec.class_path == "physicalai.inference.runners.SinglePass"
        assert spec.type == "single_pass"
        assert spec.init_args == {"foo": "bar"}


class TestInstantiateComponent:
    def test_instantiate_single_pass_class_path(self) -> None:
        spec = ComponentSpec(
            class_path="physicalai.inference.runners.SinglePass",
            init_args={},
        )
        runner = instantiate_component(spec)
        assert isinstance(runner, SinglePass)

    def test_instantiate_type_mode(self) -> None:
        spec = ComponentSpec.model_validate({"type": "single_pass"})
        runner = instantiate_component(spec)
        assert isinstance(runner, SinglePass)

    def test_instantiate_concrete_dataclass(self) -> None:
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.data.features.InferenceFeature",
            "init_args": {"ftype": "STATE", "shape": [3], "name": "state", "dtype": "float32"},
        })

        feature = instantiate_component(InferenceFeature, spec)

        assert feature == InferenceFeature(
            ftype=InferenceFeatureType.STATE,
            shape=(3,),
            name="state",
            dtype=InferenceFeatureDtype.FLOAT32,
        )

    def test_instantiate_uint8_visual_feature(self) -> None:
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.data.features.InferenceFeature",
            "init_args": {"ftype": "VISUAL", "shape": [224, 224, 3], "name": "images.front", "dtype": "uint8"},
        })
        assert instantiate_component(InferenceFeature, spec) == InferenceFeature(
            ftype=InferenceFeatureType.VISUAL,
            shape=(224, 224, 3),
            name="images.front",
            dtype=InferenceFeatureDtype.UINT8,
        )

    def test_instantiate_rejects_invalid_flat_params(self) -> None:
        spec = ComponentSpec.model_validate({"type": "single_pass", "": ""})
        with pytest.raises(TypeError, match="Empty nested key"):
            instantiate_component(spec)

    def test_instantiate_normalize_with_inline_list_stats(self) -> None:
        """Exports inline stats as JSON lists (plus feature metadata); these
        must reach StatsNormalizer, which coerces them to numpy arrays."""
        from physicalai.inference.preprocessors import StatsNormalizer
        from physicalai.inference.preprocessors.base import Preprocessor

        spec = ComponentSpec.model_validate({
            "type": "normalize",
            "mode": "quantiles",
            "stats": {
                "state": {
                    "q01": [-1.0, -2.0, -3.0],
                    "q99": [1.0, 2.0, 3.0],
                    "type": "STATE",
                    "name": "state",
                    "shape": [3],
                },
            },
        })

        normalizer = instantiate_component(Preprocessor, spec)

        assert isinstance(normalizer, StatsNormalizer)
        out = normalizer({"state": np.zeros(3, dtype=np.float32)})
        np.testing.assert_allclose(out["state"], [0.0, 0.0, 0.0])

    def test_instantiate_xr0_with_per_timestep_stats(self) -> None:
        """XR0 exports bake per-timestep ``(T, D)`` stats as nested JSON lists;
        jsonargparse must accept them against the constructor annotations."""
        from physicalai.inference.postprocessors.base import Postprocessor
        from physicalai.inference.preprocessors.base import Preprocessor

        pre_spec = ComponentSpec.model_validate({
            "type": "xr0",
            "max_state_dim": 32,
            "patch_size": 16,
            "merge_size": 2,
            "normalize_state": True,
            "state_mean": [[1.0] * 8],
            "state_std": [[2.0] * 8],
        })
        preprocessor = instantiate_component(Preprocessor, pre_spec)
        assert isinstance(preprocessor, XR0Preprocessor)
        np.testing.assert_allclose(preprocessor._state_mean[:8], 1.0)
        np.testing.assert_allclose(preprocessor._state_std[:8], 2.0)

        post_spec = ComponentSpec.model_validate({
            "type": "xr0_denormalize",
            "action_mode": "delta",
            "action_mean": [[0.0] * 8] * 5,
            "action_std": [[1.0] * 8] * 5,
            "action_dim": 6,
        })
        postprocessor = instantiate_component(Postprocessor, post_spec)
        assert isinstance(postprocessor, XR0Postprocessor)
        assert postprocessor._mean.shape == (5, 8)

    def test_instantiate_xr0_with_image_key_view_map(self) -> None:
        """XR0 exports bake the camera renaming as a JSON object; jsonargparse
        must accept it as a ``dict[str, str]`` constructor argument."""
        from physicalai.inference.preprocessors.base import Preprocessor

        spec = ComponentSpec.model_validate({
            "type": "xr0",
            "max_state_dim": 32,
            "patch_size": 16,
            "merge_size": 2,
            "image_key_view_map": {"images.top_camera": "ego", "images.pov_black_follower_camera": "wrist_left"},
        })
        preprocessor = instantiate_component(Preprocessor, spec)
        assert isinstance(preprocessor, XR0Preprocessor)
        assert preprocessor._image_key_view_map == {
            "images.top_camera": "ego",
            "images.pov_black_follower_camera": "wrist_left",
        }


class TestObservationHistorySpec:
    def test_history_must_be_nested_under_model(self) -> None:
        with pytest.raises(ValidationError, match="must be declared under model"):
            Manifest.model_validate({"observation_history": {"n_obs_steps": 2}})

    def test_loading_history_from_1_0_export_warns(self, tmp_path: Path) -> None:
        path = tmp_path / "manifest.json"
        path.write_text(
            json.dumps({
                "version": "1.0",
                "model": {"observation_history": {"n_obs_steps": 2}},
            })
        )
        with pytest.warns(UserWarning, match="requires manifest version 1.1 or greater"):
            manifest = Manifest.load(path)
        assert manifest.model.observation_history == ObservationHistorySpec(n_obs_steps=2)
        assert manifest.model_dump()["model"]["observation_history"] == {"n_obs_steps": 2, "stride": 1}

    @pytest.mark.parametrize("version", ["1.1", "1.1.0", "1.2", "1.10", "2.0"])
    def test_supported_manifest_versions(self, version: str, recwarn: pytest.WarningsRecorder) -> None:
        manifest = Manifest.model_validate({
            "version": version,
            "model": {"observation_history": {"n_obs_steps": 2}},
        })
        assert manifest.version == version
        assert not recwarn

    @pytest.mark.parametrize("version", ["0.9", "1.0", "1.0.99", "1", "1.x", "1.1rc1", "", "-1.2"])
    def test_history_warns_without_version_1_1(self, version: str) -> None:
        with pytest.warns(UserWarning, match="requires manifest version 1.1 or greater"):
            manifest = Manifest.model_validate({
                "version": version,
                "model": {"observation_history": {"n_obs_steps": 2}},
            })
        assert manifest.version == version
        assert manifest.model.observation_history == ObservationHistorySpec(n_obs_steps=2)

    @pytest.mark.parametrize("history", [None, "omitted"])
    @pytest.mark.parametrize("version", ["1.0", "legacy-version"])
    def test_no_history_preserves_legacy_version_handling(
        self, version: str, history: str | None, recwarn: pytest.WarningsRecorder
    ) -> None:
        data = {} if history == "omitted" else {"model": {"observation_history": history}}
        manifest = Manifest.model_validate({"version": version, **data})
        assert manifest.version == version
        assert manifest.model.observation_history is None
        assert not recwarn

    def test_stride_defaults_to_one(self) -> None:
        assert ObservationHistorySpec(n_obs_steps=3).stride == 1

    def test_only_sampling_settings_are_serialized(self) -> None:
        spec = ObservationHistorySpec(n_obs_steps=3)
        assert spec.model_dump(exclude_defaults=True) == {"n_obs_steps": 3}

    @pytest.mark.parametrize("preprocessor", [None, {"type": "stack_observation_history"}])
    def test_rejects_preprocessor_setting(self, preprocessor: Any) -> None:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            ObservationHistorySpec.model_validate({"n_obs_steps": 3, "preprocessor": preprocessor})

    @pytest.mark.parametrize("field", ["n_obs_steps", "stride"])
    @pytest.mark.parametrize("value", [0, -1, True, False, 1.0, 1.5, "2", None])
    def test_requires_strict_positive_integers(self, field: str, value: Any) -> None:
        with pytest.raises(ValidationError) as exc_info:
            Manifest.model_validate({"model": {"observation_history": {"n_obs_steps": 2, field: value}}})
        assert exc_info.value.errors()[0]["loc"] == ("model", "observation_history", field)

    def test_requires_n_obs_steps(self) -> None:
        with pytest.raises(ValidationError, match="n_obs_steps"):
            ObservationHistorySpec.model_validate({"stride": 2})

    def test_rejects_unknown_config_fields(self) -> None:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            Manifest.model_validate({
                "model": {"observation_history": {"n_obs_steps": 2, "strde": 3}},
            })

    @pytest.mark.parametrize(
        "history",
        [
            None,
            {"n_obs_steps": 1},
            {"n_obs_steps": 3, "stride": 2},
        ],
    )
    def test_manifest_roundtrip(self, tmp_path: Path, history: dict[str, Any] | None) -> None:
        original = Manifest.model_validate({
            "model": {"n_obs_steps": 7, "observation_history": history},
        })
        path = tmp_path / "manifest.json"

        original.save(path)

        loaded = Manifest.load(tmp_path)
        assert loaded == original
        assert loaded.model.n_obs_steps == 7
        data = json.loads(path.read_text())
        assert data["version"] == "1.1"
        assert "observation_history" not in data
        if history is None:
            assert loaded.model.observation_history is None
            assert "observation_history" not in data["model"]
        else:
            assert loaded.model.observation_history == ObservationHistorySpec.model_validate(history)
            assert data["model"]["observation_history"] == history

    @pytest.mark.parametrize("history", [None, "omitted"])
    def test_default_history_is_omitted_from_serialization(self, tmp_path: Path, history: str | None) -> None:
        data = {} if history == "omitted" else {"model": {"observation_history": history}}
        manifest = Manifest.model_validate(data)
        assert manifest.model.observation_history is None
        assert "observation_history" not in manifest.model.model_dump(exclude_defaults=True)
        path = tmp_path / "manifest.json"
        manifest.save(path)
        data = json.loads(path.read_text())
        assert "observation_history" not in data
        assert "observation_history" not in data.get("model", {})


class TestModelSpec:
    def test_defaults(self) -> None:
        spec = ModelSpec()
        assert spec.n_obs_steps == 1
        assert spec.chunk_size is None
        assert "observation_history" in ModelSpec.model_fields
        assert spec.observation_history is None
        assert spec.runner is None
        assert spec.artifacts == {}
        assert spec.preprocessors == []
        assert spec.postprocessors == []
        assert spec.callbacks == []

    def test_chunk_size_omitted_when_none_and_roundtrips_when_set(self, tmp_path: Path) -> None:
        without_chunk = Manifest(policy=PolicySpec(name="act"), model=ModelSpec(artifacts={"onnx": "act.onnx"}))
        explicit_none = Manifest(
            policy=PolicySpec(name="act"),
            model=ModelSpec(chunk_size=None, artifacts={"onnx": "act.onnx"}),
        )
        assert "chunk_size" not in without_chunk.model.model_dump(exclude_defaults=True)
        assert "chunk_size" not in explicit_none.model.model_dump(exclude_defaults=True)

        path_without = tmp_path / "without.json"
        path_none = tmp_path / "none.json"
        without_chunk.save(path_without)
        explicit_none.save(path_none)
        assert path_without.read_text(encoding="utf-8") == path_none.read_text(encoding="utf-8")
        assert "chunk_size" not in json.loads(path_without.read_text(encoding="utf-8"))["model"]

        with_chunk = Manifest(
            policy=PolicySpec(name="act"),
            model=ModelSpec(chunk_size=50, artifacts={"onnx": "act.onnx"}),
        )
        path_with = tmp_path / "with.json"
        with_chunk.save(path_with)
        loaded = Manifest.load(path_with)
        assert loaded.model.chunk_size == 50
        assert json.loads(path_with.read_text(encoding="utf-8"))["model"]["chunk_size"] == 50

    @pytest.mark.parametrize("value", [0, -1, True, False, 1.0, 1.5, "4"])
    def test_chunk_size_requires_strict_positive_integer(self, value: Any) -> None:
        with pytest.raises(ValidationError) as exc_info:
            ModelSpec.model_validate({"chunk_size": value})
        assert exc_info.value.errors()[0]["loc"] == ("chunk_size",)

    def test_unrelated_unknown_fields_remain_ignored(self) -> None:
        assert ModelSpec.model_validate({"custom_field": "value"}) == ModelSpec()

    def test_from_dict_full(self) -> None:
        spec = ModelSpec.model_validate({
            "n_obs_steps": 2,
            "runner": {"type": "single_pass"},
            "artifacts": {"model": "model.onnx"},
            "preprocessors": [
                {"class_path": "myapp.transforms.Normalize", "init_args": {"mean": 0.5}},
            ],
            "postprocessors": [
                {"class_path": "myapp.transforms.Clamp", "init_args": {"low": -1.0, "high": 1.0}},
            ],
            "callbacks": [
                {"type": "rldx1_vtc", "video_length": 3, "video_stride": 2},
            ],
        })
        assert spec.n_obs_steps == 2
        assert spec.runner is not None
        assert spec.runner.type == "single_pass"
        assert spec.artifacts == {"model": "model.onnx"}
        assert len(spec.preprocessors) == 1
        assert len(spec.postprocessors) == 1
        assert len(spec.callbacks) == 1
        assert spec.callbacks[0].type == "rldx1_vtc"
        assert spec.callbacks[0].flat_params == {"video_length": 3, "video_stride": 2}


class TestHardwareSpec:
    def test_defaults(self) -> None:
        spec = HardwareSpec()
        assert spec.robots == []
        assert spec.cameras == []

    def test_from_dict(self) -> None:
        spec = HardwareSpec.model_validate({
            "robots": [{"name": "main", "type": "Koch v1.1"}],
            "cameras": [{"name": "top", "shape": [3, 480, 640]}],
        })
        assert len(spec.robots) == 1
        assert spec.robots[0].name == "main"
        assert len(spec.cameras) == 1
        assert spec.cameras[0].name == "top"


class TestMetadataSpec:
    def test_defaults(self) -> None:
        spec = MetadataSpec()
        assert spec.created_at == ""
        assert spec.created_by == ""

    def test_from_dict(self) -> None:
        spec = MetadataSpec.model_validate({
            "created_at": "2026-01-01T00:00:00Z",
            "created_by": "physicalai",
        })
        assert spec.created_at == "2026-01-01T00:00:00Z"
        assert spec.created_by == "physicalai"


class TestManifestFromDict:
    @pytest.fixture
    def full_manifest_data(self) -> dict[str, Any]:
        return {
            "format": "policy_package",
            "version": "1.0",
            "policy": {
                "name": "act",
                "source": {
                    "repo_id": "lerobot/act_aloha",
                    "class_path": "physicalai.policies.act.ACT",
                },
            },
            "model": {
                "n_obs_steps": 1,
                "runner": {
                    "class_path": "physicalai.inference.runners.SinglePass",
                    "init_args": {},
                },
                "artifacts": {"openvino": "act.xml"},
            },
            "hardware": {
                "robots": [
                    {
                        "name": "main",
                        "type": "Koch v1.1",
                        "state": {"shape": [14], "dtype": "float32"},
                        "action": {"shape": [14], "dtype": "float32"},
                    },
                ],
                "cameras": [
                    {"name": "top", "shape": [3, 480, 640], "dtype": "uint8"},
                ],
            },
        }

    def test_full_manifest(self, full_manifest_data: dict[str, Any]) -> None:
        manifest = Manifest.model_validate(full_manifest_data)

        assert manifest.format == "policy_package"
        assert manifest.version == "1.0"
        assert manifest.policy.name == "act"
        assert manifest.policy.source.class_path == "physicalai.policies.act.ACT"
        assert manifest.model.artifacts == {"openvino": "act.xml"}
        assert manifest.model.runner is not None
        assert manifest.model.runner.class_path == "physicalai.inference.runners.SinglePass"
        assert len(manifest.hardware.robots) == 1
        assert manifest.hardware.robots[0].name == "main"
        assert len(manifest.hardware.cameras) == 1
        assert manifest.hardware.cameras[0].name == "top"

    def test_minimal_manifest(self) -> None:
        manifest = Manifest.model_validate({})

        assert manifest.format == "policy_package"
        assert manifest.version == "1.1"
        assert manifest.policy.name == ""
        assert manifest.model.runner is None
        assert manifest.model.artifacts == {}
        assert manifest.model.preprocessors == []
        assert manifest.model.postprocessors == []
        assert manifest.model.callbacks == []
        assert manifest.hardware.robots == []
        assert manifest.hardware.cameras == []

    def test_unknown_keys_go_to_extra(self) -> None:
        manifest = Manifest.model_validate({
            "custom_domain_key": "value",
            "another_key": 42,
        })
        assert manifest.model_extra == {"custom_domain_key": "value", "another_key": 42}

    def test_preprocessors_parsed(self) -> None:
        manifest = Manifest.model_validate({
            "model": {
                "preprocessors": [
                    {"class_path": "myapp.transforms.Normalize", "init_args": {"mean": 0.5}},
                    {"class_path": "myapp.transforms.Resize", "init_args": {}},
                ],
            },
        })
        assert len(manifest.model.preprocessors) == 2
        assert manifest.model.preprocessors[0].class_path == "myapp.transforms.Normalize"
        assert manifest.model.preprocessors[0].init_args == {"mean": 0.5}
        assert manifest.model.preprocessors[1].class_path == "myapp.transforms.Resize"

    def test_postprocessors_parsed(self) -> None:
        manifest = Manifest.model_validate({
            "model": {
                "postprocessors": [
                    {"class_path": "myapp.transforms.Clamp", "init_args": {"low": -1.0, "high": 1.0}},
                ],
            },
        })
        assert len(manifest.model.postprocessors) == 1
        assert manifest.model.postprocessors[0].class_path == "myapp.transforms.Clamp"
        assert manifest.model.postprocessors[0].init_args == {"low": -1.0, "high": 1.0}

    def test_callback_instantiation_from_registered_name(self) -> None:
        spec = ComponentSpec.model_validate({
            "type": "rldx1_vtc",
            "video_length": 3,
            "video_stride": 2,
        })

        callback = instantiate_component(spec)

        assert isinstance(callback, Rldx1VtcWindowCallback)
        assert callback._video_length == 3
        assert callback._video_stride == 2

    def test_runner_instantiation_from_manifest(self, full_manifest_data: dict[str, Any]) -> None:
        manifest = Manifest.model_validate(full_manifest_data)
        assert manifest.model.runner is not None
        runner = instantiate_component(manifest.model.runner)
        assert isinstance(runner, SinglePass)


class TestManifestFromFile:
    def test_load_from_file_path(self, tmp_path: Path) -> None:
        manifest_data = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "act"},
            "model": {"artifacts": {"onnx": "act.onnx"}},
        }
        manifest_path = tmp_path / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest_data, f)

        manifest = Manifest.load(manifest_path)
        assert manifest.policy.name == "act"
        assert manifest.model.artifacts == {"onnx": "act.onnx"}

    def test_load_from_directory(self, tmp_path: Path) -> None:
        manifest_data = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "diffusion"},
            "model": {"artifacts": {"onnx": "diffusion.onnx"}},
        }
        manifest_path = tmp_path / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest_data, f)

        manifest = Manifest.load(tmp_path)
        assert manifest.policy.name == "diffusion"

    def test_load_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Manifest not found"):
            Manifest.load(tmp_path / "nonexistent.json")

    def test_load_directory_without_manifest(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Manifest not found"):
            Manifest.load(tmp_path)


class TestManifestSerialization:
    def test_roundtrip(self, tmp_path: Path) -> None:
        original = Manifest(
            policy=PolicySpec(
                name="act",
                source=PolicySource(class_path="test.ACT"),
            ),
            model=ModelSpec(
                runner=ComponentSpec(
                    class_path="physicalai.inference.runners.SinglePass",
                    init_args={},
                ),
                artifacts={"openvino": "act.xml"},
            ),
            hardware=HardwareSpec(
                robots=[RobotSpec(name="main", type="Koch", state=OrderedTensorSpec(shape=[14]))],
                cameras=[CameraSpec(name="top", shape=[3, 480, 640])],
            ),
        )

        path = tmp_path / "manifest.json"
        original.save(path)

        loaded = Manifest.load(path)
        assert loaded.policy.name == "act"
        assert loaded.model.artifacts == {"openvino": "act.xml"}
        assert loaded.model.runner is not None
        assert loaded.model.runner.class_path == "physicalai.inference.runners.SinglePass"
        assert len(loaded.hardware.robots) == 1
        assert loaded.hardware.robots[0].name == "main"
        assert len(loaded.hardware.cameras) == 1
        assert loaded.hardware.cameras[0].name == "top"

    def test_to_dict_omits_empty_optional_sections(self) -> None:
        manifest = Manifest(policy=PolicySpec(name="test"))
        data = manifest.model_dump(exclude_defaults=True)

        assert data["policy"]["name"] == "test"

    def test_roundtrip_with_preprocessors_postprocessors(self, tmp_path: Path) -> None:
        original = Manifest(
            policy=PolicySpec(name="act"),
            model=ModelSpec(
                artifacts={"onnx": "act.onnx"},
                preprocessors=[
                    ComponentSpec(class_path="myapp.transforms.Normalize", init_args={"mean": 0.5}),
                ],
                postprocessors=[
                    ComponentSpec(class_path="myapp.transforms.Clamp", init_args={"low": -1.0, "high": 1.0}),
                    ComponentSpec(class_path="myapp.transforms.Scale", init_args={"factor": 2.0}),
                ],
            ),
        )

        path = tmp_path / "manifest.json"
        original.save(path)

        loaded = Manifest.load(path)
        assert len(loaded.model.preprocessors) == 1
        assert loaded.model.preprocessors[0].class_path == "myapp.transforms.Normalize"
        assert loaded.model.preprocessors[0].init_args == {"mean": 0.5}
        assert len(loaded.model.postprocessors) == 2
        assert loaded.model.postprocessors[0].class_path == "myapp.transforms.Clamp"
        assert loaded.model.postprocessors[1].class_path == "myapp.transforms.Scale"
        assert loaded.model.postprocessors[1].init_args == {"factor": 2.0}

    def test_to_dict_includes_nonempty_processors(self) -> None:
        manifest = Manifest(
            model=ModelSpec(
                preprocessors=[ComponentSpec(class_path="a.B", init_args={"x": 1})],
                postprocessors=[ComponentSpec(class_path="c.D", init_args={})],
            ),
        )
        data = manifest.model_dump(exclude_defaults=True)

        model_data = data["model"]
        assert "preprocessors" in model_data
        assert len(model_data["preprocessors"]) == 1
        assert model_data["preprocessors"][0]["class_path"] == "a.B"
        assert model_data["preprocessors"][0]["init_args"] == {"x": 1}

        assert "postprocessors" in model_data
        assert len(model_data["postprocessors"]) == 1
        assert model_data["postprocessors"][0]["class_path"] == "c.D"


class TestComponentSpecFromClass:
    def test_single_pass(self) -> None:
        spec = ComponentSpec.from_class(SinglePass)
        assert "SinglePass" in spec.class_path
        assert spec.init_args == {}

    def test_missing_required_param_raises_type_error(self) -> None:
        class _RequiresParam:
            def __init__(self, required_arg: int) -> None:
                self.required_arg = required_arg

        with pytest.raises(TypeError, match="Missing required parameters"):
            ComponentSpec.from_class(_RequiresParam)


class TestPolicyNameFromClassPath:
    @pytest.mark.parametrize(
        ("class_path", "expected"),
        [
            ("physicalai.policies.act.policy.ACT", "policy"),
            ("physicalai.policies.pi0.Pi0", "pi0"),
            ("ab", ""),
            ("", ""),
        ],
    )
    def test_extraction(self, class_path: str, expected: str) -> None:
        assert _policy_name_from_class_path(class_path) == expected


class TestPydanticValidation:
    def test_tensor_spec_negative_shape(self) -> None:
        with pytest.raises(ValidationError):
            TensorSpec(shape=[-1, 3])

    def test_tensor_spec_empty_dtype(self) -> None:
        with pytest.raises(ValidationError):
            TensorSpec(shape=[3], dtype="")

    def test_component_spec_empty_both_raises(self) -> None:
        with pytest.raises(ValidationError, match="requires either"):
            ComponentSpec.model_validate({})

    def test_component_spec_type_only_is_valid(self) -> None:
        spec = ComponentSpec.model_validate({"type": "single_pass"})
        assert spec.type == "single_pass"

    def test_component_spec_class_path_only_is_valid(self) -> None:
        spec = ComponentSpec(class_path="single_pass")
        assert spec.class_path == "single_pass"

    def test_camera_spec_wrong_shape_length(self) -> None:
        with pytest.raises(ValidationError):
            CameraSpec(name="top", shape=[3, 480])

    def test_camera_spec_empty_shape_is_valid(self) -> None:
        spec = CameraSpec(name="top")
        assert spec.shape == []


class TestComponentRegistry:
    def test_register_and_resolve(self) -> None:
        reg = ComponentRegistry()
        reg.register("my_comp", "mypackage.module.MyClass")
        assert reg.resolve("my_comp") == "mypackage.module.MyClass"

    def test_resolve_passthrough_for_unregistered(self) -> None:
        reg = ComponentRegistry()
        assert reg.resolve("some.full.ClassPath") == "some.full.ClassPath"

    def test_contains(self) -> None:
        reg = ComponentRegistry()
        reg.register("x", "a.B")
        assert "x" in reg
        assert "y" not in reg

    def test_entries_returns_copy(self) -> None:
        reg = ComponentRegistry()
        reg.register("a", "x.Y")
        entries = reg.entries()
        entries["b"] = "z.W"
        assert "b" not in reg

    def test_component_registry_has_runners(self) -> None:
        assert "single_pass" in component_registry
        assert component_registry.resolve("single_pass") == "physicalai.inference.runners.SinglePass"


class TestResolveArtifact:
    def test_resolves_relative_type_based_artifact(self, tmp_path: Path) -> None:
        spec = ComponentSpec.model_validate({"type": "normalize", "artifact": "stats.safetensors"})
        resolved = resolve_artifact(spec, tmp_path)
        assert resolved.flat_params["artifact"] == str(tmp_path / "stats.safetensors")

    def test_accepts_absolute_artifact_inside_export_dir(self, tmp_path: Path) -> None:
        absolute = str(tmp_path / "stats.safetensors")
        spec = ComponentSpec.model_validate({"type": "normalize", "artifact": absolute})
        resolved = resolve_artifact(spec, tmp_path)
        assert Path(resolved.flat_params["artifact"]).is_relative_to(tmp_path.resolve())

    def test_resolves_relative_class_path_based_artifact(self, tmp_path: Path) -> None:
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.preprocessors.StatsNormalizer",
            "init_args": {"artifact": "stats.safetensors"},
        })
        resolved = resolve_artifact(spec, tmp_path)
        assert resolved.init_args["artifact"] == str(tmp_path / "stats.safetensors")

    def test_accepts_absolute_artifact_inside_export_dir_class_path(self, tmp_path: Path) -> None:
        absolute = str(tmp_path / "stats.safetensors")
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.preprocessors.StatsNormalizer",
            "init_args": {"artifact": absolute},
        })
        resolved = resolve_artifact(spec, tmp_path)
        assert Path(resolved.init_args["artifact"]).is_relative_to(tmp_path.resolve())

    def test_no_artifact_returns_spec_unchanged(self, tmp_path: Path) -> None:
        spec = ComponentSpec.model_validate({"type": "single_pass"})
        resolved = resolve_artifact(spec, tmp_path)
        assert resolved is spec

    def test_preserves_other_params(self, tmp_path: Path) -> None:
        spec = ComponentSpec.model_validate({
            "type": "normalize",
            "artifact": "stats.safetensors",
            "mode": "mean_std",
        })
        resolved = resolve_artifact(spec, tmp_path)
        assert resolved.flat_params["mode"] == "mean_std"
        assert resolved.flat_params["artifact"] == str(tmp_path / "stats.safetensors")

    def test_rejects_traversal_in_type_based_artifact(self, tmp_path: Path) -> None:
        spec = ComponentSpec.model_validate({"type": "normalize", "artifact": "../../etc/passwd"})
        with pytest.raises(ValueError, match="escapes the export directory"):
            resolve_artifact(spec, tmp_path)

    def test_rejects_traversal_in_class_path_based_artifact(self, tmp_path: Path) -> None:
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.preprocessors.StatsNormalizer",
            "init_args": {"artifact": "../../etc/passwd"},
        })
        with pytest.raises(ValueError, match="escapes the export directory"):
            resolve_artifact(spec, tmp_path)

    def test_rejects_absolute_artifact_outside_export_dir(self, tmp_path: Path) -> None:
        # Regression: absolute paths previously bypassed the containment check entirely.
        outside = str(tmp_path.parent / "other" / "secret.bin")
        spec = ComponentSpec.model_validate({"type": "normalize", "artifact": outside})
        with pytest.raises(ValueError, match="escapes the export directory"):
            resolve_artifact(spec, tmp_path)

    def test_rejects_absolute_artifact_outside_export_dir_class_path(self, tmp_path: Path) -> None:
        outside = str(tmp_path.parent / "other" / "secret.bin")
        spec = ComponentSpec.model_validate({
            "class_path": "physicalai.inference.preprocessors.StatsNormalizer",
            "init_args": {"artifact": outside},
        })
        with pytest.raises(ValueError, match="escapes the export directory"):
            resolve_artifact(spec, tmp_path)

    def test_hf_hub_symlink_sibling_files_discoverable(self, tmp_path: Path) -> None:
        """The resolved artifact path must keep sibling files (e.g. OV .bin) discoverable.

        OpenVINO expects model.bin to live next to model.xml.  If resolve_artifact
        followed the HF Hub symlink and returned the blob path, OV would look for
        the .bin inside blobs/ where it does not exist.
        """
        blob_xml = tmp_path / "blobs" / "sha256_xml"
        blob_bin = tmp_path / "blobs" / "sha256_bin"
        blob_xml.parent.mkdir()
        blob_xml.write_bytes(b"<xml/>")
        blob_bin.write_bytes(b"bin-weights")

        snapshot_dir = tmp_path / "snapshot"
        snapshot_dir.mkdir()
        (snapshot_dir / "model.xml").symlink_to(Path("../blobs/sha256_xml"))
        (snapshot_dir / "model.bin").symlink_to(Path("../blobs/sha256_bin"))

        spec = ComponentSpec.model_validate({"type": "normalize", "artifact": "model.xml"})
        resolved = resolve_artifact(spec, snapshot_dir)

        artifact_path = Path(resolved.flat_params["artifact"])
        sibling_bin = artifact_path.with_suffix(".bin")
        assert sibling_bin.exists(), (
            f"Expected {sibling_bin} to exist next to the artifact, but artifact resolved to {artifact_path}"
        )
