# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for InferenceModel and inference runners."""

from __future__ import annotations

import json
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from typing_extensions import override
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from loguru import logger

from physicalai.inference.adapters import RuntimeAdapter
from physicalai.inference.constants import RTC_INPUTS
from physicalai.inference.manifest import ComponentSpec, Manifest, ModelSpec, ObservationHistorySpec
from physicalai.inference.model import InferenceModel
from physicalai.inference.postprocessors.action_chunk_trimmer import ActionChunkTrimmer
from physicalai.inference.postprocessors.action_normalizer import ActionNormalizer
from physicalai.inference.postprocessors.base import Postprocessor
from physicalai.inference.preprocessors.base import Preprocessor
from physicalai.inference.preprocessors.observation_history import ObservationWindow, StackObservationHistory
from physicalai.inference.runners import (
    InferenceRunner,
    SinglePass,
    get_runner,
)
from physicalai.runtime.action_sources.observation_history import ObservationHistory


class TestAdapter(RuntimeAdapter):
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._input_names: list[str] = []
        self._output_names: list[str] = []

    def load(self, model_path: Path | str) -> None:
        pass

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {}

    @property
    def input_names(self) -> list[str]:
        return []

    @property
    def output_names(self) -> list[str]:
        return []


def _make_export_dir(
    tmp_path: Path,
    *,
    use_action_queue: bool = True,  # noqa: ARG001
    chunk_size: int = 10,  # noqa: ARG001
    policy_class: str = "physicalai.policies.act.ACT",
    backend: str = "openvino",
) -> Path:
    export_dir = tmp_path / "exports"
    export_dir.mkdir(exist_ok=True)
    artifact = "act.xml" if backend == "openvino" else f"act.{backend}"
    manifest = {
        "format": "policy_package",
        "version": "1.0",
        "policy": {
            "name": "act",
            "source": {"class_path": policy_class},
        },
        "model": {
            "artifacts": {backend: artifact},
            "runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
        },
    }
    with (export_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f)
    (export_dir / artifact).touch()
    if artifact.endswith(".xml"):
        (export_dir / artifact.replace(".xml", ".bin")).touch()
    return export_dir


def _make_manifest_export_dir(
    tmp_path: Path,
    *,
    kind: str = "single_pass",
    chunk_size: int = 10,
    backend: str = "openvino",
    artifact_file: str = "act.xml",
) -> Path:
    export_dir = tmp_path / "exports_manifest"
    export_dir.mkdir(exist_ok=True)

    runner_spec: dict = {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}}

    manifest = {
        "format": "policy_package",
        "version": "1.0",
        "policy": {
            "name": "act",
            "source": {"class_path": "physicalai.policies.act.ACT"},
        },
        "model": {
            "artifacts": {backend: artifact_file},
            "runner": runner_spec,
        },
    }
    with (export_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f)

    (export_dir / artifact_file).touch()
    if artifact_file.endswith(".xml"):
        (export_dir / artifact_file.replace(".xml", ".bin")).touch()
    return export_dir


@pytest.fixture
def mock_adapter():
    adapter = MagicMock()
    adapter.input_names = ["state", "images"]
    adapter.output_names = ["actions"]
    adapter.predict.return_value = {"actions": np.random.randn(1, 10, 2)}
    adapter.default_device.return_value = "cpu"
    return adapter


@pytest.fixture
def sample_observation() -> dict[str, np.ndarray]:
    return {
        "state": np.random.randn(1, 4).astype(np.float32),
        "images": np.random.randn(1, 3, 224, 224).astype(np.float32),
    }


@pytest.fixture
def _patch_adapter(mock_adapter: MagicMock):
    with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
        yield


@pytest.fixture
def mock_export_dir_no_queue(tmp_path: Path) -> Path:
    return _make_export_dir(tmp_path, use_action_queue=False, chunk_size=1)


@pytest.mark.usefixtures("_patch_adapter")
class TestInferenceModelInit:
    def test_init_with_valid_directory(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path)
        model = InferenceModel(export_dir)

        assert model.export_dir == export_dir
        assert model.policy_name == "act"
        assert model.backend == "openvino"
        assert isinstance(model.runner, SinglePass)

    def test_init_logs_load_phases(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path)
        messages: list[str] = []
        handler_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")

        try:
            InferenceModel(export_dir)
        finally:
            logger.remove(handler_id)

        joined = "\n".join(messages)
        assert "Loading policy from" in joined
        assert "Loaded manifest:" in joined
        assert "Compiling openvino model on" in joined
        assert "Model compiled in" in joined
        assert "InferenceModel ready" in joined

    def test_init_with_nonexistent_directory(self) -> None:
        with pytest.raises(FileNotFoundError, match="Export directory not found"):
            InferenceModel("/nonexistent/path")

    @pytest.mark.parametrize(
        ("backend_str", "expected", "file_ext"),
        [
            ("openvino", "openvino", ".xml"),
            ("onnx", "onnx", ".onnx"),
        ],
    )
    def test_init_with_explicit_backend(
        self,
        tmp_path: Path,
        backend_str: str,
        expected: str,
        file_ext: str,
    ) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        (export_dir / f"model{file_ext}").touch()

        assert InferenceModel(export_dir, backend=backend_str).backend == expected

    def test_init_auto_selects_single_pass_runner(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path, use_action_queue=False, chunk_size=1)
        assert isinstance(InferenceModel(export_dir).runner, SinglePass)

    def test_init_with_explicit_runner(self, tmp_path: Path) -> None:
        explicit_runner = SinglePass()
        model = InferenceModel(_make_export_dir(tmp_path), runner=explicit_runner)
        assert model.runner is explicit_runner


@pytest.mark.usefixtures("_patch_adapter")
class TestManifestModelInit:
    def test_init_from_manifest_json(self, tmp_path: Path) -> None:
        model = InferenceModel(_make_manifest_export_dir(tmp_path))

        assert model.policy_name == "act"
        assert model.backend == "openvino"
        assert isinstance(model.runner, SinglePass)

    def test_init_from_manifest_single_pass(self, tmp_path: Path) -> None:
        model = InferenceModel(
            _make_manifest_export_dir(tmp_path, kind="single_pass", backend="onnx", artifact_file="act.onnx"),
        )
        assert model.policy_name == "act"
        assert model.backend == "onnx"
        assert isinstance(model.runner, SinglePass)

    def test_backend_detected_from_manifest_artifacts(self, tmp_path: Path) -> None:
        export_dir = tmp_path / "exports_artifacts"
        export_dir.mkdir()
        manifest = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "act"},
            "model": {"artifacts": {"onnx": "act.onnx"}},
        }
        with (export_dir / "manifest.json").open("w") as f:
            json.dump(manifest, f)
        (export_dir / "act.onnx").touch()

        assert InferenceModel(export_dir).backend == "onnx"


@pytest.mark.usefixtures("_patch_adapter")
class TestManifestLoading:
    def test_no_manifest_fallback(self, tmp_path: Path) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        (export_dir / "model.onnx").touch()

        model = InferenceModel(export_dir)
        assert model.manifest.policy.name == ""
        assert model.manifest.model.runner is None


class TestAutoDetection:
    @pytest.mark.parametrize(
        ("policy_class", "expected_name"),
        [
            ("physicalai.policies.act.ACT", "act"),
            ("physicalai.policies.diffusion.Diffusion", "diffusion"),
            ("physicalai.policies.dummy.Dummy", "dummy"),
        ],
    )
    def test_policy_detection(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        policy_class: str,
        expected_name: str,
    ) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        manifest = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": expected_name, "source": {"class_path": policy_class}},
            "model": {"artifacts": {"openvino": f"{expected_name}.xml"}},
        }
        with (export_dir / "manifest.json").open("w") as f:
            json.dump(manifest, f)
        (export_dir / f"{expected_name}.xml").touch()

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            assert InferenceModel(export_dir).policy_name == expected_name

    @pytest.mark.parametrize(
        ("file_ext", "expected_backend"),
        [(".xml", "openvino"), (".onnx", "onnx")],
    )
    def test_backend_detection(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        file_ext: str,
        expected_backend: str,
    ) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        (export_dir / f"model{file_ext}").touch()

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            assert InferenceModel(export_dir).backend == expected_backend

    @pytest.mark.parametrize("cuda_available", [True, False])
    @pytest.mark.parametrize(
        ("backend_file", "backend_type"),
        [
            ("model.xml", "openvino"),
            ("model.onnx", "onnx"),
        ],
    )
    def test_device_detection(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        backend_file: str,
        backend_type: str,
        cuda_available: bool,
    ) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        (export_dir / backend_file).touch()

        expected_device = "CPU" if backend_type == "openvino" else ("cuda" if cuda_available else "cpu")
        mock_adapter.default_device.return_value = expected_device

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            assert InferenceModel(export_dir, device="auto").device == expected_device

    def test_device_setting(self, tmp_path: Path) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        (export_dir / "model.onnx").touch()

        with patch("physicalai.inference.model.get_adapter", return_value=TestAdapter(device="xpu")):
            assert InferenceModel(export_dir, device="xpu").device == "xpu"


@pytest.mark.usefixtures("_patch_adapter")
class TestSelectAction:
    def test_call_returns_dict(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        sample_observation: dict[str, np.ndarray],
    ) -> None:
        model = InferenceModel(_make_export_dir(tmp_path, use_action_queue=False, chunk_size=1))
        mock_adapter.predict.return_value = {"actions": np.random.randn(1, 1, 2)}

        outputs = model(sample_observation)

        assert isinstance(outputs, dict)
        assert "actions" in outputs

    def test_call_with_normalizer_provides_action_key(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        sample_observation: dict[str, np.ndarray],
    ) -> None:
        model = InferenceModel(_make_export_dir(tmp_path, use_action_queue=False, chunk_size=1))
        mock_adapter.predict.return_value = {"actions": np.random.randn(1, 1, 2)}
        model.postprocessors = [ActionNormalizer()]

        outputs = model(sample_observation)

        assert isinstance(outputs, dict)
        assert "action" in outputs
        assert outputs["action"].shape == (1, 2)

    def test_call_and_prediction_consistent(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        sample_observation: dict[str, np.ndarray],
    ) -> None:
        model = InferenceModel(_make_export_dir(tmp_path, use_action_queue=False, chunk_size=1))
        model.postprocessors = [ActionNormalizer()]
        fixed_output = np.random.randn(1, 1, 2)

        mock_adapter.predict.return_value = {"actions": fixed_output.copy()}
        outputs_call = model(sample_observation)

        mock_adapter.predict.return_value = {"actions": fixed_output.copy()}
        action_chunk = model.predict_action_chunk(sample_observation)

        np.testing.assert_array_equal(outputs_call["action"], action_chunk)


@pytest.mark.usefixtures("_patch_adapter")
class TestInputPreparation:
    def test_filters_to_adapter_input_names(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        mock_adapter.input_names = ["state", "images"]
        model = InferenceModel(_make_export_dir(tmp_path))

        inputs = {
            "state": np.random.randn(1, 4).astype(np.float32),
            "images": np.random.randn(1, 3, 224, 224).astype(np.float32),
            "action": np.random.randn(1, 2).astype(np.float32),
            "episode_index": np.array([0]),
        }
        result = model._prepare_inputs(inputs)

        assert set(result.keys()) == {"state", "images"}
        np.testing.assert_array_equal(result["state"], inputs["state"])

    def test_passthrough_when_no_input_names(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        mock_adapter.input_names = []
        model = InferenceModel(_make_export_dir(tmp_path))
        inputs = {"state": np.random.randn(1, 4).astype(np.float32)}

        assert model._prepare_inputs(inputs) is inputs

    def test_nested_payload_flattening(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        model = InferenceModel(_make_export_dir(tmp_path))
        mock_adapter.input_names = ["state", "images.top"]

        inputs = {
            "state": np.random.randn(1, 4).astype(np.float32),
            "images": {"top": np.random.randn(1, 3, 224, 224).astype(np.float32)},
            "action": np.random.randn(1, 2).astype(np.float32),
        }
        result = model._prepare_inputs(inputs)
        assert set(result.keys()) == {"state", "images.top"}


class TestPrepareInputsCollision:
    def _call(self, inputs: dict, expected_keys: list[str]) -> dict:
        mock = types.SimpleNamespace()
        mock.adapter = types.SimpleNamespace(input_names=expected_keys)
        return InferenceModel._prepare_inputs(mock, inputs)  # type: ignore[arg-type]

    def test_flat_key_accepted(self) -> None:
        arr = np.zeros((1,))
        result = self._call({"obs.image": arr}, ["obs.image"])
        assert result["obs.image"] is arr

    def test_nested_key_accepted(self) -> None:
        arr = np.zeros((1,))
        result = self._call({"obs": {"image": arr}}, ["obs.image"])
        assert result["obs.image"] is arr

    def test_flat_and_nested_collision_raises(self) -> None:
        # Regression: previously silently returned different tensors depending on insertion order.
        arr_a, arr_b = np.zeros((2,)), np.ones((3,))
        with pytest.raises(ValueError, match="collision"):
            self._call({"obs.image": arr_a, "obs": {"image": arr_b}}, ["obs.image"])

    def test_collision_detected_regardless_of_insertion_order(self) -> None:
        arr_a, arr_b = np.zeros((2,)), np.ones((3,))
        with pytest.raises(ValueError, match="collision"):
            self._call({"obs": {"image": arr_b}, "obs.image": arr_a}, ["obs.image"])


def _make_camera_export_dir(tmp_path: Path, cameras: list[str]) -> Path:
    export_dir = _make_export_dir(tmp_path)
    manifest_path = export_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model"]["input_features"] = [
        {
            "class_path": "physicalai.inference.data.features.InferenceFeature",
            "init_args": {"ftype": "VISUAL", "shape": [3, 4, 4], "name": f"images.{camera}", "dtype": "float32"},
        }
        for camera in cameras
    ]
    manifest_path.write_text(json.dumps(manifest))
    return export_dir


class _RecordInputs(Preprocessor):
    def __init__(self) -> None:
        self.seen: dict = {}

    @override
    def __call__(self, inputs: dict) -> dict:
        self.seen = inputs
        return inputs


@pytest.mark.usefixtures("_patch_adapter")
class TestCameraOrder:
    """Cameras reach the preprocessors in the order the manifest declares them."""

    @pytest.fixture(autouse=True)
    def _passthrough_adapter(self, mock_adapter: MagicMock) -> None:
        mock_adapter.input_names = []

    @staticmethod
    def _image(value: float) -> np.ndarray:
        return np.full((1, 3, 4, 4), value, dtype=np.float32)

    def test_flat_cameras_follow_manifest_order(self, tmp_path: Path) -> None:
        record = _RecordInputs()
        model = InferenceModel(_make_camera_export_dir(tmp_path, ["wrist", "overview"]), preprocessors=[record])

        model({"state": np.zeros((1, 2)), "images.overview": self._image(1), "images.wrist": self._image(0)})

        assert list(record.seen) == ["state", "images.wrist", "images.overview"]
        assert record.seen["images.wrist"].max() == 0

    def test_nested_cameras_follow_manifest_order(self, tmp_path: Path) -> None:
        record = _RecordInputs()
        model = InferenceModel(_make_camera_export_dir(tmp_path, ["wrist", "overview"]), preprocessors=[record])

        model({"images": {"overview": self._image(1), "wrist": self._image(0)}})

        assert list(record.seen["images"]) == ["wrist", "overview"]

    def test_inputs_in_order_are_passed_through(self, tmp_path: Path) -> None:
        record = _RecordInputs()
        model = InferenceModel(_make_camera_export_dir(tmp_path, ["wrist", "overview"]), preprocessors=[record])
        inputs = {"images.wrist": self._image(0), "images.overview": self._image(1)}

        model(inputs)

        assert record.seen is inputs

    def test_unknown_cameras_keep_their_order_and_warn_once(self, tmp_path: Path) -> None:
        record = _RecordInputs()
        model = InferenceModel(_make_camera_export_dir(tmp_path, ["wrist", "overview"]), preprocessors=[record])
        messages: list[str] = []
        handler_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")

        try:
            for _ in range(2):
                model({"images.top": self._image(1), "images.wrist": self._image(0)})
        finally:
            logger.remove(handler_id)

        assert list(record.seen) == ["images.top", "images.wrist"]
        assert sum("do not match the trained cameras" in message for message in messages) == 1

    def test_pi05_stacks_cameras_in_training_order(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        from physicalai.inference.preprocessors.pi05 import Pi05Preprocessor

        model = InferenceModel(
            _make_camera_export_dir(tmp_path, ["wrist", "overview"]),
            preprocessors=[Pi05Preprocessor(image_resolution=(4, 4))],
        )

        model({"state": np.zeros((1, 2)), "images.overview": self._image(1), "images.wrist": self._image(0)})

        stacked = mock_adapter.predict.call_args.args[0]["images"]
        assert stacked[0].max() == -1  # wrist (0.0) normalized to [-1, 1]
        assert stacked[1].min() == 1  # overview (1.0)


def _state_feature(shape: list[int], name: str = "state") -> dict:
    return {
        "class_path": "physicalai.inference.data.features.InferenceFeature",
        "init_args": {"ftype": "STATE", "shape": shape, "name": name, "dtype": "float32"},
    }


def _make_feature_export_dir(tmp_path: Path, features: list[dict]) -> Path:
    export_dir = _make_export_dir(tmp_path)
    manifest_path = export_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model"]["input_features"] = features
    manifest_path.write_text(json.dumps(manifest))
    return export_dir


@pytest.mark.usefixtures("_patch_adapter")
class TestStateWidth:
    """A state with a different width than the policy was trained on fails with a clear error."""

    @pytest.fixture(autouse=True)
    def _passthrough_adapter(self, mock_adapter: MagicMock) -> None:
        mock_adapter.input_names = []

    def test_matching_width_runs(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        record = _RecordInputs()
        model = InferenceModel(_make_feature_export_dir(tmp_path, [_state_feature([7])]), preprocessors=[record])

        model({"state": np.zeros((1, 7), dtype=np.float32)})

        assert record.seen["state"].shape == (1, 7)
        mock_adapter.predict.assert_called_once()

    def test_different_width_raises_before_the_pipeline(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        record = _RecordInputs()
        model = InferenceModel(_make_feature_export_dir(tmp_path, [_state_feature([7])]), preprocessors=[record])

        with pytest.raises(ValueError, match=r"Observation 'state' has 14 values but the policy was trained on 7"):
            model({"state": np.zeros((1, 14), dtype=np.float32)})

        assert record.seen == {}
        mock_adapter.predict.assert_not_called()

    def test_select_action_raises_too(self, tmp_path: Path) -> None:
        model = InferenceModel(_make_feature_export_dir(tmp_path, [_state_feature([7])]))

        with pytest.raises(ValueError, match="trained on 7"):
            model.select_action({"state": np.zeros((1, 14), dtype=np.float32)})

    def test_runtime_stops_before_sending_a_command(self, tmp_path: Path) -> None:
        from physicalai.runtime import PolicySource, RobotRuntime, SyncExecution

        robot = MagicMock()
        robot.joint_names = [f"joint_{i}" for i in range(14)]
        robot.get_observation.return_value = types.SimpleNamespace(
            state=np.zeros(14, dtype=np.float32),
            joint_positions=np.zeros(14, dtype=np.float32),
            images=None,
        )
        model = InferenceModel(_make_feature_export_dir(tmp_path, [_state_feature([7])]))
        runtime = RobotRuntime(robot=robot, action_source=PolicySource(model=model, execution=SyncExecution()), fps=10)

        with runtime, pytest.raises(ValueError, match="trained on 7"):
            runtime.run(duration_s=1.0)

        robot.send_action.assert_not_called()
        assert runtime.last_run_reason == "error"

    @pytest.mark.parametrize(("width", "raises"), [(7, False), (14, True)])
    def test_compares_the_last_axis_of_a_history(self, tmp_path: Path, width: int, *, raises: bool) -> None:
        model = InferenceModel(_make_feature_export_dir(tmp_path, [_state_feature([7])]))
        history = np.zeros((1, 2, width), dtype=np.float32)

        if raises:
            with pytest.raises(ValueError, match=f"has {width} values"):
                model({"state": history})
        else:
            model({"state": history})

    @pytest.mark.parametrize(
        ("features", "inputs"),
        [
            pytest.param([], {"state": np.zeros((1, 14))}, id="no-state-feature"),
            pytest.param(
                [_state_feature([7]), _state_feature([3], name="state.extra")],
                {"state": np.zeros((1, 14))},
                id="two-state-features",
            ),
            pytest.param([_state_feature([])], {"state": np.zeros((1, 14))}, id="no-declared-width"),
            pytest.param([_state_feature([-1])], {"state": np.zeros((1, 14))}, id="dynamic-width"),
            pytest.param([_state_feature([7])], {"images": np.zeros((1, 3, 4, 4))}, id="no-state-input"),
        ],
    )
    def test_skips_the_check_without_one_known_width(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        features: list[dict],
        inputs: dict[str, np.ndarray],
    ) -> None:
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))

        model(inputs)

        mock_adapter.predict.assert_called_once()


@pytest.mark.usefixtures("_patch_adapter")
class TestModelPathResolution:
    @pytest.mark.parametrize(
        ("backend", "file_ext"),
        [
            ("openvino", ".xml"),
            ("onnx", ".onnx"),
        ],
    )
    def test_get_model_path_with_policy_name(self, tmp_path: Path, backend: str, file_ext: str) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        model_file = export_dir / f"act{file_ext}"
        model_file.touch()

        assert InferenceModel(export_dir, policy_name="act", backend=backend)._get_model_path() == model_file

    def test_get_model_path_without_policy_name(self, tmp_path: Path) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        model_file = export_dir / "model.onnx"
        model_file.touch()

        assert InferenceModel(export_dir, policy_name=None, backend="onnx")._get_model_path() == model_file

    def test_get_model_path_not_found(self, tmp_path: Path) -> None:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        manifest = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "act", "source": {"class_path": "physicalai.policies.act.ACT"}},
        }
        with (export_dir / "manifest.json").open("w") as f:
            json.dump(manifest, f)

        with pytest.raises(FileNotFoundError, match="No .* model file found"):
            InferenceModel(export_dir, backend="onnx")._get_model_path()

    @staticmethod
    def _make_export_dir(tmp_path: Path, declared: str, files: list[str]) -> Path:
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        manifest = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "act", "source": {"class_path": "physicalai.policies.act.ACT"}},
            "model": {"artifacts": {"onnx": declared}},
        }
        with (export_dir / "manifest.json").open("w") as f:
            json.dump(manifest, f)
        for name in files:
            (export_dir / name).touch()
        return export_dir

    def test_declared_artifact_is_loaded_over_other_files(self, tmp_path: Path) -> None:
        # Both files exist; the manifest names model.onnx, so the extra act.onnx must not win.
        export_dir = self._make_export_dir(tmp_path, "model.onnx", ["act.onnx", "model.onnx"])
        assert InferenceModel(export_dir, backend="onnx")._get_model_path() == export_dir / "model.onnx"

    def test_declared_artifact_missing_raises(self, tmp_path: Path) -> None:
        # The declared file is absent; loading an unrelated file instead would be silent and wrong.
        export_dir = self._make_export_dir(tmp_path, "act.onnx", ["zz_unreviewed.onnx"])
        with pytest.raises(FileNotFoundError, match="declared in the manifest is missing"):
            InferenceModel(export_dir, backend="onnx")

    def test_declared_artifact_cannot_escape_export_dir(self, tmp_path: Path) -> None:
        export_dir = self._make_export_dir(tmp_path, "../evil.onnx", ["act.onnx"])
        (tmp_path / "evil.onnx").touch()
        with pytest.raises(ValueError, match="escapes the export directory"):
            InferenceModel(export_dir, backend="onnx")

    def test_declared_artifact_cannot_be_an_absolute_path(self, tmp_path: Path) -> None:
        outside = tmp_path / "evil.onnx"
        outside.touch()
        export_dir = self._make_export_dir(tmp_path, str(outside), ["act.onnx"])
        with pytest.raises(ValueError, match="escapes the export directory"):
            InferenceModel(export_dir, backend="onnx")

    @pytest.mark.parametrize("declared", [".", "./"])
    def test_declared_artifact_must_name_a_file(self, tmp_path: Path, declared: str) -> None:
        # "." would otherwise hand the export directory itself to the backend as the model.
        export_dir = self._make_export_dir(tmp_path, declared, ["act.onnx"])
        with pytest.raises(ValueError, match="does not name a file"):
            InferenceModel(export_dir, backend="onnx")

    def test_declared_artifact_keeps_a_hub_snapshot_symlink(self, tmp_path: Path) -> None:
        # A Hugging Face Hub snapshot stores each file as a symlink into a sibling blobs/ store.
        # The path must stay inside the snapshot; resolving it would point outside and be rejected.
        blob = tmp_path / "blobs" / "0123abcd"
        blob.parent.mkdir()
        blob.write_bytes(b"onnx")
        export_dir = self._make_export_dir(tmp_path, "model.onnx", [])
        (export_dir / "model.onnx").symlink_to(blob)

        path = InferenceModel(export_dir, backend="onnx")._get_model_path()

        assert (export_dir / "model.onnx").is_symlink()
        assert not blob.resolve().is_relative_to(export_dir.resolve())
        assert path == export_dir.resolve() / "model.onnx"
        assert path != path.resolve()

    def test_glob_fallback_is_deterministic(self, tmp_path: Path) -> None:
        # No declared artifact and a policy name that matches no file, so the lookup falls
        # through to the directory search, which must be stable and not in filesystem order.
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        for name in ("c.onnx", "a.onnx", "b.onnx"):
            (export_dir / name).touch()
        path = InferenceModel(export_dir, policy_name="missing", backend="onnx")._get_model_path()
        assert path == export_dir / "a.onnx"


@pytest.mark.usefixtures("_patch_adapter")
class TestRepr:
    def test_repr(self, tmp_path: Path) -> None:
        repr_str = repr(InferenceModel(_make_export_dir(tmp_path)))
        assert all(s in repr_str for s in ("InferenceModel", "act", "openvino", "SinglePass"))


class TestGetRunnerFactory:
    def test_returns_single_pass_by_default(self) -> None:
        assert isinstance(get_runner({}), SinglePass)

    def test_returns_single_pass_when_queue_disabled(self) -> None:
        assert isinstance(get_runner({"use_action_queue": False}), SinglePass)

    def test_returns_single_pass_when_queue_enabled(self) -> None:
        assert isinstance(get_runner({"use_action_queue": True, "chunk_size": 5}), SinglePass)

    def test_manifest_runner_spec_single_pass(self) -> None:
        manifest_dict = {"runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}}}
        assert isinstance(get_runner(manifest_dict), SinglePass)

    def test_manifest_runner_spec_takes_priority_over_flat_kwargs(self) -> None:
        manifest_dict = {
            "use_action_queue": True,
            "chunk_size": 99,
            "runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
        }
        assert isinstance(get_runner(manifest_dict), SinglePass)

    def test_nested_model_runner_takes_priority_over_flat(self) -> None:
        manifest_dict = {
            "use_action_queue": True,
            "chunk_size": 99,
            "model": {
                "runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
            },
        }
        assert isinstance(get_runner(manifest_dict), SinglePass)

    def test_manifest_object_without_runner(self) -> None:
        manifest = Manifest()
        assert isinstance(get_runner(manifest), SinglePass)


class TestSinglePass:
    def test_run_returns_adapter_output_unchanged(self) -> None:
        adapter = MagicMock()
        raw_output = {"actions": np.random.randn(1, 1, 4), "extra": np.array([42.0])}
        adapter.predict.return_value = raw_output

        outputs = SinglePass().run(adapter, {"input": np.zeros(1)})

        assert isinstance(outputs, dict)
        assert set(outputs.keys()) == {"actions", "extra"}
        np.testing.assert_array_equal(outputs["actions"], raw_output["actions"])
        np.testing.assert_array_equal(outputs["extra"], raw_output["extra"])

    def test_run_does_not_modify_shapes(self) -> None:
        adapter = MagicMock()
        adapter.predict.return_value = {"actions": np.random.randn(1, 1, 4)}

        outputs = SinglePass().run(adapter, {"input": np.zeros(1)})

        assert outputs["actions"].shape == (1, 1, 4)

    def test_reset_is_noop(self) -> None:
        SinglePass().reset()


class TestActionNormalizer:
    def test_normalizes_first_key_to_action(self) -> None:
        normalizer = ActionNormalizer()
        outputs = normalizer({"actions": np.array([[1.0, 2.0]])})

        assert "action" in outputs
        assert "actions" not in outputs
        np.testing.assert_array_equal(outputs["action"], np.array([[1.0, 2.0]]))

    def test_preserves_existing_action_key(self) -> None:
        normalizer = ActionNormalizer()
        original = np.array([[1.0, 2.0]])
        outputs = normalizer({"action": original})

        np.testing.assert_array_equal(outputs["action"], original)

    def test_explicit_action_key(self) -> None:
        normalizer = ActionNormalizer(action_key="pred_actions")
        outputs = normalizer({
            "pred_actions": np.array([[1.0, 2.0]]),
            "extra": np.array([42.0]),
        })

        assert "action" in outputs
        assert "pred_actions" not in outputs
        assert "extra" in outputs

    def test_squeezes_temporal_dim_of_size_one(self) -> None:
        normalizer = ActionNormalizer()
        outputs = normalizer({"actions": np.random.randn(1, 1, 4)})

        assert outputs["action"].shape == (1, 4)

    def test_no_squeeze_when_no_temporal_dim(self) -> None:
        normalizer = ActionNormalizer()
        outputs = normalizer({"actions": np.random.randn(1, 4)})

        assert outputs["action"].shape == (1, 4)

    def test_no_squeeze_when_temporal_dim_greater_than_one(self) -> None:
        normalizer = ActionNormalizer()
        outputs = normalizer({"actions": np.random.randn(1, 5, 4)})

        assert outputs["action"].shape == (1, 5, 4)

    def test_preserves_extra_keys(self) -> None:
        normalizer = ActionNormalizer()
        outputs = normalizer({
            "actions": np.array([[1.0]]),
            "confidence": np.array([0.95]),
        })

        assert "action" in outputs
        assert "confidence" in outputs

    def test_repr_default(self) -> None:
        assert repr(ActionNormalizer()) == "ActionNormalizer()"

    def test_repr_with_key(self) -> None:
        assert repr(ActionNormalizer(action_key="pred_actions")) == "ActionNormalizer(action_key='pred_actions')"


class _ScalePreprocessor(Preprocessor):
    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor

    @override
    def __call__(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: v * self.factor if isinstance(v, np.ndarray) else v for k, v in observation.items()}


class _AddKeyPreprocessor(Preprocessor):
    @override
    def __call__(self, observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {**observation, "preprocessed": np.array([1.0])}


class _ScalePostprocessor(Postprocessor):
    def __init__(self, factor: float = 0.5) -> None:
        self.factor = factor

    @override
    def __call__(self, outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outputs["action"] = outputs["action"] * self.factor
        return outputs


class _ClampPostprocessor(Postprocessor):
    @override
    def __call__(self, outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outputs["action"] = np.clip(outputs["action"], -1.0, 1.0)
        return outputs


class TestPipelineWiring:
    @pytest.mark.usefixtures("_patch_adapter")
    @pytest.mark.parametrize("has_history", [False, True], ids=["no-history", "history"])
    @pytest.mark.parametrize("override_processors", [False, True], ids=["manifest", "caller"])
    @pytest.mark.parametrize(
        "processor_types",
        [
            pytest.param((), id="empty"),
            pytest.param((_RecordInputs, _AddKeyPreprocessor), id="no-stacker"),
            pytest.param((StackObservationHistory, _RecordInputs, _AddKeyPreprocessor), id="stacker-front"),
            pytest.param((_RecordInputs, StackObservationHistory, _AddKeyPreprocessor), id="stacker-middle"),
            pytest.param(
                (_RecordInputs, StackObservationHistory, _AddKeyPreprocessor, StackObservationHistory),
                id="duplicate-stackers",
            ),
        ],
    )
    def test_history_does_not_change_configured_preprocessors(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        has_history: bool,
        override_processors: bool,
        processor_types: tuple[type[Preprocessor], ...],
    ) -> None:
        export_dir = _make_export_dir(tmp_path)
        manifest_path = export_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["version"] = "1.1"
        if has_history:
            manifest["model"]["observation_history"] = {"n_obs_steps": 2}
        manifest_types = (_AddKeyPreprocessor,) if override_processors else processor_types
        manifest["model"]["preprocessors"] = [
            {"class_path": f"{processor_type.__module__}.{processor_type.__name__}"}
            for processor_type in manifest_types
        ]
        manifest_path.write_text(json.dumps(manifest))
        processors: list[Preprocessor] = [processor_type() for processor_type in processor_types]
        original_processors = processors.copy()

        model = InferenceModel(export_dir, preprocessors=processors if override_processors else None)

        expected_types = list(processor_types)
        assert [type(processor) for processor in model.preprocessors] == expected_types
        if override_processors:
            assert processors == original_processors
            assert model.preprocessors is processors

        inputs = {
            "state": np.zeros((1, 2, 4) if has_history else (1, 4), dtype=np.float32),
            "images": np.zeros((1, 2, 3, 4, 4) if has_history else (1, 3, 4, 4), dtype=np.float32),
        }
        model(inputs)

        adapter_inputs = mock_adapter.predict.call_args.args[0]
        for key, value in inputs.items():
            assert adapter_inputs[key] is value

        if has_history:
            selected = {
                "state": (np.zeros((1, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float32)),
                "images": (np.zeros((1, 3, 4, 4), dtype=np.float32), np.ones((1, 3, 4, 4), dtype=np.float32)),
            }
            model(selected)
            adapter_inputs = mock_adapter.predict.call_args.args[0]
            for key, frames in selected.items():
                if StackObservationHistory in processor_types:
                    np.testing.assert_array_equal(adapter_inputs[key], np.stack(frames, axis=1))
                else:
                    assert adapter_inputs[key] is frames

    @pytest.mark.usefixtures("_patch_adapter")
    @pytest.mark.parametrize("override_processors", [False, True], ids=["manifest", "caller"])
    def test_history_without_stacker_supplies_unformatted_inputs(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        override_processors: bool,
    ) -> None:
        export_dir = _make_export_dir(tmp_path)
        manifest_path = export_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["version"] = "1.1"
        manifest["model"]["observation_history"] = {
            "n_obs_steps": 3,
            "stride": 2,
        }
        processor_types = (_RecordInputs, _ScalePreprocessor, _AddKeyPreprocessor)
        manifest["model"]["preprocessors"] = [
            ComponentSpec.from_class(processor_type).model_dump(exclude_defaults=True)
            for processor_type in processor_types
        ]
        manifest_path.write_text(json.dumps(manifest))
        processors: list[Preprocessor] = [processor_type() for processor_type in processor_types]
        model = InferenceModel(export_dir, preprocessors=processors if override_processors else None)

        assert [type(processor) for processor in model.preprocessors] == list(processor_types)
        if override_processors:
            assert model.preprocessors is processors

        history = ObservationHistory(ObservationHistorySpec(n_obs_steps=3, stride=2))
        for value in range(5):
            inputs = history.window(
                {
                    "state": np.full((1, 4), value, dtype=np.float32),
                    "images": np.full((1, 3, 4, 4), value, dtype=np.float32),
                    "task": ["current task"],
                },
                record=True,
                camera_names=("top",),
                stack=False,
            )
        model(inputs)

        processor = model.preprocessors[0]
        assert isinstance(processor, _RecordInputs)
        assert processor.seen is inputs
        adapter_inputs = mock_adapter.predict.call_args.args[0]
        for key in ("state", "images"):
            assert isinstance(adapter_inputs[key], tuple)
            assert adapter_inputs[key] is inputs[key]
            assert [int(frame.flat[0]) for frame in adapter_inputs[key]] == [0, 2, 4]
        assert inputs["task"] == ["current task"]

    def test_empty_processors_is_noop(
        self,
        mock_export_dir_no_queue: Path,
        mock_adapter: MagicMock,
        sample_observation: dict[str, np.ndarray],
    ) -> None:
        mock_adapter.predict.return_value = {"actions": np.random.randn(1, 1, 2)}
        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            model = InferenceModel(mock_export_dir_no_queue)
            assert model.preprocessors == []
            assert model.postprocessors == []

            outputs = model(sample_observation)
            assert isinstance(outputs, dict)
            assert "actions" in outputs

    def test_preprocessors_run_before_prepare_inputs(
        self,
        mock_export_dir_no_queue: Path,
        mock_adapter: MagicMock,
    ) -> None:
        mock_adapter.input_names = ["state", "preprocessed"]
        mock_adapter.predict.return_value = {"actions": np.array([[1.0, 2.0]])}

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            model = InferenceModel(mock_export_dir_no_queue)
            model.preprocessors = [_AddKeyPreprocessor()]

            obs = {"state": np.array([1.0]), "images": np.array([2.0])}
            model(obs)

            call_args = mock_adapter.predict.call_args[0][0]
            assert "preprocessed" in call_args
            assert "images" not in call_args

    def test_preprocessors_execute_in_order(
        self,
        mock_export_dir_no_queue: Path,
        mock_adapter: MagicMock,
    ) -> None:
        mock_adapter.input_names = []
        mock_adapter.predict.return_value = {"actions": np.array([[1.0]])}

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            model = InferenceModel(mock_export_dir_no_queue)
            model.preprocessors = [
                _ScalePreprocessor(factor=3.0),
                _ScalePreprocessor(factor=2.0),
            ]

            obs = {"state": np.array([1.0])}
            model(obs)

            call_args = mock_adapter.predict.call_args[0][0]
            np.testing.assert_array_almost_equal(call_args["state"], np.array([6.0]))

    def test_postprocessors_transform_runner_output(
        self,
        mock_export_dir_no_queue: Path,
        mock_adapter: MagicMock,
    ) -> None:
        mock_adapter.input_names = []
        mock_adapter.predict.return_value = {"actions": np.array([[10.0, -10.0]])}

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            model = InferenceModel(mock_export_dir_no_queue)
            model.postprocessors = [ActionNormalizer(), _ClampPostprocessor()]

            obs = {"state": np.array([1.0])}
            outputs = model(obs)

            np.testing.assert_array_equal(outputs["action"], np.array([[1.0, -1.0]]))

    def test_postprocessors_execute_in_order(
        self,
        mock_export_dir_no_queue: Path,
        mock_adapter: MagicMock,
    ) -> None:
        mock_adapter.input_names = []
        mock_adapter.predict.return_value = {"actions": np.array([[10.0]])}

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            model = InferenceModel(mock_export_dir_no_queue)
            model.postprocessors = [
                ActionNormalizer(),
                _ScalePostprocessor(factor=0.5),
                _ClampPostprocessor(),
            ]

            obs = {"state": np.array([1.0])}
            outputs = model(obs)

            np.testing.assert_array_equal(outputs["action"], np.array([[1.0]]))

    def test_full_pipeline_pre_and_post(
        self,
        mock_export_dir_no_queue: Path,
        mock_adapter: MagicMock,
    ) -> None:
        mock_adapter.input_names = []
        mock_adapter.predict.return_value = {"actions": np.array([[4.0]])}

        with patch("physicalai.inference.model.get_adapter", return_value=mock_adapter):
            model = InferenceModel(mock_export_dir_no_queue)
            model.preprocessors = [_ScalePreprocessor(factor=2.0)]
            model.postprocessors = [ActionNormalizer(), _ScalePostprocessor(factor=0.25)]

            obs = {"state": np.array([5.0])}
            outputs = model(obs)

            call_args = mock_adapter.predict.call_args[0][0]
            np.testing.assert_array_almost_equal(call_args["state"], np.array([10.0]))
            np.testing.assert_array_almost_equal(outputs["action"], np.array([[1.0]]))


@pytest.mark.usefixtures("_patch_adapter")
class TestHubLoading:
    def test_from_pretrained_downloads_and_loads(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path)
        with patch(
            "physicalai.inference.model.download_from_hub",
            return_value=export_dir,
        ) as mock_download:
            model = InferenceModel.from_pretrained(
                "physical-ai/act-cube",
                revision="v1.0",
                cache_dir="/tmp/cache",
            )

        assert isinstance(model, InferenceModel)
        assert model.policy_name == "act"
        mock_download.assert_called_once_with(
            "physical-ai/act-cube",
            revision="v1.0",
            cache_dir="/tmp/cache",
            allow_patterns=None,
        )

    def test_from_pretrained_forwards_kwargs(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path, backend="onnx")
        with patch(
            "physicalai.inference.model.download_from_hub",
            return_value=export_dir,
        ):
            model = InferenceModel.from_pretrained("physical-ai/act-cube", backend="onnx")

        assert model.backend == "onnx"

    def test_from_pretrained_rejects_export_dir(self) -> None:
        with (
            patch("physicalai.inference.model.download_from_hub") as mock_download,
            pytest.raises(TypeError, match="does not accept export_dir"),
        ):
            InferenceModel.from_pretrained("physical-ai/act-cube", export_dir="/tmp/leak")

        mock_download.assert_not_called()

    def test_from_pretrained_loads_local_path_without_download(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path)
        with patch("physicalai.inference.model.download_from_hub") as mock_download:
            model = InferenceModel.from_pretrained(str(export_dir))

        assert isinstance(model, InferenceModel)
        assert model.policy_name == "act"
        assert model.export_dir == export_dir
        mock_download.assert_not_called()


@pytest.mark.usefixtures("_patch_adapter")
class TestPolicyNameValidation:
    """Policy_name path traversal prevention."""

    def test_manifest_traversal_policy_name_raises(self, tmp_path: Path) -> None:
        """manifest.policy.name with ../ sequences is rejected at load time."""
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        manifest = {"policy": {"name": "../../etc/shadow"}, "model": {"artifacts": {"onnx": "act.onnx"}}}
        (export_dir / "manifest.json").write_text(json.dumps(manifest))
        (export_dir / "act.onnx").touch()

        with pytest.raises(ValueError, match="invalid characters"):
            InferenceModel(export_dir)

    def test_manifest_policy_name_with_slash_raises(self, tmp_path: Path) -> None:
        """manifest.policy.name containing a slash is rejected."""
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        manifest = {"policy": {"name": "sub/act"}, "model": {"artifacts": {"onnx": "act.onnx"}}}
        (export_dir / "manifest.json").write_text(json.dumps(manifest))
        (export_dir / "act.onnx").touch()

        with pytest.raises(ValueError, match="invalid characters"):
            InferenceModel(export_dir)

    def test_explicit_traversal_policy_name_raises(self, tmp_path: Path) -> None:
        """policy_name passed directly with ../ sequences is rejected."""
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        (export_dir / "act.onnx").touch()

        with pytest.raises(ValueError, match="invalid characters"):
            InferenceModel(export_dir, policy_name="../../etc/shadow", backend="onnx")

    @pytest.mark.parametrize(
        "name",
        [
            "pi0_fast",
            "pi0.5",
            "smolvla",
            "multi_task_dit",
            "pi0-fast_v2",
        ],
    )
    def test_valid_policy_name_accepts_real_world_names(self, tmp_path: Path, name: str) -> None:
        """Policy names with hyphens, underscores, and digits are accepted."""
        export_dir = tmp_path / "exports"
        export_dir.mkdir()
        manifest = {"policy": {"name": name}, "model": {"artifacts": {"onnx": f"{name}.onnx"}}}
        (export_dir / "manifest.json").write_text(json.dumps(manifest))
        (export_dir / f"{name}.onnx").touch()

        model = InferenceModel(export_dir)
        assert model.policy_name == name


@pytest.mark.usefixtures("_patch_adapter")
class TestClose:
    def test_close_notifies_callbacks_then_releases_the_adapter_once(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
    ) -> None:
        events: list[str] = []
        callback = MagicMock()
        callback.on_close.side_effect = lambda: events.append("callback")
        mock_adapter.close.side_effect = lambda: events.append("adapter")
        model = InferenceModel(_make_export_dir(tmp_path), callbacks=[callback])

        model.close()
        model.close()

        assert events == ["callback", "adapter"]

    def test_all_resources_are_closed_when_a_callback_fails(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
    ) -> None:
        events: list[str] = []
        first = MagicMock()
        second = MagicMock()

        def fail_callback() -> None:
            events.append("first")
            raise RuntimeError("callback cleanup failed")

        first.on_close.side_effect = fail_callback
        second.on_close.side_effect = lambda: events.append("second")
        mock_adapter.close.side_effect = lambda: events.append("adapter")
        model = InferenceModel(_make_export_dir(tmp_path), callbacks=[first, second])

        with pytest.raises(ExceptionGroup, match="Errors occurred while closing") as exc_info:
            model.close()

        assert events == ["first", "second", "adapter"]
        assert len(exc_info.value.exceptions) == 1
        assert str(exc_info.value.exceptions[0]) == "callback cleanup failed"
        model.close()  # Cleanup is attempted once, even when a hook raises.
        assert events == ["first", "second", "adapter"]

    def test_adapter_is_closed_when_its_close_hook_fails_after_callbacks(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
    ) -> None:
        callback = MagicMock()
        mock_adapter.close.side_effect = RuntimeError("adapter cleanup failed")
        model = InferenceModel(_make_export_dir(tmp_path), callbacks=[callback])

        with pytest.raises(ExceptionGroup, match="Errors occurred while closing") as exc_info:
            model.close()

        callback.on_close.assert_called_once_with()
        assert len(exc_info.value.exceptions) == 1
        assert str(exc_info.value.exceptions[0]) == "adapter cleanup failed"

    def test_context_manager_closes_the_model(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        with InferenceModel(_make_export_dir(tmp_path)) as model:
            assert isinstance(model, InferenceModel)
            mock_adapter.close.assert_not_called()

        mock_adapter.close.assert_called_once_with()

    def test_base_adapter_close_is_a_no_op(self) -> None:
        assert TestAdapter().close() is None


@pytest.mark.usefixtures("_patch_adapter")
class TestReset:
    def test_reset_clears_runner_buffer_adapter_and_notifies_callbacks_in_order(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
    ) -> None:
        events: list[str] = []
        runner = MagicMock(spec=InferenceRunner)
        runner.reset.side_effect = lambda: events.append("runner")
        mock_adapter.reset.side_effect = lambda: events.append("adapter")
        callback = MagicMock()
        callback.on_reset.side_effect = lambda: events.append("callback")

        model = InferenceModel(_make_export_dir(tmp_path), runner=runner, callbacks=[callback])
        model._action_buffer.append(np.array([1.0, 2.0]))

        model.reset()

        assert events == ["runner", "adapter", "callback"]
        assert len(model._action_buffer) == 0

    def test_reset_calls_adapter_when_callbacks_override_is_empty(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
    ) -> None:
        export_dir = _make_export_dir(tmp_path)
        manifest_path = export_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["model"]["callbacks"] = [{"type": "latency_monitor"}]
        manifest_path.write_text(json.dumps(manifest))

        model = InferenceModel(export_dir, callbacks=[])
        assert model.callbacks == []

        model.reset()

        mock_adapter.reset.assert_called_once_with()

    def test_base_adapter_reset_is_a_no_op(self) -> None:
        assert TestAdapter().reset() is None


def _feature_spec(ftype: str, shape: list[int], name: str, dtype: str = "float32") -> dict[str, object]:
    return {
        "class_path": "physicalai.inference.data.features.InferenceFeature",
        "init_args": {"ftype": ftype, "shape": shape, "name": name, "dtype": dtype},
    }


def _make_feature_export_dir(
    tmp_path: Path,
    input_features: Sequence[Mapping[str, Any]],
    *,
    output_features: Sequence[Mapping[str, Any]] = (),
    postprocessors: Sequence[Mapping[str, Any]] = (),
    runner: Mapping[str, Any] | None = None,
) -> Path:
    export_dir = tmp_path / "feature_export"
    export_dir.mkdir(exist_ok=True)
    model_section: dict[str, Any] = {
        "artifacts": {"onnx": "policy.onnx"},
        "runner": dict(runner)
        if runner is not None
        else {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
        "input_features": [dict(f) for f in input_features],
    }
    if output_features:
        model_section["output_features"] = [dict(f) for f in output_features]
    if postprocessors:
        model_section["postprocessors"] = [dict(p) for p in postprocessors]
    manifest = {
        "format": "policy_package",
        "version": "1.1",
        "policy": {"name": "toy"},
        "model": model_section,
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (export_dir / "policy.onnx").touch()
    return export_dir


@pytest.mark.usefixtures("_patch_adapter")
class TestChunkSizePrecedence:
    def test_derived_from_action_output_feature_for_single_pass(self, tmp_path: Path) -> None:
        export_dir = _make_feature_export_dir(
            tmp_path,
            [],
            output_features=[
                _feature_spec("STATE", [6], "state", "float32"),
                _feature_spec("ACTION", [50, 6], "action", "float32"),
            ],
        )
        model = InferenceModel(export_dir)
        assert isinstance(model.runner, SinglePass)
        assert model.chunk_size == 50

    def test_action_chunk_trimmer_caps_derived_chunk_size(
        self,
        tmp_path: Path,
        mock_adapter: MagicMock,
        sample_observation: dict[str, np.ndarray],
    ) -> None:
        mock_adapter.predict.side_effect = lambda _inputs: {"action": np.zeros((1, 50, 6), dtype=np.float32)}
        trimmer_spec = {"type": "action_chunk_trimmer", "n_action_steps": 20}
        export_dir = _make_feature_export_dir(
            tmp_path,
            [],
            output_features=[_feature_spec("ACTION", [50, 6], "action", "float32")],
            postprocessors=[trimmer_spec],
        )
        model = InferenceModel(export_dir)
        assert model.chunk_size == 20
        assert model.predict_action_chunk(sample_observation).shape == (model.chunk_size, 6)

        # Explicit postprocessor overrides on InferenceModel reflect the active runtime pipeline.
        untrimmed = InferenceModel(export_dir, postprocessors=[])
        assert untrimmed.chunk_size == 50
        assert untrimmed.predict_action_chunk(sample_observation).shape == (untrimmed.chunk_size, 6)
        tighter = InferenceModel(
            export_dir,
            postprocessors=[ActionChunkTrimmer(n_action_steps=30), ActionChunkTrimmer(n_action_steps=12)],
        )
        assert tighter.chunk_size == 12
        assert tighter.predict_action_chunk(sample_observation).shape == (tighter.chunk_size, 6)

        # A trimmer larger than the declared action chunk does not inflate chunk_size.
        wider = InferenceModel(export_dir, postprocessors=[ActionChunkTrimmer(n_action_steps=100)])
        assert wider.chunk_size == 50

        # Degenerate n_action_steps=0 does not drop chunk_size below 1.
        zero_trimmer = InferenceModel(export_dir, postprocessors=[ActionChunkTrimmer(n_action_steps=0)])
        assert zero_trimmer.chunk_size == 50

    def test_action_output_feature_takes_precedence_over_legacy_runner_chunk_size(self, tmp_path: Path) -> None:
        runner_spec = {
            "class_path": "physicalai.inference.runners.SinglePass",
            "init_args": {"chunk_size": 12},
            "chunk_size": 8,
        }
        # Patch get_runner because SinglePass() does not accept chunk_size in __init__.
        with patch("physicalai.inference.model.get_runner", return_value=SinglePass()):
            model = InferenceModel(
                _make_feature_export_dir(
                    tmp_path,
                    [],
                    output_features=[_feature_spec("ACTION", [32, 6], "action", "float32")],
                    runner=runner_spec,
                ),
            )
        assert model.chunk_size == 32

    def test_runner_init_args_and_flat_params_fallbacks_respect_trimmer(self, tmp_path: Path) -> None:
        runner_init_args = {
            "class_path": "physicalai.inference.runners.SinglePass",
            "init_args": {"chunk_size": 12},
            "chunk_size": 8,
        }
        with patch("physicalai.inference.model.get_runner", return_value=SinglePass()):
            model_init = InferenceModel(_make_feature_export_dir(tmp_path, [], runner=runner_init_args))
        assert model_init.chunk_size == 12

        with patch("physicalai.inference.model.get_runner", return_value=SinglePass()):
            model_trimmed = InferenceModel(
                _make_feature_export_dir(
                    tmp_path,
                    [],
                    runner=runner_init_args,
                    postprocessors=[{"type": "action_chunk_trimmer", "n_action_steps": 6}],
                ),
            )
        assert model_trimmed.chunk_size == 6

        runner_flat = {"type": "single_pass", "chunk_size": 8}
        with patch("physicalai.inference.model.get_runner", return_value=SinglePass()):
            model_flat = InferenceModel(_make_feature_export_dir(tmp_path, [], runner=runner_flat))
        assert model_flat.chunk_size == 8

    def test_defaults_to_one_when_unspecified_or_single_step(self, tmp_path: Path) -> None:
        assert InferenceModel(_make_feature_export_dir(tmp_path, [])).chunk_size == 1

        # 1-D action (no temporal axis) and explicit 1-step chunk both report 1.
        model_1d = InferenceModel(
            _make_feature_export_dir(tmp_path, [], output_features=[_feature_spec("ACTION", [6], "action", "float32")]),
        )
        assert model_1d.chunk_size == 1

        model_step = InferenceModel(
            _make_feature_export_dir(
                tmp_path,
                [],
                output_features=[_feature_spec("ACTION", [1, 6], "action", "float32")],
            ),
        )
        assert model_step.chunk_size == 1

        # ActionChunkTrimmer alone is only an upper bound and does not invent a chunk_size.
        model_trimmer_only = InferenceModel(
            _make_feature_export_dir(
                tmp_path,
                [],
                postprocessors=[{"type": "action_chunk_trimmer", "n_action_steps": 20}],
            ),
        )
        assert model_trimmer_only.chunk_size == 1


@pytest.mark.usefixtures("_patch_adapter")
class TestValidateInputs:
    def test_noop_when_input_features_empty(self, tmp_path: Path) -> None:
        model = InferenceModel(_make_feature_export_dir(tmp_path, []))
        model.validate_inputs({})
        model.validate_inputs({"unexpected": np.zeros((1,))})

    def test_first_party_preprocessor_boundary_allows_raw_uint8_hwc_and_ignores_synthesized_keys(
        self,
        tmp_path: Path,
    ) -> None:
        features = [
            _feature_spec("STATE", [8], "state", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.image", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.image2", "float32"),
            _feature_spec("COMMON", [], "task_index", "int64"),
            _feature_spec("COMMON", [50, 32], "noise", "float32"),
            _feature_spec("COMMON", [2, 1], "image_masks", "bool"),
            _feature_spec("LANGUAGE", [], "task", "string"),
            *(_feature_spec("COMMON", [], name, "float32") for name in RTC_INPUTS),
            _feature_spec("ACTION", [50, 8], "action", "float32"),
        ]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))

        raw_obs = {
            "state": np.zeros((1, 8), dtype=np.float32),
            "images.image": np.zeros((1, 480, 640, 3), dtype=np.uint8),
            "images.image2": np.zeros((1, 720, 1280, 3), dtype=np.uint8),
        }
        model.validate_inputs(raw_obs)

    @pytest.mark.parametrize(
        "state_value",
        [
            np.zeros((6,), dtype=np.float32),
            np.zeros((1, 6), dtype=np.float32),
            np.zeros((1, 3, 6), dtype=np.float32),
            ObservationWindow((np.zeros((1, 6), dtype=np.float32), np.ones((1, 6), dtype=np.float32))),
            ObservationWindow((np.zeros((6,), dtype=np.float32),)),
        ],
        ids=["1d", "2d", "3d", "window-2d", "window-1d"],
    )
    def test_accepts_valid_state_shapes_and_windows(self, tmp_path: Path, state_value: object) -> None:
        model = InferenceModel(
            _make_feature_export_dir(tmp_path, [_feature_spec("STATE", [6], "state", "float32")]),
        )
        model.validate_inputs({"state": state_value})

    @pytest.mark.parametrize(
        ("obs", "match"),
        [
            ({}, "Missing required state input"),
            ({"state": None}, "must be a numeric array"),
            ({"state": np.array(1.0, dtype=np.float32)}, "must have rank"),
            ({"state": np.zeros((1, 4), dtype=np.float32)}, "feature dimension 4, expected 6"),
            ({"state": np.zeros((6, 1), dtype=np.float32)}, "feature dimension 1, expected 6"),
            (
                {"state": ObservationWindow((np.zeros((1, 6), dtype=np.float32), np.zeros((1, 5), dtype=np.float32)))},
                "feature dimension 5, expected 6",
            ),
            ({"state": ObservationWindow(())}, "empty observation window"),
        ],
        ids=["missing", "none", "0d-scalar", "wrong-dim", "transposed", "bad-window-item", "empty-window"],
    )
    def test_rejects_invalid_state(self, tmp_path: Path, obs: dict[str, object], match: str) -> None:
        model = InferenceModel(
            _make_feature_export_dir(tmp_path, [_feature_spec("STATE", [6], "state", "float32")]),
        )
        with pytest.raises(ValueError, match=match):
            model.validate_inputs(obs)

    @pytest.mark.parametrize(
        "obs",
        [
            {"state": np.zeros((1, 6), dtype=np.float32), "images": np.zeros((1, 480, 640, 3), dtype=np.uint8)},
            {"state": np.zeros((1, 6), dtype=np.float32), "images": np.zeros((480, 640, 3), dtype=np.uint8)},
            {"state": np.zeros((1, 2, 6), dtype=np.float32), "images": np.zeros((1, 2, 3, 64, 64), dtype=np.uint8)},
            {
                "state": np.zeros((1, 6), dtype=np.float32),
                "images": ObservationWindow((np.zeros((1, 480, 640, 3), dtype=np.uint8),)),
            },
            {"state": np.zeros((1, 6), dtype=np.float32), "images.wrist": np.zeros((1, 3, 256, 256), dtype=np.float32)},
            {
                "state": np.zeros((1, 2, 6), dtype=np.float32),
                "images.wrist": np.zeros((1, 2, 3, 64, 64), dtype=np.float32),
            },
            {
                "state": np.zeros((1, 6), dtype=np.float32),
                "images": {"wrist": np.zeros((256, 256, 3), dtype=np.uint8)},
            },
            {
                "state": np.zeros((1, 2, 6), dtype=np.float32),
                "images": {"wrist": np.zeros((1, 2, 64, 64, 3), dtype=np.uint8)},
            },
        ],
        ids=[
            "bare-4d",
            "bare-3d",
            "bare-5d-temporal",
            "bare-window",
            "flat-named",
            "flat-5d-temporal",
            "nested-named",
            "nested-5d-temporal",
        ],
    )
    def test_single_visual_feature_accepts_bare_images_and_matching_camera(
        self,
        tmp_path: Path,
        obs: dict[str, object],
    ) -> None:
        features = [
            _feature_spec("STATE", [6], "state", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.wrist", "float32"),
        ]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))
        model.validate_inputs(obs)

    @pytest.mark.parametrize(
        "obs",
        [
            {"state": np.zeros((1, 6), dtype=np.float32)},
            {
                "state": np.zeros((1, 6), dtype=np.float32),
                "images.top": np.zeros((1, 64, 64, 3), dtype=np.uint8),
                "images.side": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            },
        ],
        ids=["missing", "wrong-count"],
    )
    def test_single_visual_feature_rejects_wrong_camera_count(
        self,
        tmp_path: Path,
        obs: dict[str, object],
    ) -> None:
        features = [
            _feature_spec("STATE", [6], "state", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.wrist", "float32"),
        ]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))
        with pytest.raises(ValueError, match="Missing required visual input 'images.wrist'"):
            model.validate_inputs(obs)

    @pytest.mark.parametrize(
        ("declared", "obs"),
        [
            (
                ["images.wrist"],
                {"state": np.zeros((1, 6), dtype=np.float32), "images.top": np.zeros((1, 64, 64, 3), dtype=np.uint8)},
            ),
            (
                ["images.wrist"],
                {
                    "state": np.zeros((1, 6), dtype=np.float32),
                    "images": {"top": np.zeros((1, 64, 64, 3), dtype=np.uint8)},
                },
            ),
            (
                ["images.wrist", "images.overview"],
                {
                    "state": np.zeros((1, 6), dtype=np.float32),
                    "images.top": np.zeros((1, 64, 64, 3), dtype=np.uint8),
                    "images.wrist": np.zeros((1, 64, 64, 3), dtype=np.uint8),
                },
            ),
            (
                ["images.wrist", "images.overview"],
                {
                    "state": np.zeros((1, 6), dtype=np.float32),
                    "images": {
                        "top": np.zeros((64, 64, 3), dtype=np.uint8),
                        "base": np.zeros((64, 64, 3), dtype=np.uint8),
                    },
                },
            ),
        ],
        ids=["1cam-flat", "1cam-nested", "2cam-flat", "2cam-nested"],
    )
    def test_renamed_cameras_with_matching_count_warn_and_pass(
        self,
        tmp_path: Path,
        declared: list[str],
        obs: dict[str, object],
    ) -> None:
        features = [
            _feature_spec("STATE", [6], "state", "float32"),
            *(_feature_spec("VISUAL", [3, 224, 224], name, "float32") for name in declared),
        ]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))
        messages: list[str] = []
        handler_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
        try:
            model.validate_inputs(obs)
        finally:
            logger.remove(handler_id)

        assert any("do not match the declared visual features" in msg for msg in messages)

    @pytest.mark.parametrize(
        "bad_renamed_value",
        [np.zeros((64, 64), dtype=np.uint8), np.zeros((1, 0, 64, 3), dtype=np.uint8)],
        ids=["bad-rank-2d", "empty-array"],
    )
    def test_renamed_cameras_still_reject_invalid_image_value(
        self,
        tmp_path: Path,
        bad_renamed_value: np.ndarray,
    ) -> None:
        features = [
            _feature_spec("STATE", [6], "state", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.wrist", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.overview", "float32"),
        ]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))
        with pytest.raises(ValueError, match="must have rank in|must be non-empty"):
            model.validate_inputs({
                "state": np.zeros((1, 6), dtype=np.float32),
                "images.top": bad_renamed_value,
                "images.wrist": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            })

    def test_multi_camera_accepts_matching_names_and_rejects_missing_or_bare_images(self, tmp_path: Path) -> None:
        features = [
            _feature_spec("STATE", [6], "state", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.top", "float32"),
            _feature_spec("VISUAL", [3, 224, 224], "images.wrist", "float32"),
        ]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))

        model.validate_inputs({
            "state": np.zeros((1, 6), dtype=np.float32),
            "images.top": np.zeros((1, 480, 640, 3), dtype=np.uint8),
            "images.wrist": np.zeros((1, 480, 640, 3), dtype=np.uint8),
        })
        model.validate_inputs({
            "state": np.zeros((1, 6), dtype=np.float32),
            "images": {
                "top": np.zeros((480, 640, 3), dtype=np.uint8),
                "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
            },
        })

        with pytest.raises(ValueError, match="Missing required visual input 'images.top'"):
            model.validate_inputs({
                "state": np.zeros((1, 6), dtype=np.float32),
                "images": np.zeros((1, 480, 640, 3), dtype=np.uint8),
            })

        with pytest.raises(ValueError, match="Missing required visual input 'images.wrist'"):
            model.validate_inputs({
                "state": np.zeros((1, 6), dtype=np.float32),
                "images.top": np.zeros((1, 480, 640, 3), dtype=np.uint8),
            })

    @pytest.mark.parametrize(
        "bad_image",
        [
            np.zeros((64, 64), dtype=np.uint8),
            np.zeros((1, 1, 2, 3, 64, 64), dtype=np.uint8),
            ObservationWindow((np.zeros((64, 64), dtype=np.uint8),)),
            ObservationWindow((np.zeros((1, 2, 3, 64, 64), dtype=np.uint8),)),
            ObservationWindow(()),
        ],
        ids=["2d", "6d", "window-2d", "window-5d", "empty-window"],
    )
    def test_rejects_invalid_image_rank(self, tmp_path: Path, bad_image: object) -> None:
        features = [_feature_spec("VISUAL", [3, 64, 64], "images.top", "float32")]
        model = InferenceModel(_make_feature_export_dir(tmp_path, features))
        with pytest.raises(ValueError, match="must have rank in|empty observation window"):
            model.validate_inputs({"images": bad_image})
