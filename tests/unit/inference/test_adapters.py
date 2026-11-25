# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for inference adapters shipped with the core ``physicalai`` package.

Covers the ``onnx`` and ``openvino`` adapters, the :class:`RuntimeAdapter`
base class, and the :func:`get_adapter` factory for those backends.

Tests for the ``torch`` and ``executorch`` adapters live alongside the
distribution that contributes them (``library/tests/unit/inference``).
"""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from loguru import logger

from physicalai.inference.adapters import (
    ONNXAdapter,
    OpenVINOAdapter,
    RuntimeAdapter,
    get_adapter,
)


class TestGetAdapter:
    """Test adapter factory function."""

    @pytest.mark.parametrize(
        ("backend_name", "expected_type"),
        [
            ("openvino", OpenVINOAdapter),
            ("onnx", ONNXAdapter),
        ],
    )
    def test_get_adapter(
        self,
        backend_name: str,
        expected_type: type[RuntimeAdapter],
    ) -> None:
        """Test get_adapter returns correct type for a string backend name."""
        adapter = get_adapter(backend_name)
        assert isinstance(adapter, expected_type)

    def test_invalid_backend(self) -> None:
        """Test invalid backend raises ValueError."""
        with pytest.raises(ValueError, match="No adapter registered for backend"):
            get_adapter("invalid_backend")


class TestOpenVINOAdapter:
    """Test OpenVINO inference adapter."""

    def test_lifecycle(self, tmp_path: Path) -> None:
        """Test complete adapter lifecycle: init, load, predict."""
        # Setup
        model_path = tmp_path / "model.xml"
        model_path.touch()
        (tmp_path / "model.bin").touch()

        mock_model = MagicMock()
        mock_compiled_model = MagicMock()
        mock_input, mock_output = Mock(), Mock()
        mock_input.any_name, mock_output.any_name = "input", "output"
        mock_model.inputs = [mock_input]
        mock_compiled_model.outputs = [mock_output]
        mock_compiled_model.return_value = [np.array([[1.0, 2.0]])]

        mock_ov = MagicMock()
        mock_ov.Core.return_value.read_model.return_value = mock_model
        mock_ov.Core.return_value.compile_model.return_value = mock_compiled_model

        # Test init, load, and predict
        with patch.dict("sys.modules", {"openvino": mock_ov}):
            adapter = OpenVINOAdapter(device="CPU")
            assert adapter.device == "CPU"
            assert "CPU" in repr(adapter)

            adapter.load(model_path)
            assert adapter.input_names == ["input"]
            assert adapter.output_names == ["output"]

            outputs = adapter.predict({"input": np.array([[1.0, 2.0]])})
            assert "output" in outputs and isinstance(outputs["output"], np.ndarray)

    def test_error_cases(self, tmp_path: Path) -> None:
        """Test error handling for file not found, missing dependency, and predict without load."""
        adapter = OpenVINOAdapter()

        with pytest.raises(FileNotFoundError, match="Model file not found"):
            adapter.load(Path("/nonexistent/model.xml"))

        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.predict({"input": np.array([1.0])})

        model_path = tmp_path / "model.xml"
        model_path.touch()
        with patch.dict("sys.modules", {"openvino": None}):
            with pytest.raises(ImportError, match="OpenVINO is not installed"):
                adapter.load(model_path)

    @pytest.mark.parametrize(
        ("machine", "device", "kwargs", "expected"),
        [
            pytest.param("arm64", "CPU", {}, {"INFERENCE_PRECISION_HINT": "f32"}, id="macos-arm-cpu"),
            pytest.param("aarch64", "cpu", {}, {"INFERENCE_PRECISION_HINT": "f32"}, id="linux-arm-cpu"),
            pytest.param(
                "arm64",
                "CPU",
                {"INFERENCE_PRECISION_HINT": "f16"},
                {"INFERENCE_PRECISION_HINT": "f16"},
                id="caller-hint-wins",
            ),
            pytest.param(
                "arm64",
                "CPU",
                {"PERFORMANCE_HINT": "LATENCY"},
                {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"},
                id="other-options-kept",
            ),
            pytest.param("arm64", "AUTO", {}, {}, id="arm-auto-untouched"),
            pytest.param("arm64", "GPU", {}, {}, id="arm-gpu-untouched"),
            pytest.param("x86_64", "CPU", {}, {}, id="x86-cpu-untouched"),
            pytest.param("AMD64", "CPU", {}, {}, id="windows-x86-cpu-untouched"),
        ],
    )
    def test_compile_config_precision_default(
        self,
        tmp_path: Path,
        machine: str,
        device: str,
        kwargs: dict[str, str],
        expected: dict[str, str],
    ) -> None:
        """ARM CPU defaults to f32 precision; everything else is passed through unchanged."""
        model_path = tmp_path / "model.xml"
        model_path.touch()
        mock_ov = MagicMock()

        with (
            patch.dict("sys.modules", {"openvino": mock_ov}),
            patch("physicalai.inference.adapters.openvino.platform.machine", return_value=machine),
        ):
            adapter = OpenVINOAdapter(device=device, **kwargs)
            adapter.load(model_path)

        compile_model = mock_ov.Core.return_value.compile_model
        assert compile_model.call_args.kwargs["config"] == expected
        assert adapter.config == kwargs  # caller's config is not mutated

    def test_arm_f32_default_logged_once(self, tmp_path: Path) -> None:
        """The ARM f32 default is logged once per process, not on every load."""
        model_path = tmp_path / "model.xml"
        model_path.touch()
        messages: list[str] = []
        handler_id = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
        try:
            with (
                patch.dict("sys.modules", {"openvino": MagicMock()}),
                patch("physicalai.inference.adapters.openvino.platform.machine", return_value="arm64"),
                patch("physicalai.inference.adapters.openvino._logged_arm_f32", new=False),
            ):
                for _ in range(2):
                    OpenVINOAdapter(device="CPU").load(model_path)
        finally:
            logger.remove(handler_id)
        assert sum("f32 inference precision on ARM CPU" in m for m in messages) == 1


class TestONNXAdapter:
    """Test ONNX Runtime inference adapter."""

    @pytest.mark.parametrize(
        ("device", "expected_providers"),
        [
            ("cpu", ["CPUExecutionProvider"]),
            ("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
            ("tensorrt", ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]),
        ],
    )
    def test_provider_selection(self, device: str, expected_providers: list[str]) -> None:
        """Test execution provider selection by device."""
        assert ONNXAdapter(device=device)._get_providers() == expected_providers

    def test_lifecycle(self, tmp_path: Path) -> None:
        """Test complete adapter lifecycle."""
        model_path = tmp_path / "model.onnx"
        model_path.touch()

        mock_session = MagicMock()
        mock_input, mock_output = Mock(), Mock()
        mock_input.name, mock_output.name = "input", "output"
        mock_session.get_inputs.return_value, mock_session.get_outputs.return_value = [mock_input], [mock_output]
        mock_session.run.return_value = [np.array([[1.0, 2.0]])]

        mock_ort = MagicMock()
        mock_ort.InferenceSession.return_value = mock_session

        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            adapter = ONNXAdapter(device="cpu")
            adapter.load(model_path)
            assert adapter.input_names == ["input"] and adapter.output_names == ["output"]

            outputs = adapter.predict({"input": np.array([[1.0]])})
            assert "output" in outputs

    def test_error_cases(self, tmp_path: Path) -> None:
        """Test error handling."""
        adapter = ONNXAdapter()

        with pytest.raises(FileNotFoundError):
            adapter.load(Path("/nonexistent/model.onnx"))

        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.predict({"input": np.array([1.0])})

        model_path = tmp_path / "model.onnx"
        model_path.touch()
        with patch.dict("sys.modules", {"onnxruntime": None}):
            with pytest.raises(ImportError, match="ONNX Runtime is not installed"):
                adapter.load(model_path)


class TestRuntimeAdapter:
    """Test RuntimeAdapter base class."""

    @pytest.fixture
    def concrete_adapter_class(self):
        """Fixture providing a concrete adapter implementation for testing."""

        class ConcreteAdapter(RuntimeAdapter):
            """Minimal concrete implementation for testing base class."""

            def load(self, model_path: Path) -> None:
                self.model = MagicMock()  # type: ignore[assignment]

            def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                return {"output": np.array([1.0])}

            @property
            def input_names(self) -> list[str]:
                return ["input"]

            @property
            def output_names(self) -> list[str]:
                return ["output"]

        return ConcreteAdapter

    def test_base_init(self, concrete_adapter_class) -> None:
        """Test base adapter initialization with device and kwargs."""
        adapter = concrete_adapter_class(device="cpu", custom_param="value")
        assert adapter.device == "cpu"
        assert adapter.config == {"custom_param": "value"}
        assert adapter.model is None

    def test_base_repr(self, concrete_adapter_class) -> None:
        """Test base adapter string representation."""
        adapter = concrete_adapter_class(device="gpu")
        assert "ConcreteAdapter" in repr(adapter)
        assert "gpu" in repr(adapter)

    def test_abstract_methods_required(self) -> None:
        """Test that abstract methods must be implemented."""
        with pytest.raises(TypeError):
            RuntimeAdapter()  # type: ignore[abstract]


class TestDefaultDevice:
    """Test default_device() method for core adapters."""

    def test_runtime_adapter_default_device(self) -> None:
        """Test RuntimeAdapter base class default_device returns 'cpu'."""

        class ConcreteAdapter(RuntimeAdapter):
            def load(self, model_path: Path) -> None:
                pass

            def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                return {"output": np.array([1.0])}

            @property
            def input_names(self) -> list[str]:
                return ["input"]

            @property
            def output_names(self) -> list[str]:
                return ["output"]

        adapter = ConcreteAdapter()
        assert adapter.default_device() == "cpu"

    def test_onnx_adapter_default_device(self) -> None:
        """Test ONNXAdapter default_device returns a string."""
        adapter = ONNXAdapter()
        result = adapter.default_device()
        assert isinstance(result, str)



class _FakeCore:
    """Stand-in for ``openvino.Core`` that lists a fixed set of devices."""

    def __init__(self, devices: list[str], discrete: tuple[str, ...] = ()) -> None:
        self.available_devices = devices
        self._discrete = discrete

    def get_property(self, device: str, name: str) -> str:
        assert name == "DEVICE_TYPE"
        return "Type.DISCRETE" if device in self._discrete else "Type.INTEGRATED"


def _fake_openvino(core: object) -> MagicMock:
    mock_ov = MagicMock()
    mock_ov.Core.return_value = core
    return mock_ov


class TestOpenVINOAutoDevice:
    """``device="auto"`` resolves through ``OpenVINOAdapter.default_device()``."""

    @pytest.mark.parametrize(
        ("devices", "discrete", "expected"),
        [
            (["CPU", "GPU"], (), "GPU"),
            (["CPU"], (), "CPU"),
            (["CPU", "GPU.0", "GPU.1", "NPU"], (), "GPU.0"),
            (["CPU", "GPU.0", "GPU.1", "NPU"], ("GPU.1",), "GPU.1"),
            (["CPU", "NPU"], (), "CPU"),
            ([], (), "CPU"),
        ],
    )
    def test_prefers_gpu_then_cpu(self, devices: list[str], discrete: tuple[str, ...], expected: str) -> None:
        with patch.dict("sys.modules", {"openvino": _fake_openvino(_FakeCore(devices, discrete))}):
            assert OpenVINOAdapter().default_device() == expected

    def test_logs_the_choice(self) -> None:
        messages: list[str] = []
        handler_id = logger.add(messages.append, level="INFO", format="{message}")
        try:
            with patch.dict("sys.modules", {"openvino": _fake_openvino(_FakeCore(["CPU", "GPU"]))}):
                OpenVINOAdapter().default_device()
        finally:
            logger.remove(handler_id)
        assert any("'auto' chose GPU" in m and "CPU, GPU" in m for m in messages)

    def test_device_type_query_failure_takes_first_gpu(self) -> None:
        core = MagicMock()
        core.available_devices = ["CPU", "GPU.0", "GPU.1"]
        core.get_property.side_effect = RuntimeError("unsupported property")
        with patch.dict("sys.modules", {"openvino": _fake_openvino(core)}):
            assert OpenVINOAdapter().default_device() == "GPU.0"

    def test_device_listing_failure_falls_back_to_cpu(self) -> None:
        mock_ov = MagicMock()
        mock_ov.Core.side_effect = RuntimeError("plugin init failed")
        with patch.dict("sys.modules", {"openvino": mock_ov}):
            assert OpenVINOAdapter().default_device() == "CPU"

    def test_openvino_missing_falls_back_to_cpu(self) -> None:
        with patch.dict("sys.modules", {"openvino": None}):
            assert OpenVINOAdapter().default_device() == "CPU"

    def test_fallback_device_is_cpu(self) -> None:
        assert OpenVINOAdapter().fallback_device() == "CPU"
