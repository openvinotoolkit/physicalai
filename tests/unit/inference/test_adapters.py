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


# A 145-byte ONNX graph: action = state + RandomNormalLike(state), with no seed, as
# torch.normal traced into pi05 exports made before the noise became a model input.
# Built with onnx 1.17.0 (helper.make_node("RandomNormalLike", ["state"], ["noise"]), opset 17).
_RANDOM_NORMAL_LIKE_ONNX = (
    "CAg6hgEKIAoFc3RhdGUSBW5vaXNlIhBSYW5kb21Ob3JtYWxMaWtlChsKBXN0YXRlCgVub2lzZRIGYWN0aW9uIgNBZGQSEnJhbmRvbV9ub3"
    "JtYWxfbGlrZVoXCgVzdGF0ZRIOCgwIARIICgIIAQoCCAJiGAoGYWN0aW9uEg4KDAgBEggKAggBCgIIAkIECgAQEQ=="
)


def _write_export(root: Path, *, random_op: bool) -> Path:
    """Write an OpenVINO export whose graph does or does not sample noise itself."""
    import base64  # noqa: PLC0415
    import json  # noqa: PLC0415

    import openvino as ov  # noqa: PLC0415
    import openvino.opset13 as ops  # noqa: PLC0415

    root.mkdir(parents=True, exist_ok=True)
    if random_op:
        onnx_path = root / "graph.onnx"
        onnx_path.write_bytes(base64.b64decode(_RANDOM_NORMAL_LIKE_ONNX))
        model = ov.convert_model(onnx_path)
    else:
        state = ops.parameter([1, 2], np.float32, name="state")
        action = ops.add(state, ops.constant(np.ones((1, 2), dtype=np.float32)))
        action.output(0).get_tensor().set_names({"action"})
        model = ov.Model([action], [state], "clean")
    ov.save_model(model, root / "policy.xml")
    manifest = {
        "format": "policy_package",
        "version": "1.0",
        "policy": {"name": "policy", "source": {"class_path": "physicalai.policies.act.ACT"}},
        "model": {
            "artifacts": {"openvino": "policy.xml"},
            "runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


class TestRandomOpsOnGpu:
    """Graphs that sample noise inside the model must not move to a GPU silently."""

    def test_random_normal_like_is_flagged_on_gpu_only(self, tmp_path: Path) -> None:
        xml = _write_export(tmp_path / "random", random_op=True) / "policy.xml"
        adapter = OpenVINOAdapter()
        for device in ("GPU", "GPU.1"):
            reason = adapter.unsafe_device_reason(xml, device)
            assert reason is not None
            assert "RandomUniform" in reason
        assert adapter.unsafe_device_reason(xml, "CPU") is None

    def test_graph_without_random_ops_is_not_flagged(self, tmp_path: Path) -> None:
        xml = _write_export(tmp_path / "clean", random_op=False) / "policy.xml"
        assert OpenVINOAdapter().unsafe_device_reason(xml, "GPU") is None

    def test_auto_keeps_a_random_graph_on_cpu(self, tmp_path: Path) -> None:
        from physicalai.inference.model import InferenceModel  # noqa: PLC0415

        export = _write_export(tmp_path / "random", random_op=True)
        messages: list[str] = []
        handler_id = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            with patch.object(OpenVINOAdapter, "default_device", return_value="GPU"):
                model = InferenceModel(export, device="auto")
        finally:
            logger.remove(handler_id)
        assert model.device == "CPU"
        assert any("keeps this model on CPU instead of GPU" in m and "Re-export" in m for m in messages)
        state = np.zeros((1, 2), dtype=np.float32)
        first, second = model.predict_action_chunk({"state": state}), model.predict_action_chunk({"state": state})
        assert not np.array_equal(first, second)  # the CPU draws fresh noise per call

    def test_auto_still_picks_the_gpu_for_a_clean_graph(self, tmp_path: Path) -> None:
        from physicalai.inference.model import InferenceModel  # noqa: PLC0415

        export = _write_export(tmp_path / "clean", random_op=False)
        with (
            patch.object(OpenVINOAdapter, "default_device", return_value="GPU"),
            patch.object(OpenVINOAdapter, "load") as load,  # no GPU on the test machine
        ):
            model = InferenceModel(export, device="auto")
        assert model.device == "GPU"
        load.assert_called_once()

    def test_explicit_gpu_is_kept_with_a_warning(self, tmp_path: Path) -> None:
        from physicalai.inference.model import InferenceModel  # noqa: PLC0415

        export = _write_export(tmp_path / "random", random_op=True)
        messages: list[str] = []
        handler_id = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            with patch.object(OpenVINOAdapter, "load") as load:  # no GPU on the test machine
                model = InferenceModel(export, device="GPU")
        finally:
            logger.remove(handler_id)
        assert model.device == "GPU"
        load.assert_called_once()
        assert any("Loading on GPU as requested" in m and "same values on every call" in m for m in messages)


class TestRandomOpsOnCpu:
    """Old in-graph-noise graphs are flawed on the CPU too, so they warn there as well."""

    @pytest.mark.parametrize("device", ["CPU", "auto"])
    def test_random_graph_on_cpu_warns(self, tmp_path: Path, device: str) -> None:
        from physicalai.inference.model import InferenceModel  # noqa: PLC0415

        export = _write_export(tmp_path / "random", random_op=True)
        messages: list[str] = []
        handler_id = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            with patch.object(OpenVINOAdapter, "default_device", return_value="CPU"):  # a CPU-only machine
                model = InferenceModel(export, device=device)
        finally:
            logger.remove(handler_id)
        assert model.device == "CPU"
        assert any("start noise inside its graph" in m and "NaN" in m and "Re-export" in m for m in messages)
        assert model.predict_action_chunk({"state": np.zeros((1, 2), dtype=np.float32)}).shape == (1, 2)

    def test_clean_graph_on_cpu_is_silent(self, tmp_path: Path) -> None:
        from physicalai.inference.model import InferenceModel  # noqa: PLC0415

        export = _write_export(tmp_path / "clean", random_op=False)
        messages: list[str] = []
        handler_id = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            InferenceModel(export, device="CPU")
        finally:
            logger.remove(handler_id)
        assert messages == []

    def test_load_warning_leaves_gpu_to_unsafe_device_reason(self, tmp_path: Path) -> None:
        xml = _write_export(tmp_path / "random", random_op=True) / "policy.xml"
        assert OpenVINOAdapter().load_warning(xml, "CPU") is not None
        assert OpenVINOAdapter().load_warning(xml, "GPU.0") is None


def _serializations(xml: Path) -> dict[str, str]:
    """Rewrite a converted IR in other well-formed ways OpenVINO also reads."""
    import re  # noqa: PLC0415
    from xml.etree import ElementTree  # noqa: PLC0415

    text = xml.read_text()
    tag = re.search(r'<layer [^>]*type="RandomUniform"[^>]*>', text)
    assert tag is not None
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', tag.group(0)))
    reordered = "<layer\n\t" + "\n\t".join(f"{k}='{v}'" for k, v in reversed(attrs.items())) + " >"
    tree = ElementTree.parse(xml)
    return {
        "single_quoted_type": text.replace('type="RandomUniform"', "type='RandomUniform'"),
        "reordered_single_quoted_multiline": text.replace(tag.group(0), reordered),
        "elementtree_rewrite": ElementTree.tostring(tree.getroot(), encoding="unicode"),
    }


class TestRandomOpsParsing:
    """The guard parses the IR, so any valid serialization of a random op is caught."""

    @pytest.mark.parametrize("variant", ["single_quoted_type", "reordered_single_quoted_multiline", "elementtree_rewrite"])
    def test_alternate_serializations_are_flagged(self, tmp_path: Path, variant: str) -> None:
        import shutil  # noqa: PLC0415

        import openvino as ov  # noqa: PLC0415

        export = _write_export(tmp_path / "random", random_op=True)
        out = tmp_path / variant
        out.mkdir()
        (out / "policy.xml").write_text(_serializations(export / "policy.xml")[variant])
        shutil.copy(export / "policy.bin", out / "policy.bin")
        model = ov.Core().read_model(out / "policy.xml")  # OpenVINO accepts this serialization
        assert "RandomUniform" in {op.get_type_name() for op in model.get_ops()}
        reason = OpenVINOAdapter().unsafe_device_reason(out / "policy.xml", "GPU")
        assert reason is not None
        assert "RandomUniform" in reason

    def test_unparsable_ir_fails_closed(self, tmp_path: Path) -> None:
        xml = tmp_path / "policy.xml"
        xml.write_text('<?xml version="1.0"?><net name="x"><layers><layer id="0" type="Parameter">')
        reason = OpenVINOAdapter().unsafe_device_reason(xml, "GPU")
        assert reason is not None
        assert "could not be checked" in reason
        assert OpenVINOAdapter().unsafe_device_reason(xml, "CPU") is None

    def test_ir_with_a_dtd_fails_closed_without_expanding_it(self, tmp_path: Path) -> None:
        xml = tmp_path / "policy.xml"
        laughs = '<!DOCTYPE net [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
        xml.write_text(f'<?xml version="1.0"?>{laughs}<net name="&b;"><layers><layer id="0" type="Parameter"/></layers></net>')
        reason = OpenVINOAdapter().unsafe_device_reason(xml, "GPU")
        assert reason is not None
        assert "could not be checked" in reason

    def test_auto_keeps_an_unparsable_ir_on_cpu(self, tmp_path: Path) -> None:
        from physicalai.inference.model import InferenceModel  # noqa: PLC0415

        export = _write_export(tmp_path / "broken", random_op=False)
        (export / "policy.xml").write_text("<net><layers><layer type='Parameter'>")
        messages: list[str] = []
        handler_id = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            with (
                patch.object(OpenVINOAdapter, "default_device", return_value="GPU"),
                patch.object(OpenVINOAdapter, "load"),
            ):
                model = InferenceModel(export, device="auto")
        finally:
            logger.remove(handler_id)
        assert model.device == "CPU"
        assert any("could not be checked" in m and "Re-export" in m for m in messages)
