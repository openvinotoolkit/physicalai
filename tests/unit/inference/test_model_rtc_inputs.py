# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""An RTC export runs only under RTCExecution, a plain one only under sync or async; RTC inputs match graph dtypes."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from typing_extensions import override

from physicalai.inference import InferenceModel
from physicalai.inference.preprocessors import StatsNormalizer
from physicalai.inference.preprocessors.base import Preprocessor
from physicalai.runtime import (
    AsyncExecution,
    ChunkedActionQueue,
    ExecutionModeError,
    PolicySource,
    RTCActionQueue,
    RTCExecution,
    SyncExecution,
)

RTC_INPUTS = ["prev_chunk_left_over", "inference_delay", "max_guidance_weight", "execution_horizon"]
CHUNK = 4
DIM = 2
# Only the tail: a normalized state comes out float64, which ONNX Runtime rejects on main too. The state is
# not an RTC input, so this change leaves it alone.
QUANTILE_STATS: dict[str, dict[str, list[float]]] = {
    "prev_chunk_left_over": {"q01": [-3.0, 0.5], "q99": [5.0, 1.5]},
}


def _feature(ftype: str, shape: list[int], name: str, dtype: str) -> dict[str, Any]:
    return {
        "class_path": "physicalai.inference.data.features.InferenceFeature",
        "init_args": {"ftype": ftype, "shape": shape, "name": name, "dtype": dtype},
    }


def _make_export_dir(
    tmp_path: Path,
    *,
    rtc: bool = True,
    declare_chunk_shape: bool = True,
    backend: str = "openvino",
    normalize: bool = False,
    denormalize: bool = False,
    rtc_block: bool = False,
) -> Path:
    export_dir = tmp_path / "export"
    export_dir.mkdir(exist_ok=True)
    artifact = "model.xml" if backend == "openvino" else "model.onnx"
    features = [_feature("STATE", [DIM], "state", "float32")]
    if rtc:
        if declare_chunk_shape:
            features.append(_feature("COMMON", [CHUNK, DIM], "prev_chunk_left_over", "float32"))
        features += [
            _feature("COMMON", [], "inference_delay", "int64"),
            _feature("COMMON", [], "max_guidance_weight", "float32"),
            _feature("COMMON", [], "execution_horizon", "int64"),
        ]
    model: dict[str, Any] = {
        "artifacts": {backend: artifact},
        "runner": {"class_path": "physicalai.inference.runners.SinglePass", "init_args": {}},
        "input_features": features,
    }
    if normalize:
        model["preprocessors"] = [{"type": "normalize", "stats": QUANTILE_STATS, "mode": "quantiles"}]
    if denormalize:
        # Manifest stats are float64, so the denormalized action, which RTC feeds back as the tail, is float64.
        action_stats = {"action": QUANTILE_STATS["prev_chunk_left_over"]}
        model["postprocessors"] = [{"type": "denormalize", "stats": action_stats, "mode": "quantiles"}]
    manifest: dict[str, Any] = {
        "format": "policy_package",
        "version": "1.0",
        "policy": {"name": "toy", "source": {"class_path": "toy.Toy"}},
        "model": model,
    }
    if rtc_block:
        manifest["rtc"] = {"chunk_size": CHUNK}
    (export_dir / "manifest.json").write_text(json.dumps(manifest))
    (export_dir / artifact).touch()
    if backend == "openvino":
        (export_dir / "model.bin").touch()
    return export_dir


# --- toy graphs: action = state + max_guidance_weight * prev_chunk_left_over; delay and horizon echoed ---------------


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | 0x80 if n else byte)
        if not n:
            return bytes(out)


def _field(number: int, payload: bytes | str | int) -> bytes:
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    data = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _value_info(name: str, elem_type: int, shape: list[int]) -> bytes:
    dims = b"".join(_field(1, _field(1, size)) for size in shape)
    return _field(1, name) + _field(2, _field(1, _field(1, elem_type) + _field(2, dims)))


def _toy_onnx_model(float_type: int = 1) -> bytes:
    """Encode the toy RTC graph as ONNX (protobuf wire format; the ``onnx`` package is not a dependency)."""
    float32, int64 = float_type, 7  # ONNX element types: 1 float, 10 float16, 11 double
    nodes = [
        ("Mul", ["prev_chunk_left_over", "max_guidance_weight"], ["guided"]),
        ("Add", ["guided", "state"], ["action"]),
        ("Identity", ["inference_delay"], ["delay_out"]),
        ("Identity", ["execution_horizon"], ["horizon_out"]),
    ]
    graph = b"".join(
        _field(1, b"".join(_field(1, i) for i in ins) + b"".join(_field(2, o) for o in outs) + _field(4, op))
        for op, ins, outs in nodes
    )
    graph += _field(2, "toy_rtc")
    for name, elem_type, shape in [
        ("state", float32, [1, DIM]),
        ("prev_chunk_left_over", float32, [1, CHUNK, DIM]),
        ("inference_delay", int64, []),
        ("max_guidance_weight", float32, []),
        ("execution_horizon", int64, []),
    ]:
        graph += _field(11, _value_info(name, elem_type, shape))
    for name, elem_type, shape in [
        ("action", float32, [1, CHUNK, DIM]),
        ("delay_out", int64, []),
        ("horizon_out", int64, []),
    ]:
        graph += _field(12, _value_info(name, elem_type, shape))
    return _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 13))


def _write_toy_openvino_model(path: Path, *, int32_input: bool = False) -> None:
    import openvino as ov  # noqa: PLC0415
    import openvino.opset13 as ops  # noqa: PLC0415

    state = ops.parameter([1, DIM], np.float32, name="state")
    prev = ops.parameter([1, CHUNK, DIM], np.float32, name="prev_chunk_left_over")
    delay = ops.parameter([], np.int64, name="inference_delay")
    weight = ops.parameter([], np.float32, name="max_guidance_weight")
    horizon = ops.parameter([], np.int64, name="execution_horizon")
    params = [state, prev, delay, weight, horizon]
    if int32_input:
        params.append(ops.parameter([1], np.int32, name="count"))
    for param in params:
        param.output(0).set_names({param.get_friendly_name()})
    zero = ops.constant(np.int64(0))
    results = [
        ops.result(ops.add(ops.multiply(prev, weight), state)),
        ops.result(ops.add(delay, zero)),  # its own tensor, so the input keeps its name
        ops.result(ops.add(horizon, zero)),
    ]
    names = ["action", "delay_out", "horizon_out"]
    if int32_input:
        results.append(ops.result(ops.add(params[-1], ops.constant(np.int32(0)))))
        names.append("count_out")
    for result, name in zip(results, names, strict=True):
        result.output(0).set_names({name})
    model = ov.Model(results, params, "toy_rtc")  # pyrefly: ignore[no-matching-overload]
    ov.save_model(model, path)


def _write_toy_model(export_dir: Path, backend: str) -> None:
    if backend == "onnx":
        (export_dir / "model.onnx").write_bytes(_toy_onnx_model())
    else:
        _write_toy_openvino_model(export_dir / "model.xml")


def _state(value: float = 0.5) -> dict[str, Any]:
    return {"state": np.full((1, DIM), value, dtype=np.float32)}


def _robot_obs() -> Any:  # noqa: ANN401
    """A robot observation PolicySource turns into ``{"state": ...}``."""
    return SimpleNamespace(state=np.full(DIM, 0.5, dtype=np.float32), images=None, timestamp=0.0)


def _rtc_sent(weight: float = 5.0) -> dict[str, Any]:
    """What ``RTCExecution`` adds to an observation for a guided chunk: NumPy scalars included."""
    return {
        "prev_chunk_left_over": np.ones((1, CHUNK, DIM), dtype=np.float32),
        "inference_delay": np.int64(1),
        "max_guidance_weight": np.float32(weight),
        "execution_horizon": np.int64(2),
    }


def _wait(condition: Callable[[], bool], timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


class _DropRtc(Preprocessor):
    """Builds a fresh dict without the RTC inputs, as XR0's preprocessor does."""

    @override
    def __call__(self, inputs: dict) -> dict:
        return {k: v for k, v in inputs.items() if k not in RTC_INPUTS}


class _CastState(Preprocessor):
    """Casts the state to a given dtype."""

    def __init__(self, dtype: np.dtype) -> None:
        self.dtype = dtype

    @override
    def __call__(self, inputs: dict) -> dict:
        return {**inputs, "state": inputs["state"].astype(self.dtype)}


class _SupplyRtc(Preprocessor):
    """Supplies all four RTC inputs itself."""

    @override
    def __call__(self, inputs: dict) -> dict:
        return {**inputs, **_rtc_sent(weight=2.0)}


@pytest.fixture
def adapter() -> Iterator[MagicMock]:
    adapter = MagicMock()
    adapter.input_names = ["state", *RTC_INPUTS]
    adapter.output_names = ["action"]
    adapter.default_device.return_value = "cpu"
    adapter.predict.side_effect = lambda inputs: {
        "action": (
            np.repeat(inputs["state"][:, np.newaxis], CHUNK, axis=1)
            + inputs.get("max_guidance_weight", 0) * inputs.get("prev_chunk_left_over", 0)
        ).astype(np.float32)
    }
    with patch("physicalai.inference.model.get_adapter", return_value=adapter):
        yield adapter


def _feeds(adapter: MagicMock, call: int = -1) -> dict[str, Any]:
    return adapter.predict.call_args_list[call].args[0]


def _refill(execution: SyncExecution | AsyncExecution | RTCExecution, queue: Any, threshold: int) -> None:  # noqa: ANN401
    """Play the queue down below ``threshold`` and wait for the mode's refill."""
    before = execution.inference_count
    while not queue.below_threshold(threshold):
        queue.pop()
    execution.maybe_request(_state(0.25))
    _wait(lambda: execution.inference_count > before)


RTC_EXPORT_IN_SYNC = (
    "This model was exported with real-time chunking (RTC), so {mode} cannot run it: its graph takes the RTC inputs"
    " (prev_chunk_left_over, inference_delay, max_guidance_weight, execution_horizon). Run it with RTCExecution, or"
    " export it without RTC to use SyncExecution or AsyncExecution."
)
PLAIN_EXPORT_IN_RTC = (
    "This model was exported without real-time chunking (RTC), so RTCExecution cannot run it: its graph takes none"
    " of the RTC inputs (prev_chunk_left_over, inference_delay, max_guidance_weight, execution_horizon). Export it"
    " with RTC enabled, or run it with SyncExecution or AsyncExecution."
)
UNKNOWN_SYNC = (
    "Could not verify that this model was exported without real-time chunking (RTC): it does not report its graph"
    " inputs (a remote model, or an adapter that does not name them). {mode} does not send the RTC inputs, so an RTC"
    " export runs only if the caller or a hook supplies them. Run an RTC export with RTCExecution."
)
UNKNOWN_RTC = (
    "Could not verify that this model was exported with real-time chunking (RTC): it does not report its graph"
    " inputs (a remote model, or an adapter that does not name them). RTCExecution sends the RTC inputs; a model"
    " exported without RTC may ignore them and run unguided, or reject them."
)
EXECUTION_LOGGER = "physicalai.runtime.execution.base"


def _write_toy_plain_openvino_model(path: Path) -> None:
    import openvino as ov  # noqa: PLC0415
    import openvino.opset13 as ops  # noqa: PLC0415

    state = ops.parameter([1, DIM], np.float32, name="state")
    state.output(0).set_names({"state"})
    action = ops.result(
        ops.add(
            ops.unsqueeze(state, ops.constant(np.array([1], np.int64))),
            ops.constant(np.zeros((1, CHUNK, DIM), np.float32)),
        )
    )
    action.output(0).set_names({"action"})
    ov.save_model(ov.Model([action], [state], "toy_plain"), path)  # pyrefly: ignore[no-matching-overload]


def _plain_onnx_model() -> bytes:
    """A plain ONNX graph: ``action = state``, no RTC inputs."""
    graph = _field(1, _field(1, "state") + _field(2, "action") + _field(4, "Identity")) + _field(2, "toy_plain")
    graph += _field(11, _value_info("state", 1, [1, DIM])) + _field(12, _value_info("action", 1, [1, DIM]))
    return _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 13))


def _real_model(tmp_path: Path, backend: str, *, rtc: bool) -> InferenceModel:
    export_dir = _make_export_dir(tmp_path, backend=backend, rtc=rtc)
    if rtc:
        _write_toy_model(export_dir, backend)
    elif backend == "onnx":
        (export_dir / "model.onnx").write_bytes(_plain_onnx_model())
    else:
        _write_toy_plain_openvino_model(export_dir / "model.xml")
    return InferenceModel(export_dir)


def _write_aliased_openvino_model(path: Path, *, rtc: bool) -> None:
    """Like the toy graphs, but one input tensor has two names: a plain one first, then the canonical one."""
    import openvino as ov  # noqa: PLC0415
    import openvino.opset13 as ops  # noqa: PLC0415

    state = ops.parameter([1, DIM], np.float32, name="state")
    params = [state]
    base = ops.unsqueeze(state, ops.constant(np.array([1], np.int64)))
    if rtc:
        prev = ops.parameter([1, CHUNK, DIM], np.float32, name="prev_chunk_left_over")
        delay = ops.parameter([], np.int64, name="inference_delay")
        weight = ops.parameter([], np.float32, name="w")
        horizon = ops.parameter([], np.int64, name="execution_horizon")
        params += [prev, delay, weight, horizon]
        for param in (prev, delay, horizon):
            param.output(0).set_names({param.get_friendly_name()})
        weight.output(0).set_names({"aaa_weight", "max_guidance_weight"})  # any_name is "aaa_weight"
        state.output(0).set_names({"state"})
        unused = ops.multiply(ops.convert(ops.add(delay, horizon), np.float32), ops.constant(np.float32(0)))
        action = ops.add(ops.add(base, ops.multiply(prev, weight)), unused)
    else:
        state.output(0).set_names({"aaa_state", "state"})  # any_name is "aaa_state"
        action = ops.add(base, ops.constant(np.zeros((1, CHUNK, DIM), np.float32)))
    result = ops.result(action)
    result.output(0).set_names({"action"})
    ov.save_model(ov.Model([result], params, "toy_aliased"), path)  # pyrefly: ignore[no-matching-overload]


# --- an RTC export under sync or async: refused at start, before any worker or inference ----------------------------


@pytest.mark.parametrize("backend", ["onnx", "openvino"])
@pytest.mark.parametrize(
    ("rtc_export", "mode"),
    [(True, SyncExecution), (True, AsyncExecution), (False, RTCExecution)],
    ids=["rtc-export-sync", "rtc-export-async", "plain-export-rtc"],
)
def test_a_mismatch_is_refused_at_start_before_any_thread_or_inference(
    tmp_path: Path, backend: str, rtc_export: bool, mode: type
) -> None:
    model = _real_model(tmp_path, backend, rtc=rtc_export)
    assert model.rtc_inputs == (tuple(RTC_INPUTS) if rtc_export else ())
    execution = mode(chunk_size=CHUNK, execution_horizon=2) if mode is RTCExecution else mode()
    queue: Any = RTCActionQueue() if mode is RTCExecution else ChunkedActionQueue()
    original_start = threading.Thread.start

    with (
        patch.object(threading.Thread, "start", autospec=True, side_effect=original_start) as thread_start,
        patch.object(model.adapter, "predict", wraps=model.adapter.predict) as predict,
        pytest.raises(ExecutionModeError) as refused,
    ):
        execution.start(model, queue)

    expected = RTC_EXPORT_IN_SYNC.format(mode=mode.__name__) if rtc_export else PLAIN_EXPORT_IN_RTC
    assert str(refused.value) == expected
    assert isinstance(refused.value, ValueError)
    thread_start.assert_not_called()
    predict.assert_not_called()
    with pytest.raises(RuntimeError, match="start\\(\\) must be called"):
        execution.warmup(_state())


@pytest.mark.parametrize("mode", [SyncExecution, AsyncExecution])
def test_a_preprocessor_that_supplies_rtc_inputs_does_not_make_sync_run_an_rtc_export(
    tmp_path: Path, adapter: MagicMock, mode: type
) -> None:
    # The graph decides: RTC inputs supplied by a hook do not make an RTC export a plain one.
    model = InferenceModel(_make_export_dir(tmp_path), preprocessors=[_SupplyRtc()])

    with pytest.raises(ExecutionModeError, match=re.escape("so " + mode.__name__ + " cannot run it")):
        mode().start(model, ChunkedActionQueue())
    adapter.predict.assert_not_called()


@pytest.mark.parametrize(
    "graph_rtc_inputs",
    [["inference_delay"], ["prev_chunk_left_over", "max_guidance_weight"]],
    ids=["delay-only", "tail-and-weight"],
)
def test_sync_refuses_a_graph_with_some_rtc_inputs_and_names_them(
    tmp_path: Path, adapter: MagicMock, graph_rtc_inputs: list[str]
) -> None:
    adapter.input_names = ["state", *graph_rtc_inputs]
    model = InferenceModel(_make_export_dir(tmp_path))

    with pytest.raises(ExecutionModeError) as refused:
        SyncExecution().start(model, ChunkedActionQueue())

    assert f"its graph takes the RTC inputs ({', '.join(graph_rtc_inputs)})." in str(refused.value)


@pytest.mark.parametrize("backend", ["onnx", "openvino"])
def test_rtc_runs_an_rtc_export_with_a_guided_refill(tmp_path: Path, backend: str) -> None:
    export_dir = _make_export_dir(tmp_path, backend=backend)
    _write_toy_model(export_dir, backend)
    model = InferenceModel(export_dir)
    queue = RTCActionQueue()
    rtc = RTCExecution(chunk_size=CHUNK, execution_horizon=2, max_guidance_weight=5.0)

    with patch.object(model.adapter, "predict", wraps=model.adapter.predict) as predict:
        rtc.start(model, queue)
        try:
            rtc.warmup(_state())
            _refill(rtc, queue, rtc.queue_threshold)
        finally:
            rtc.stop()

    first, refill = predict.call_args_list[0].args[0], predict.call_args_list[-1].args[0]
    assert set(first) == {"state", *RTC_INPUTS}
    assert refill["max_guidance_weight"] == np.float32(5.0)
    assert refill["execution_horizon"] == 2  # noqa: PLR2004


# --- an export without RTC inputs under RTC: refused at start; under sync and async it runs --------------------------


@pytest.mark.parametrize("drop", [False, True], ids=["plain", "xr0-style-drop"])
def test_rtc_refuses_an_export_without_rtc_inputs(tmp_path: Path, adapter: MagicMock, drop: bool) -> None:
    adapter.input_names = ["state"]
    preprocessors: list[Preprocessor] = [_DropRtc()] if drop else []
    model = InferenceModel(_make_export_dir(tmp_path, rtc=False), preprocessors=preprocessors)
    assert model.rtc_inputs == ()
    rtc = RTCExecution(chunk_size=CHUNK, execution_horizon=2)

    with pytest.raises(ExecutionModeError) as refused:
        rtc.start(model, RTCActionQueue())

    assert str(refused.value) == PLAIN_EXPORT_IN_RTC
    adapter.predict.assert_not_called()
    assert getattr(rtc, "_thread", None) is None


@pytest.mark.parametrize("mode", [SyncExecution, AsyncExecution])
def test_sync_and_async_run_a_plain_export_without_a_warning(
    tmp_path: Path, mode: type, caplog: pytest.LogCaptureFixture
) -> None:
    export_dir = _make_export_dir(tmp_path, rtc=False)
    _write_toy_plain_openvino_model(export_dir / "model.xml")
    model = InferenceModel(export_dir)
    queue = ChunkedActionQueue()
    execution = mode()

    with caplog.at_level(logging.WARNING, logger=EXECUTION_LOGGER):
        execution.start(model, queue)
    try:
        execution.warmup(_state(0.5))
        _refill(execution, queue, CHUNK // 2)
    finally:
        execution.stop()

    assert not caplog.text
    np.testing.assert_allclose(queue.pop(), [0.25, 0.25])  # type: ignore[arg-type]


def test_manifest_rtc_block_does_not_bypass_the_refusal(tmp_path: Path, adapter: MagicMock) -> None:
    adapter.input_names = ["state"]
    model = InferenceModel(_make_export_dir(tmp_path, rtc=False, rtc_block=True))

    with pytest.raises(ExecutionModeError, match=re.escape(PLAIN_EXPORT_IN_RTC)):
        RTCExecution(chunk_size=CHUNK, execution_horizon=2).start(model, RTCActionQueue())


def test_a_stale_manifest_listing_rtc_inputs_runs_its_plain_graph_under_sync(
    tmp_path: Path, adapter: MagicMock
) -> None:
    # The graph decides, not the manifest: these input features list RTC inputs the graph does not take.
    adapter.input_names = ["state"]
    model = InferenceModel(_make_export_dir(tmp_path))

    execution = SyncExecution()
    execution.start(model, ChunkedActionQueue())
    execution.warmup(_state())

    assert set(_feeds(adapter)) == {"state"}


# --- partial or unknown: a warning, and the run starts -------------------------------------------------------------


def test_rtc_warns_and_starts_for_a_partial_rtc_signature(
    tmp_path: Path, adapter: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    # A graph with fixed delay and horizon can still use the tail and the weight.
    adapter.input_names = ["state", "prev_chunk_left_over", "max_guidance_weight"]
    model = InferenceModel(_make_export_dir(tmp_path))
    assert model.rtc_inputs == ("prev_chunk_left_over", "max_guidance_weight")
    rtc = RTCExecution(chunk_size=CHUNK, execution_horizon=2, max_guidance_weight=5.0)
    queue = RTCActionQueue()
    with caplog.at_level(logging.WARNING, logger=EXECUTION_LOGGER):
        rtc.start(model, queue)
    try:
        rtc.warmup(_state())
        _refill(rtc, queue, rtc.queue_threshold)
    finally:
        rtc.stop()

    assert (
        "This model's graph takes only some RTC inputs (prev_chunk_left_over, max_guidance_weight); RTCExecution"
        " drops the others." in caplog.text
    )
    assert _feeds(adapter)["max_guidance_weight"] == np.float32(5.0)
    assert set(_feeds(adapter)) == {"state", "prev_chunk_left_over", "max_guidance_weight"}


@pytest.mark.parametrize(
    ("mode", "warning"),
    [
        (SyncExecution, UNKNOWN_SYNC.format(mode="SyncExecution")),
        (AsyncExecution, UNKNOWN_SYNC.format(mode="AsyncExecution")),
        (RTCExecution, UNKNOWN_RTC),
    ],
)
def test_every_mode_warns_and_starts_when_the_graph_inputs_are_unknown(
    tmp_path: Path, adapter: MagicMock, caplog: pytest.LogCaptureFixture, mode: type, warning: str
) -> None:
    adapter.input_names = []
    model = InferenceModel(_make_export_dir(tmp_path))
    assert model.rtc_inputs is None
    execution = mode(chunk_size=CHUNK, execution_horizon=2) if mode is RTCExecution else mode()
    queue: Any = RTCActionQueue() if mode is RTCExecution else ChunkedActionQueue()

    with caplog.at_level(logging.WARNING, logger=EXECUTION_LOGGER):
        execution.start(model, queue)
    try:
        execution.warmup({**_state(), **(_rtc_sent() if mode is not RTCExecution else {})})
    finally:
        execution.stop()

    # The caller supplies the RTC inputs under sync and async: the run works, so the warning must not promise failure.
    assert warning in caplog.text
    assert adapter.predict.call_count == 1


def test_remote_model_is_unknown_and_starts_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("zenoh")
    pytest.importorskip("msgpack")
    from physicalai.inference.remote import RemoteInferenceModel  # noqa: PLC0415

    client = RemoteInferenceModel("cell1-toy", port=12345)
    with patch.object(RemoteInferenceModel, "connect") as connect:
        assert client.rtc_inputs is None
        with caplog.at_level(logging.WARNING, logger=EXECUTION_LOGGER):
            SyncExecution().start(client, ChunkedActionQueue())
    connect.assert_not_called()
    assert UNKNOWN_SYNC.format(mode="SyncExecution") in caplog.text


def test_a_model_without_rtc_inputs_attribute_is_unknown(caplog: pytest.LogCaptureFixture) -> None:
    class _Duck:
        """A model object that is not an InferenceModel."""

    with caplog.at_level(logging.WARNING, logger=EXECUTION_LOGGER):
        SyncExecution().start(_Duck(), ChunkedActionQueue())  # type: ignore[arg-type]

    assert UNKNOWN_SYNC.format(mode="SyncExecution") in caplog.text


# --- calling an RTC export directly without RTC inputs ---------------------------------------------------------------


@pytest.mark.usefixtures("adapter")
def test_direct_call_without_rtc_inputs_says_how_to_run_it(tmp_path: Path) -> None:
    model = InferenceModel(_make_export_dir(tmp_path))

    with pytest.raises(KeyError) as missing:
        model(_state())

    message = missing.value.args[0]
    assert message.startswith("Expected input 'prev_chunk_left_over' not found in inputs.")
    assert message.endswith(
        "This model was exported with real-time chunking (RTC). Run it with RTCExecution, which sends the RTC inputs,"
        " or export it without RTC to use SyncExecution or AsyncExecution."
    )


def test_a_missing_plain_input_gets_no_rtc_hint(tmp_path: Path, adapter: MagicMock) -> None:
    adapter.input_names = ["state", "other"]
    model = InferenceModel(_make_export_dir(tmp_path, rtc=False))

    with pytest.raises(KeyError) as missing:
        model(_state())

    assert "RTC" not in missing.value.args[0]


# --- PolicySource -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rtc_export", [True, False], ids=["rtc-export-sync", "plain-export-rtc"])
def test_a_refused_policy_source_leaves_the_caller_s_model_open_for_the_matching_mode(
    tmp_path: Path, adapter: MagicMock, rtc_export: bool
) -> None:
    if not rtc_export:
        adapter.input_names = ["state"]
    model = InferenceModel(_make_export_dir(tmp_path, rtc=rtc_export))
    wrong = RTCExecution(chunk_size=CHUNK, execution_horizon=2) if not rtc_export else SyncExecution()
    refused = PolicySource(model=model, execution=wrong, action_queue=RTCActionQueue() if not rtc_export else None)

    with pytest.raises(ExecutionModeError):
        refused.connect(bus=MagicMock(), session_id="probe")
    refused.disconnect()  # never connected: nothing to stop or close

    adapter.close.assert_not_called()
    adapter.predict.assert_not_called()
    # The same model runs with the mode it was exported for.
    right = RTCExecution(chunk_size=CHUNK, execution_horizon=2) if rtc_export else SyncExecution()
    queue = RTCActionQueue() if rtc_export else None
    source = PolicySource(model=model, execution=right, action_queue=queue)
    source.connect(bus=MagicMock(), session_id="probe")
    try:
        action = source.update(_robot_obs(), {}, 0)
    finally:
        source.disconnect()
    assert action.shape == (DIM,)
    adapter.close.assert_called_once()


def test_an_async_restart_waits_for_the_old_worker_before_checking_the_new_model(
    tmp_path: Path, adapter: MagicMock
) -> None:
    """A worker still inside the model makes start() refuse the restart as on main, and nothing closes the model."""
    adapter.input_names = ["state"]
    model = InferenceModel(_make_export_dir(tmp_path, rtc=False))
    inside, release = threading.Event(), threading.Event()
    plain_predict = adapter.predict.side_effect

    def held_predict(inputs: dict[str, Any]) -> dict[str, Any]:
        if threading.current_thread().name == "InferenceThread":
            inside.set()
            release.wait(10)
        return plain_predict(inputs)

    adapter.predict.side_effect = held_predict
    execution = AsyncExecution()
    source = PolicySource(model=model, execution=execution)
    source.connect(bus=MagicMock(), session_id="first")
    source.update(_robot_obs(), {}, 0)  # warmup on this thread
    queue = source.action_queue
    while not queue.below_threshold(max(1, CHUNK // 2)):
        queue.pop()
    execution.maybe_request(_state())
    assert inside.wait(5)
    try:
        with (
            patch("physicalai.runtime.execution.async_execution._JOIN_TIMEOUT_S", 0.05),
            patch("physicalai.runtime.execution.async_execution._STRAGGLER_GRACE_S", 0.05),
        ):
            execution.stop()
            # The model now reports an RTC signature (a lazily loaded graph, say): the worker guard still comes first.
            adapter.input_names = ["state", *RTC_INPUTS]
            with pytest.raises(RuntimeError, match="still inside the model"):
                execution.start(model, ChunkedActionQueue())
    finally:
        release.set()
    adapter.close.assert_not_called()


def test_policy_source_closes_a_model_once_after_a_normal_run(tmp_path: Path, adapter: MagicMock) -> None:
    adapter.input_names = ["state"]
    model = InferenceModel(_make_export_dir(tmp_path, rtc=False))
    source = PolicySource(model=model, execution=SyncExecution())

    source.connect(bus=MagicMock(), session_id="probe")
    source.disconnect()

    adapter.close.assert_called_once()


# --- dtypes at the graph boundary under RTC: float64 from manifest stats meets a float32 graph input ------------------


@pytest.mark.parametrize("backend", ["onnx", "openvino"])
def test_normalized_and_denormalized_export_runs_a_guided_rtc_refill(tmp_path: Path, backend: str) -> None:
    export_dir = _make_export_dir(tmp_path, backend=backend, normalize=True, denormalize=True)
    _write_toy_model(export_dir, backend)
    model = InferenceModel(export_dir)

    with patch.object(model.adapter, "predict", wraps=model.adapter.predict) as predict:
        rtc_queue = RTCActionQueue()
        rtc = RTCExecution(chunk_size=CHUNK, execution_horizon=2, max_guidance_weight=5.0)
        rtc.start(model, rtc_queue)
        try:
            rtc.warmup(_state())
            while not rtc_queue.below_threshold(rtc.queue_threshold):
                rtc_queue.pop()
            left_over = rtc_queue.get_left_over()
            rtc.maybe_request(_state(0.25))
            _wait(lambda: rtc_queue.remaining == CHUNK)  # the guided chunk is merged
            merged = np.stack([rtc_queue.pop() for _ in range(CHUNK)])  # type: ignore[arg-type]
        finally:
            rtc.stop()

    assert left_over is not None
    feeds = predict.call_args_list[-1].args[0]
    # The tail RTC feeds back is the denormalized (float64) action; the graph gets it normalized, as float32.
    padded = np.zeros((1, CHUNK, DIM))
    padded[0, : len(left_over)] = left_over
    expected_tail = model.preprocessors[0]({"prev_chunk_left_over": padded})["prev_chunk_left_over"]
    assert feeds["prev_chunk_left_over"].dtype == np.float32
    np.testing.assert_array_equal(feeds["prev_chunk_left_over"], expected_tail.astype(np.float32))
    assert feeds["max_guidance_weight"] == np.float32(5.0)
    # The merged actions are the guided graph output, denormalized.
    raw = feeds["state"][:, np.newaxis] + feeds["max_guidance_weight"] * feeds["prev_chunk_left_over"]
    expected = model.postprocessors[0]({"action": raw})["action"][0]
    np.testing.assert_allclose(merged, expected, rtol=1e-6)


@pytest.mark.parametrize(("onnx_type", "dtype"), [(10, np.float16), (11, np.float64)], ids=["f16", "f64"])
def test_rtc_inputs_follow_the_graph_float_type(tmp_path: Path, onnx_type: int, dtype: type) -> None:
    export_dir = _make_export_dir(tmp_path, backend="onnx")
    (export_dir / "model.onnx").write_bytes(_toy_onnx_model(onnx_type))
    # The pipeline brings the state (not an RTC input) to the graph's type; the RTC inputs are converted here.
    normalizer = StatsNormalizer(stats=QUANTILE_STATS, mode="quantiles")
    model = InferenceModel(export_dir, preprocessors=[normalizer, _CastState(np.dtype(dtype))])

    with patch.object(model.adapter, "predict", wraps=model.adapter.predict) as predict:
        rtc_queue = RTCActionQueue()
        rtc = RTCExecution(chunk_size=CHUNK, execution_horizon=2, max_guidance_weight=5.0)
        rtc.start(model, rtc_queue)
        try:
            rtc.warmup(_state())
            _refill(rtc, rtc_queue, rtc.queue_threshold)
        finally:
            rtc.stop()

    for call in predict.call_args_list:
        feeds = call.args[0]
        for name in ["state", "prev_chunk_left_over", "max_guidance_weight"]:
            assert feeds[name].dtype == dtype, name
    assert predict.call_args_list[-1].args[0]["max_guidance_weight"] == dtype(5.0)


def test_bf16_input_is_left_to_openvino(tmp_path: Path) -> None:
    import openvino as ov  # noqa: PLC0415
    import openvino.opset13 as ops  # noqa: PLC0415

    x = ops.parameter([2], ov.Type.bf16, name="x")
    x.output(0).set_names({"x"})
    out = ops.result(ops.convert(x, np.float32))
    out.output(0).set_names({"action"})
    export_dir = _make_export_dir(tmp_path, rtc=False)
    ov.save_model(ov.Model([out], [x], "bf16"), export_dir / "model.xml")  # pyrefly: ignore[no-matching-overload]
    model = InferenceModel(export_dir)
    assert "x" not in model.adapter.input_dtypes

    outputs = model({"x": np.array([0x3F80, 0x4000], dtype=np.uint16)})  # bf16 bit patterns of 1 and 2

    np.testing.assert_array_equal(outputs["action"], [1.0, 2.0])


# --- a refused start on a reused execution leaves it stopped -----------------------------------------------------------


@pytest.mark.parametrize("mode", [SyncExecution, AsyncExecution, RTCExecution])
def test_a_refused_restart_leaves_a_reused_execution_stopped(tmp_path: Path, mode: type) -> None:
    rtc = mode is RTCExecution
    (tmp_path / "fits").mkdir()
    (tmp_path / "other").mkdir()
    fits = _real_model(tmp_path / "fits", "openvino", rtc=rtc)
    other = _real_model(tmp_path / "other", "openvino", rtc=not rtc)
    execution = mode(chunk_size=CHUNK, execution_horizon=2) if rtc else mode()

    def queue() -> Any:  # noqa: ANN401
        return RTCActionQueue() if rtc else ChunkedActionQueue()

    obs = _state()
    first = queue()
    execution.start(fits, first)
    execution.warmup(obs)
    execution.stop()
    pushed = first.remaining

    with pytest.raises(ExecutionModeError):
        execution.start(other, queue())
    with (
        patch.object(fits.adapter, "predict", wraps=fits.adapter.predict) as old_predict,
        patch.object(other.adapter, "predict", wraps=other.adapter.predict) as new_predict,
    ):
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="start\\(\\) must be called"):
            execution.warmup(obs)
        assert time.monotonic() - started < 1.0  # refused at once, not after a warmup timeout
        if rtc:
            execution.maybe_request(obs)  # RTC ignores a request before start, as on main
        else:
            with pytest.raises(RuntimeError, match="start\\(\\) must be called"):
                execution.maybe_request(obs)
    old_predict.assert_not_called()
    new_predict.assert_not_called()
    assert first.remaining == pushed  # nothing reached the old run's queue

    again = queue()
    execution.start(fits, again)  # a matching model starts as usual
    try:
        execution.warmup(obs)
    finally:
        execution.stop()
    assert again.remaining > 0


def test_a_warmup_that_overlaps_a_refused_rtc_restart_fails_at_once(tmp_path: Path) -> None:
    """Interleaving: warmup() is entered on the old bindings, a restart with a plain export is refused, then the
    warmup registers. It must fail at once, not wait 120 s for a worker the refused start never ran."""
    from physicalai.runtime.execution import rtc as rtc_module  # noqa: PLC0415

    (tmp_path / "fits").mkdir()
    (tmp_path / "plain").mkdir()
    fits = _real_model(tmp_path / "fits", "openvino", rtc=True)
    plain = _real_model(tmp_path / "plain", "openvino", rtc=False)
    execution = RTCExecution(chunk_size=CHUNK, execution_horizon=2)
    execution.start(fits, RTCActionQueue())
    execution.warmup(_state())
    execution.stop()
    entered, go = threading.Event(), threading.Event()
    real_signal = rtc_module._WarmupSignal  # noqa: SLF001

    def paused_signal() -> Any:  # noqa: ANN401
        # warmup() builds its signal before it registers: pause it there until the refusal is done.
        entered.set()
        go.wait(10)
        return real_signal()

    outcome: list[BaseException] = []

    def overlapping_warmup() -> None:
        try:
            execution.warmup(_state())
        except BaseException as error:  # noqa: BLE001  # recorded for the assertion
            outcome.append(error)

    with patch.object(rtc_module, "_WarmupSignal", paused_signal):
        worker = threading.Thread(target=overlapping_warmup, daemon=True)
        worker.start()
        assert entered.wait(5)
        with pytest.raises(ExecutionModeError):
            execution.start(plain, RTCActionQueue())
        started = time.monotonic()
        go.set()
        worker.join(timeout=5)

    assert not worker.is_alive(), "the overlapping warmup waits for a worker the refused start never ran"
    assert time.monotonic() - started < 1.0
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    assert "start() must be called" in str(outcome[0])


# --- OpenVINO tensors with several names ------------------------------------------------------------------------------


def test_an_aliased_rtc_input_makes_an_rtc_export(tmp_path: Path) -> None:
    export_dir = _make_export_dir(tmp_path)
    _write_aliased_openvino_model(export_dir / "model.xml", rtc=True)
    model = InferenceModel(export_dir)
    assert model.adapter.input_names[3] == "aaa_weight"
    assert model.adapter.input_aliases == {"aaa_weight": ("max_guidance_weight",)}
    assert model.rtc_inputs == tuple(RTC_INPUTS)

    with pytest.raises(ExecutionModeError, match="max_guidance_weight"):
        SyncExecution().start(model, ChunkedActionQueue())
    rtc = RTCExecution(chunk_size=CHUNK, execution_horizon=2)
    rtc.start(model, RTCActionQueue())  # not refused as a plain export
    rtc.stop()


def test_an_aliased_plain_input_keeps_a_plain_export(tmp_path: Path) -> None:
    export_dir = _make_export_dir(tmp_path, rtc=False)
    _write_aliased_openvino_model(export_dir / "model.xml", rtc=False)
    model = InferenceModel(export_dir)
    assert model.adapter.input_aliases == {"aaa_state": ("state",)}
    assert model.rtc_inputs == ()

    with pytest.raises(ExecutionModeError, match=re.escape(PLAIN_EXPORT_IN_RTC)):
        RTCExecution(chunk_size=CHUNK, execution_horizon=2).start(model, RTCActionQueue())
    SyncExecution().start(model, ChunkedActionQueue())


def test_aliases_do_not_change_how_inputs_are_fed(tmp_path: Path) -> None:
    """Aliases only tell an RTC export: inputs are fed under ``input_names`` as on main, never under another name."""
    export_dir = _make_export_dir(tmp_path)
    _write_aliased_openvino_model(export_dir / "model.xml", rtc=True)
    model = InferenceModel(export_dir)

    with pytest.raises(KeyError, match="Expected input 'aaa_weight' not found"):
        model({**_state(0.0), **_rtc_sent(weight=5.0)})  # max_guidance_weight is not looked up for aaa_weight
    sent = {name: value for name, value in _rtc_sent(weight=5.0).items() if name != "max_guidance_weight"}
    with patch.object(model.adapter, "predict", wraps=model.adapter.predict) as predict:
        outputs = model({**_state(0.0), **sent, "aaa_weight": np.array(5.0, dtype=np.float32)})

    assert set(predict.call_args.args[0]) == {
        "state",
        "prev_chunk_left_over",
        "inference_delay",
        "aaa_weight",
        "execution_horizon",
    }
    np.testing.assert_allclose(outputs["action"], 5.0)


def test_onnx_inputs_have_no_aliases(tmp_path: Path) -> None:
    model = _real_model(tmp_path, "onnx", rtc=True)
    assert model.adapter.input_aliases == {}
    assert model.rtc_inputs == tuple(RTC_INPUTS)


class TestDirectCalls:
    """Direct ``InferenceModel`` calls: which RTC inputs a graph takes, and their conversion at the graph boundary."""

    def test_rtc_inputs_is_a_graph_fact(self, tmp_path: Path, adapter: MagicMock) -> None:
        assert InferenceModel(_make_export_dir(tmp_path)).rtc_inputs == tuple(RTC_INPUTS)
        adapter.input_names = ["state", "prev_chunk_left_over", "inference_delay"]
        assert InferenceModel(_make_export_dir(tmp_path)).rtc_inputs == ("prev_chunk_left_over", "inference_delay")
        adapter.input_names = []
        assert InferenceModel(_make_export_dir(tmp_path)).rtc_inputs is None

    def test_rtc_scalars_become_rank0_arrays_for_a_typed_adapter(self, tmp_path: Path, adapter: MagicMock) -> None:
        adapter.input_dtypes = {"inference_delay": np.dtype(np.int64)}  # a typed adapter, like OpenVINO and ORT
        model = InferenceModel(_make_export_dir(tmp_path))

        model({**_state(), **_rtc_sent()})

        feeds = _feeds(adapter)
        for name, value, dtype in [
            ("inference_delay", 1, np.int64),
            ("max_guidance_weight", 5.0, np.float32),
            ("execution_horizon", 2, np.int64),
        ]:
            assert isinstance(feeds[name], np.ndarray), name  # rank 0, which ONNX Runtime accepts
            assert feeds[name].shape == (), name
            assert feeds[name].dtype == dtype, name
            assert feeds[name] == dtype(value), name

    def test_caller_rtc_inputs_are_kept(self, tmp_path: Path, adapter: MagicMock) -> None:
        model = InferenceModel(_make_export_dir(tmp_path))
        inputs = {**_state(), **_rtc_sent()}

        model(inputs)

        assert _feeds(adapter)["prev_chunk_left_over"] is inputs["prev_chunk_left_over"]
        assert _feeds(adapter)["max_guidance_weight"] == np.float32(5.0)

    def test_adapter_without_declared_types_gets_inputs_as_before(self, tmp_path: Path, adapter: MagicMock) -> None:
        inputs = {**_state(), **_rtc_sent()}

        InferenceModel(_make_export_dir(tmp_path))(inputs)

        assert isinstance(_feeds(adapter)["inference_delay"], np.int64)  # a NumPy scalar, untouched
        assert _feeds(adapter)["max_guidance_weight"] is inputs["max_guidance_weight"]

    def test_only_rtc_inputs_are_converted(self, tmp_path: Path, adapter: MagicMock) -> None:
        adapter.input_names = ["state", "count", *RTC_INPUTS]
        adapter.input_dtypes = {
            "state": np.dtype(np.float32),
            "count": np.dtype(np.int32),
            "prev_chunk_left_over": np.dtype(np.float32),
            "inference_delay": np.dtype(np.int32),
        }
        model = InferenceModel(_make_export_dir(tmp_path))
        state, count = np.full((1, DIM), 0.5), np.array([3], dtype=np.int64)

        model({"state": state, "count": count, **_rtc_sent(), "prev_chunk_left_over": np.ones((1, CHUNK, DIM))})

        feeds = _feeds(adapter)
        assert feeds["prev_chunk_left_over"].dtype == np.float32
        assert feeds["inference_delay"].dtype == np.int32
        assert feeds["state"] is state  # not an RTC input: exactly as on main
        assert feeds["count"] is count

    @pytest.mark.parametrize(
        ("name", "value", "dtype"),
        [
            ("inference_delay", np.array(2**40, dtype=np.int64), np.int32),
            ("max_guidance_weight", np.array(1e300), np.float32),
        ],
        ids=["int64-overflow", "float64-overflow"],
    )
    def test_rtc_values_that_do_not_fit_raise(
        self, tmp_path: Path, adapter: MagicMock, name: str, value: np.ndarray, dtype: type
    ) -> None:
        adapter.input_dtypes = {name: np.dtype(dtype)}
        model = InferenceModel(_make_export_dir(tmp_path))

        with pytest.raises(ValueError, match="outside the range"):
            model({**_state(), **_rtc_sent(), name: value})
        adapter.predict.assert_not_called()

    def test_int32_non_rtc_input_behaves_as_on_main(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path)
        _write_toy_openvino_model(export_dir / "model.xml", int32_input=True)
        model = InferenceModel(export_dir)
        count = np.array([7], dtype=np.int64)
        inputs = {**_state(), "count": count, **_rtc_sent()}

        with patch.object(model.adapter, "predict", wraps=model.adapter.predict) as predict:
            outputs = model(inputs)

        assert predict.call_args.args[0]["count"] is count  # handed to OpenVINO unchanged, as on main
        np.testing.assert_array_equal(outputs["count_out"], [7])

    def test_onnx_still_rejects_an_out_of_range_uint8_feed(self, tmp_path: Path) -> None:
        export_dir = _make_export_dir(tmp_path, rtc=False, backend="onnx")
        uint8 = 2
        graph = _field(1, _field(1, "x") + _field(2, "action") + _field(4, "Identity")) + _field(2, "u8")
        graph += _field(11, _value_info("x", uint8, [2])) + _field(12, _value_info("action", uint8, [2]))
        onnx_model = _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 13))
        (export_dir / "model.onnx").write_bytes(onnx_model)
        model = InferenceModel(export_dir)

        with pytest.raises(Exception, match="(?i)type"):  # ONNX Runtime's own error, as on main
            model({"x": np.array([300.5, 1.0])})

    @pytest.mark.parametrize("backend", ["onnx", "openvino"])
    def test_rtc_execution_scalars_reach_a_real_session(self, tmp_path: Path, backend: str) -> None:
        export_dir = _make_export_dir(tmp_path, backend=backend)
        _write_toy_model(export_dir, backend)
        model = InferenceModel(export_dir)

        outputs = model({**_state(0.0), **_rtc_sent(weight=5.0)})

        np.testing.assert_allclose(outputs["action"], 5.0)
        assert model.adapter.input_dtypes["state"] == np.float32
        assert model.adapter.input_dtypes["inference_delay"] == np.int64
        assert outputs["delay_out"] == 1
        assert outputs["horizon_out"] == 2  # noqa: PLR2004
