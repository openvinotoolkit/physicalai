# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Execution ABC and the worker-death error type."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from physicalai.inference.constants import RTC_INPUTS

if TYPE_CHECKING:
    from physicalai.inference.model import InferenceModel
    from physicalai.runtime._callback_bus import _CallbackBus
    from physicalai.runtime.execution.queue import ActionQueue

logger = logging.getLogger(__name__)

NOT_STARTED = "start() must be called before this method"
_CHUNK_RANK = 2


def predict_owned_chunk(model: InferenceModel, inputs: dict[str, Any]) -> np.ndarray:
    """Predict and detach a chunk before buffering it for later ticks.

    Returns:
        A nonempty two-dimensional action chunk owned by the caller.

    Raises:
        ValueError: If the output is not a nonempty (steps, action_dim) array.
    """
    chunk = model.predict_action_chunk(inputs)
    if not isinstance(chunk, np.ndarray) or chunk.ndim != _CHUNK_RANK or not chunk.size:
        msg = "Expected a nonempty (steps, action_dim) chunk"
        raise ValueError(msg)
    return chunk.copy()


class WorkerDiedError(RuntimeError):
    """Raised when the inference worker thread dies unexpectedly."""


class ExecutionModeError(ValueError):
    """``start()`` refused a model exported for another execution mode, before any worker started.

    An export made with real-time chunking (RTC) takes the RTC inputs and runs
    only under ``RTCExecution``. An export without them runs only under
    ``SyncExecution`` or ``AsyncExecution``.
    """

    source: object | None = None
    """The action source whose ``connect()`` was refused, set by ``PolicySource``; ``None`` otherwise."""


def check_export_mode(model: object, execution: str, *, rtc: bool) -> None:
    """Refuse a model whose export does not match the execution mode, or warn when that is unknown.

    The manifest's ``input_features`` decide: Studio lists the RTC inputs there
    exactly when it traces them into the graph, so an export that lists them is
    an RTC export. One that lists only some of them is refused in every mode,
    and so is one whose graph takes other RTC inputs than it lists, when the
    adapter reports the graph's ``input_names``. A model without input features
    (an older export or a remote model) gets a warning and starts.

    Args:
        model: The model passed to ``start()``.
        execution: The execution's name for the messages, such as ``"SyncExecution"``.
        rtc: Whether the execution sends the RTC inputs (``RTCExecution``).

    Raises:
        ExecutionModeError: An RTC export under an execution without RTC, an
            export without RTC inputs under ``RTCExecution``, an export that
            lists only some of the RTC inputs, or one whose graph does not take
            the RTC inputs its manifest lists.
    """
    features = getattr(model, "input_features", None)
    if not isinstance(features, list) or not features:
        if rtc:
            logger.warning(
                "Could not verify that this model was exported with real-time chunking (RTC): its manifest lists no"
                " input features (an older export, or a remote model). RTCExecution sends the RTC inputs; a model"
                " exported without RTC may ignore them and run unguided, or reject them."
            )
        else:
            logger.warning(
                "Could not verify that this model was exported without real-time chunking (RTC): its manifest lists"
                " no input features (an older export, or a remote model). %s does not send the RTC inputs, so an RTC"
                " export runs only if the caller or a hook supplies them. Run an RTC export with RTCExecution.",
                execution,
            )
        return
    names = {feature.name for feature in features}
    rtc_inputs = [name for name in RTC_INPUTS if name in names]
    graph = getattr(getattr(model, "adapter", None), "input_names", None)
    if isinstance(graph, list | tuple) and graph:  # empty or unknown (remote, torch): the manifest decides
        graph_rtc_inputs = [name for name in RTC_INPUTS if name in graph]
        if graph_rtc_inputs != rtc_inputs:
            msg = (
                f"This model's export is broken, so {execution} cannot run it: its manifest lists"
                f" {_rtc_listing(rtc_inputs)} in its input features, but its graph takes"
                f" {_rtc_listing(graph_rtc_inputs)}. Export the model again."
            )
            raise ExecutionModeError(msg)
    if rtc_inputs and len(rtc_inputs) < len(RTC_INPUTS):
        msg = (
            f"This model's manifest lists only some of the real-time chunking (RTC) inputs ({', '.join(rtc_inputs)})"
            f" in its input features, so {execution} cannot run it: an RTC export lists all of"
            f" {', '.join(RTC_INPUTS)}, and an export without RTC lists none. Export the model again."
        )
        raise ExecutionModeError(msg)
    if rtc and not rtc_inputs:
        msg = (
            "This model was exported without real-time chunking (RTC), so RTCExecution cannot run it: its manifest"
            f" lists none of the RTC inputs ({', '.join(RTC_INPUTS)}). Export it with RTC enabled, or run it with"
            " SyncExecution or AsyncExecution."
        )
        raise ExecutionModeError(msg)
    if not rtc and rtc_inputs:
        msg = (
            f"This model was exported with real-time chunking (RTC), so {execution} cannot run it: its manifest lists"
            f" the RTC inputs ({', '.join(rtc_inputs)}). Run it with RTCExecution, or export it without RTC to use"
            " SyncExecution or AsyncExecution."
        )
        raise ExecutionModeError(msg)


def _rtc_listing(names: list[str]) -> str:
    return f"the RTC inputs {', '.join(names)}" if names else "none of the RTC inputs"


class Execution(ABC):
    """Decides when and where inference runs. Pushes results into ActionQueue."""

    _bus: _CallbackBus | None
    _session_id: str

    def set_bus(self, bus: _CallbackBus, session_id: str) -> None:
        """Inject callback bus and session ID before the control loop starts."""
        self._bus = bus
        self._session_id = session_id

    @abstractmethod
    def start(self, model: InferenceModel, action_queue: ActionQueue) -> None:
        """Bind to model and queue. Called once before the loop.

        Implementations call :func:`check_export_mode` first, before they read
        or change any state: a refused start() raises before changing anything,
        so the execution stays exactly as it was.
        """
        ...

    @abstractmethod
    def maybe_request(self, observation: dict[str, Any]) -> None:
        """Check if new inference is needed given the (already-read) observation. If so, run or schedule it."""
        ...

    @abstractmethod
    def warmup(self, sample_observation: dict[str, Any]) -> None:
        """Run one inference to discover chunk_size and seed the queue."""
        ...

    def reset(self, *, reset_model: bool = True) -> None:
        """Invalidate pending work before an action-source episode reset.

        Execution strategies must override this method because only they can
        ensure work from before the reset cannot reach the action queue or
        mutate model state afterward.

        Args:
            reset_model: Whether to reset state held by the inference model.

        Raises:
            NotImplementedError: Always; subclasses must implement episode reset.
        """
        msg = f"{type(self).__name__} does not support episode reset"
        raise NotImplementedError(msg)

    @abstractmethod
    def stop(self) -> None:
        """Stop scheduling."""
        ...

    @property
    @abstractmethod
    def chunk_size(self) -> int:
        """Discovered after warmup()."""
        ...
