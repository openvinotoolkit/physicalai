# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Execution ABC and the worker-death error type."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from physicalai.inference.constants import RTC_INPUTS

if TYPE_CHECKING:
    from physicalai.inference.model import InferenceModel
    from physicalai.runtime._callback_bus import _CallbackBus
    from physicalai.runtime.execution.queue import ActionQueue

logger = logging.getLogger(__name__)

NOT_STARTED = "start() must be called before this method"


class WorkerDiedError(RuntimeError):
    """Raised when the inference worker thread dies unexpectedly."""


class ExecutionModeError(ValueError):
    """``start()`` refused a model exported for another execution mode, before any worker started.

    An export made with real-time chunking (RTC) takes the RTC inputs and runs
    only under ``RTCExecution``. An export without them runs only under
    ``SyncExecution`` or ``AsyncExecution``.
    """


def check_export_mode(model: object, execution: str, *, rtc: bool) -> None:
    """Refuse a model whose export does not match the execution mode, or warn when that is unknown.

    The graph decides, through ``InferenceModel.rtc_inputs``: an export whose
    graph takes any RTC input, under any of its names, is an RTC export. The
    manifest is not used, as it can list RTC inputs the graph does not take. A
    model that cannot tell (a remote model, or an adapter that does not name its
    inputs) gets a warning and starts.

    Args:
        model: The model passed to ``start()``.
        execution: The execution's name for the messages, such as ``"SyncExecution"``.
        rtc: Whether the execution sends the RTC inputs (``RTCExecution``).

    Raises:
        ExecutionModeError: An RTC export under an execution without RTC, or an
            export without RTC inputs under ``RTCExecution``.
    """
    rtc_inputs = getattr(model, "rtc_inputs", None)
    if not isinstance(rtc_inputs, tuple):
        if rtc:
            logger.warning(
                "Could not verify that this model was exported with real-time chunking (RTC): it does not report its"
                " graph inputs (a remote model, or an adapter that does not name them). RTCExecution sends the RTC"
                " inputs; a model exported without RTC may ignore them and run unguided, or reject them."
            )
        else:
            logger.warning(
                "Could not verify that this model was exported without real-time chunking (RTC): it does not report"
                " its graph inputs (a remote model, or an adapter that does not name them). %s does not send the RTC"
                " inputs, so an RTC export runs only if the caller or a hook supplies them. Run an RTC export with"
                " RTCExecution.",
                execution,
            )
        return
    if rtc and not rtc_inputs:
        msg = (
            "This model was exported without real-time chunking (RTC), so RTCExecution cannot run it: its graph"
            f" takes none of the RTC inputs ({', '.join(RTC_INPUTS)}). Export it with RTC enabled, or run it with"
            " SyncExecution or AsyncExecution."
        )
        raise ExecutionModeError(msg)
    if not rtc and rtc_inputs:
        msg = (
            f"This model was exported with real-time chunking (RTC), so {execution} cannot run it: its graph takes"
            f" the RTC inputs ({', '.join(rtc_inputs)}). Run it with RTCExecution, or export it without RTC to use"
            " SyncExecution or AsyncExecution."
        )
        raise ExecutionModeError(msg)
    if rtc and len(rtc_inputs) < len(RTC_INPUTS):
        logger.warning(
            "This model's graph takes only some RTC inputs (%s); RTCExecution drops the others.", ", ".join(rtc_inputs)
        )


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

        Implementations call :func:`check_export_mode` before they start a
        worker, so a model exported for another mode is refused early.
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
