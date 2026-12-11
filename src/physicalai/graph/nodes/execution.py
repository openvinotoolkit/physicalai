# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Policy execution nodes for runtime graphs."""

from __future__ import annotations

from abc import abstractmethod
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from physicalai.capture import Frame
from physicalai.graph.types import Node
from physicalai.inference.constants import IMAGES, STATE, TASK
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.robot import RobotObservation
from physicalai.runtime.action_sources.observation_history import ObservationHistory
from physicalai.runtime.execution.async_execution import AsyncExecution
from physicalai.runtime.execution.queue import ChunkedActionQueue
from physicalai.runtime.execution.rtc import RTCExecution
from physicalai.runtime.execution.rtc_queue import RTCActionQueue
from physicalai.runtime.execution.sync import SyncExecution

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from physicalai.inference import InferenceModel
    from physicalai.runtime.execution.base import Execution
    from physicalai.runtime.execution.queue import ActionQueue


def _model_inputs(
    observation: RobotObservation,
    frames: Mapping[str, Frame],
    history: ObservationHistory | None,
    task: str | None,
) -> dict[str, Any]:
    images = {**(observation.images or {}), **frames}
    inputs: dict[str, Any] = {STATE: np.asarray(observation.state, dtype=np.float32)[None, :]}
    if len(images) == 1:
        inputs[IMAGES] = next(iter(images.values())).data[None, ...]
    else:
        inputs.update({f"{IMAGES}.{name}": frame.data[None, ...] for name, frame in images.items()})
    if history is not None:
        inputs = history.window(inputs, record=True, camera_names=tuple(sorted(images)), stack=False)
    if task is not None:
        inputs[TASK] = [task]
    return inputs


def _reset_episode(
    execution: Execution,
    actions: ActionQueue,
    history: ObservationHistory | None,
    *,
    reset_model: bool,
) -> None:
    # Invalidate pending results before clearing the queue they could fill.
    try:
        execution.reset(reset_model=reset_model)
    finally:
        actions.reset()
        if history is not None:
            history.reset()


class ExecutionNode(Node):
    """Turn robot observations and camera frames into actions for the robot.

    Every execution node accepts a ``RobotObservation`` on ``observation`` and
    a ``Frame`` on each configured camera port. A tick emits at most one robot
    action on ``action``. Each publication owns a fresh array, even if its
    values match the previous action. If no action is ready, the node emits nothing.

    The caller gives the node exclusive use of the model until ``stop()``
    returns. If the model declares observation history, the node records every
    tick, including ticks that only emit a buffered action.

    ``set_task()`` and ``reset()`` can be called from outside the graph thread.
    A task change applies to the next prediction and preserves queued actions.
    Reset is applied on the graph thread before the next tick: it clears
    history, discards buffered actions and pending results, and resets the
    model by default while preserving the task. A tick already in progress may finish.
    Neither method changes device connections or commands the robot directly.
    """

    outputs: ClassVar[Mapping[str, type]] = {"action": np.ndarray}

    def __init__(
        self,
        name: str,
        *,
        camera_names: Sequence[str] = (),
    ) -> None:
        """Declare the observation and camera inputs.

        Raises:
            TypeError: If camera names are passed as a single string.
            ValueError: If a camera name is invalid, duplicated, or reserved.
        """
        if isinstance(camera_names, str):
            msg = "camera_names must be a sequence of names, not a single string"
            raise TypeError(msg)

        ports: dict[str, type] = {"observation": RobotObservation}
        for camera in camera_names:
            if not isinstance(camera, str) or not camera.strip() or camera in ports:
                msg = f"Invalid, duplicate, or reserved camera port name: {camera!r}"
                raise ValueError(msg)
            ports[camera] = Frame

        super().__init__(name, inputs=ports)

    @abstractmethod
    def set_task(self, task: str | None) -> None:
        """Set the instruction for the next prediction without discarding buffered actions."""

    @abstractmethod
    def reset(self, *, reset_model: bool = True) -> None:
        """Request a fresh episode at the next tick or setup, optionally preserving model state."""


class SyncExecutionNode(ExecutionNode):
    """Emit one robot action per tick, refilling the buffer inline."""

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        action_queue: ActionQueue | None = None,
        request_threshold: float = 0.0,
    ) -> None:
        """Configure synchronous execution. Setup checks model compatibility.

        Args:
            name: Name of the node within the graph.
            model: Model to run on the control thread.
            camera_names: Names of external camera inputs.
            task: Initial task instruction for inference.
            action_queue: Queue owned by this node. Defaults to a new chunked queue.
            request_threshold: Fraction of the chunk length below which to
                predict again. The default drains the entire chunk.

        Raises:
            ValueError: If the threshold is outside [0, 1].
        """
        if not 0 <= request_threshold <= 1:
            msg = "request_threshold must be between 0 and 1"
            raise ValueError(msg)
        super().__init__(name, camera_names=camera_names)
        self._model = model
        self._execution = SyncExecution(request_threshold=request_threshold)
        self._actions = ChunkedActionQueue() if action_queue is None else action_queue
        history_spec = getattr(model, "observation_history", None)
        self._history = ObservationHistory(history_spec) if isinstance(history_spec, ObservationHistorySpec) else None
        self._control_lock = Lock()
        self._task = task
        self._reset_requested: bool | None = None

    def setup(self) -> None:
        """Bind the strategy and initialize the episode on the control thread."""
        self._execution.start(self._model, self._actions)
        with self._control_lock:
            reset_model = self._reset_requested is not False
            self._reset_requested = None
        _reset_episode(self._execution, self._actions, self._history, reset_model=reset_model)

    def stop(self) -> None:
        """Stop execution before the caller can close the model."""
        self._execution.stop()

    def set_task(self, task: str | None) -> None:
        """Set the instruction for the next prediction without discarding buffered actions."""
        with self._control_lock:
            self._task = task

    def reset(self, *, reset_model: bool = True) -> None:
        """Request a fresh episode at the next tick or setup, optionally preserving model state."""
        with self._control_lock:
            self._reset_requested = reset_model

    def __call__(self, /, observation: RobotObservation, **frames: Frame) -> dict[str, np.ndarray]:
        """Apply any requested reset and run one control tick.

        Returns:
            The next action under ``action``, or an empty mapping if no action is ready.
        """
        with self._control_lock:
            reset_model = self._reset_requested
            self._reset_requested = None
            task = self._task
        if reset_model is not None:
            _reset_episode(self._execution, self._actions, self._history, reset_model=reset_model)
        inputs = _model_inputs(observation, frames, self._history, task)
        if not self._actions.total_pops:
            self._execution.warmup(inputs)
        else:
            self._execution.maybe_request(inputs)
        action = self._actions.pop()
        # A supplied queue can reuse its buffers across pops.
        return {} if action is None else {"action": action.copy()}


class AsyncExecutionNode(ExecutionNode):
    """Refill the action queue on a worker and hold the last action on underrun."""

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        action_queue: ActionQueue | None = None,
        request_threshold: float = 0.5,
    ) -> None:
        """Configure background inference without starting its worker.

        Args:
            name: Name of the node within the graph.
            model: Model to run on the inference worker.
            camera_names: Names of external camera inputs.
            task: Initial task instruction for inference.
            action_queue: Queue owned by this node. Defaults to a new chunked queue.
            request_threshold: Fraction of the chunk length below which to request a refill.

        Raises:
            ValueError: If the threshold is outside [0, 1].
        """
        if not 0 <= request_threshold <= 1:
            msg = "request_threshold must be between 0 and 1"
            raise ValueError(msg)
        super().__init__(name, camera_names=camera_names)
        self._model = model
        self._execution = AsyncExecution(request_threshold=request_threshold)
        self._actions = ChunkedActionQueue() if action_queue is None else action_queue
        history_spec = getattr(model, "observation_history", None)
        self._history = ObservationHistory(history_spec) if isinstance(history_spec, ObservationHistorySpec) else None
        self._control_lock = Lock()
        self._task = task
        self._reset_requested: bool | None = None
        self._last_action: np.ndarray | None = None

    def setup(self) -> None:
        """Start the worker and initialize a fresh episode."""
        self._execution.start(self._model, self._actions, nonblocking=True)
        with self._control_lock:
            reset_model = self._reset_requested is not False
            self._reset_requested = None
        self._last_action = None
        try:
            _reset_episode(self._execution, self._actions, self._history, reset_model=reset_model)
        except BaseException:
            self._execution.stop()
            raise

    def stop(self) -> None:
        """Join the inference worker before returning control of the model."""
        self._execution.stop()

    def set_task(self, task: str | None) -> None:
        """Set the instruction for the next prediction without discarding buffered actions."""
        with self._control_lock:
            self._task = task

    def reset(self, *, reset_model: bool = True) -> None:
        """Request a fresh episode at the next tick or setup, optionally preserving model state."""
        with self._control_lock:
            self._reset_requested = reset_model

    def __call__(self, /, observation: RobotObservation, **frames: Frame) -> dict[str, np.ndarray]:
        """Request inference and read an action without waiting for the worker.

        Returns:
            A new or held action, or an empty mapping before the first result.
        """
        with self._control_lock:
            reset_model = self._reset_requested
            self._reset_requested = None
            task = self._task
        if reset_model is not None:
            self._last_action = None
            _reset_episode(self._execution, self._actions, self._history, reset_model=reset_model)
        inputs = _model_inputs(observation, frames, self._history, task)

        # A first request tick is neither a pop nor an underrun, even if inference finishes immediately.
        waiting_for_first_action = self._last_action is None and not self._actions.remaining
        self._execution.maybe_request(inputs)
        if waiting_for_first_action:
            return {}
        action = self._execution.pop_action()
        if action is not None:
            self._last_action = action
        return {} if self._last_action is None else {"action": self._last_action.copy()}


class RTCExecutionNode(ExecutionNode):
    """Run real-time chunking on a worker using the unsent tail as guidance."""

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        rate_hz: float,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        action_queue: RTCActionQueue | None = None,
        chunk_size: int | None = None,
        horizon: int = 15,
    ) -> None:
        """Configure RTC inference without starting its worker.

        Args:
            name: Name of the node within the graph.
            model: RTC export to run on the inference worker.
            rate_hz: Policy group's tick rate, used to convert latency into action steps.
            camera_names: Names of external camera inputs.
            task: Initial task instruction for inference.
            action_queue: Dual-track queue owned by this node. Defaults to a new RTC queue.
            chunk_size: Override the export's action chunk length.
            horizon: Number of fresh actions before replanning, at most half the chunk length.
        """
        super().__init__(name, camera_names=camera_names)
        self._model = model
        self._execution = RTCExecution(chunk_size=chunk_size, execution_horizon=horizon, fps=rate_hz)
        self._actions = RTCActionQueue() if action_queue is None else action_queue
        history_spec = getattr(model, "observation_history", None)
        self._history = ObservationHistory(history_spec) if isinstance(history_spec, ObservationHistorySpec) else None
        self._control_lock = Lock()
        self._task = task
        self._reset_requested: bool | None = None
        self._last_action: np.ndarray | None = None

    def setup(self) -> None:
        """Start the RTC worker and initialize a fresh episode."""
        self._execution.start(self._model, self._actions, nonblocking=True)
        with self._control_lock:
            reset_model = self._reset_requested is not False
            self._reset_requested = None
        self._last_action = None
        try:
            _reset_episode(self._execution, self._actions, self._history, reset_model=reset_model)
        except BaseException:
            self._execution.stop()
            raise

    def stop(self) -> None:
        """Join the RTC worker before returning control of the model."""
        self._execution.stop()

    def set_task(self, task: str | None) -> None:
        """Set the instruction for the next prediction without discarding buffered actions."""
        with self._control_lock:
            self._task = task

    def reset(self, *, reset_model: bool = True) -> None:
        """Request a fresh episode at the next tick or setup, optionally preserving model state."""
        with self._control_lock:
            self._reset_requested = reset_model

    def __call__(self, /, observation: RobotObservation, **frames: Frame) -> dict[str, np.ndarray]:
        """Request an RTC refill before advancing the cursor for this tick.

        Returns:
            A new or held action, or an empty mapping before the first result.
        """
        with self._control_lock:
            reset_model = self._reset_requested
            self._reset_requested = None
            task = self._task
        if reset_model is not None:
            self._last_action = None
            _reset_episode(self._execution, self._actions, self._history, reset_model=reset_model)
        inputs = _model_inputs(observation, frames, self._history, task)

        waiting_for_first_action = self._last_action is None and not self._actions.remaining
        self._execution.maybe_request(inputs)
        if waiting_for_first_action:
            return {}
        action = self._actions.pop()
        if action is not None:
            self._last_action = action
        return {} if self._last_action is None else {"action": self._last_action.copy()}
