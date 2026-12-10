# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Policy execution nodes for runtime graphs."""

from __future__ import annotations

from abc import abstractmethod
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

import numpy as np

from physicalai.capture import Frame
from physicalai.graph.types import Node
from physicalai.inference.constants import IMAGES, STATE, TASK
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.robot import RobotObservation
from physicalai.runtime.action_sources.observation_history import ObservationHistory
from physicalai.runtime.execution.async_execution import AsyncExecution
from physicalai.runtime.execution.base import check_export_mode
from physicalai.runtime.execution.queue import ActionQueue, ChunkedActionQueue
from physicalai.runtime.execution.rtc import RTCExecution
from physicalai.runtime.execution.rtc_queue import RTCActionQueue
from physicalai.runtime.execution.sync import SyncExecution

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from physicalai.inference import InferenceModel
    from physicalai.runtime.execution.base import Execution

_Execution = TypeVar("_Execution", bound="Execution")


class ExecutionNode(Node, Generic[_Execution]):
    """Turn robot observations and camera frames into actions for the robot.

    Every execution node accepts a ``RobotObservation`` on ``observation`` and
    a ``Frame`` on each configured camera port. A tick emits at most one robot
    action on ``action``. An implementation with no action ready emits nothing.

    The execution strategy schedules inference and fills the node's action
    queue. The caller gives the node exclusive use of the model until
    ``stop()`` returns. When the model declares observation history, the node
    records every tick, including ticks that only emit a buffered action.

    ``set_task()`` and ``reset()`` can be called from outside the graph thread.
    A task change applies to the next prediction and preserves queued actions.
    Reset is applied on the graph thread before the next tick: it clears
    history, discards buffered actions and pending results, and resets the
    model while preserving the task. A tick already in progress may finish.
    Neither method changes device connections or commands the robot directly.
    """

    outputs: ClassVar[Mapping[str, type]] = {"action": np.ndarray}
    _execution: _Execution

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        action_queue: ActionQueue | None = None,
    ) -> None:
        """Bind the model and declare the observation and camera inputs.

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
        self._model = model
        history_spec = getattr(model, "observation_history", None)
        self._history = ObservationHistory(history_spec) if isinstance(history_spec, ObservationHistorySpec) else None
        self._control_lock = Lock()
        self._task = task
        self._reset_requested = False
        self._actions = ChunkedActionQueue() if action_queue is None else action_queue
        self._last_action: np.ndarray | None = None

    def setup(self) -> None:
        """Start a fresh episode before the first tick."""
        with self._control_lock:
            self._reset_requested = False
        self._reset_episode()

    def stop(self) -> None:
        """Stop execution before the caller can close the model."""
        self._execution.stop()

    def set_task(self, task: str | None) -> None:
        """Set the instruction for the next prediction without discarding buffered actions."""
        with self._control_lock:
            self._task = task

    def reset(self) -> None:
        """Request a fresh episode at the start of the next graph tick."""
        with self._control_lock:
            self._reset_requested = True

    def __call__(self, /, observation: RobotObservation, **frames: Frame) -> dict[str, np.ndarray]:
        """Apply any requested reset and run one control tick.

        Returns:
            The next action under ``action``, or an empty mapping if no action is ready.
        """
        with self._control_lock:
            reset_requested = self._reset_requested
            self._reset_requested = False
            task = self._task
        if reset_requested:
            self._reset_episode()
        inputs = self._observation_inputs(observation, frames)
        if task is not None:
            inputs[TASK] = [task]
        action = self._next_action(inputs)
        return {} if action is None else {"action": action}

    def _reset_episode(self) -> None:
        """Clear history and reset the execution mode on the graph thread."""
        try:
            self._execution.reset()
        finally:
            self._actions.reset()
            self._last_action = None
            if self._history is not None:
                self._history.reset()

    @abstractmethod
    def _next_action(self, inputs: dict[str, Any]) -> np.ndarray | None:
        """Request inference as needed and select the action for this tick.

        Returns:
            The next action, or None if none is ready.
        """

    def _observation_inputs(self, observation: RobotObservation, frames: Mapping[str, Frame]) -> dict[str, Any]:
        """Pack the observation and record it if history is enabled.

        Returns:
            Model inputs with a temporal window when required by the export.
        """
        images = {**(observation.images or {}), **frames}
        inputs: dict[str, Any] = {STATE: np.asarray(observation.state, dtype=np.float32)[None, :]}
        if len(images) == 1:
            inputs[IMAGES] = next(iter(images.values())).data[None, ...]
        else:
            inputs.update({f"{IMAGES}.{name}": frame.data[None, ...] for name, frame in images.items()})
        if self._history is not None:
            return self._history.window(inputs, record=True, camera_names=tuple(sorted(images)), stack=False)
        return inputs

    def _hold_or_emit(self, action: np.ndarray | None) -> np.ndarray | None:
        """Remember a new action or repeat the last one during a refill.

        Returns:
            An owned action, or None if the episode has not produced one yet.
        """
        if action is not None:
            self._last_action = action
        return None if self._last_action is None else self._last_action.copy()


class SyncExecutionNode(ExecutionNode[SyncExecution]):
    """Emit one robot action per tick, refilling the buffer inline."""

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        request_threshold: float = 0.5,
    ) -> None:
        """Bind a model exported for synchronous execution.

        Args:
            name: Name of the node within the graph.
            model: Model to run on the control thread.
            camera_names: Names of external camera inputs.
            task: Initial task instruction for inference.
            request_threshold: Fraction of the chunk length below which to
                predict again. Set to zero to drain the entire chunk.

        Raises:
            ValueError: If the threshold is outside [0, 1].
        """
        if not 0 <= request_threshold <= 1:
            msg = "request_threshold must be between 0 and 1"
            raise ValueError(msg)
        super().__init__(name, model, camera_names=camera_names, task=task)
        check_export_mode(model, type(self).__name__, rtc=False)
        self._execution = SyncExecution(request_threshold=request_threshold)

    def setup(self) -> None:
        """Bind the strategy and initialize the episode on the control thread."""
        self._execution.start(self._model, self._actions)
        super().setup()

    def _next_action(self, inputs: dict[str, Any]) -> np.ndarray | None:
        """Emit the next action, refilling the buffer inline when needed.

        Returns:
            The next action, if any.
        """
        if not self._actions.total_pops:
            self._execution.warmup(inputs)
        else:
            self._execution.maybe_request(inputs)
        return self._actions.pop()


class AsyncExecutionNode(ExecutionNode[AsyncExecution]):
    """Refill on a worker when the remaining actions fall below a threshold.

    Align a finished chunk by the actions consumed while inference ran. Once an
    action has been sent, repeat it if the buffer runs dry before a refill arrives.
    """

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        request_threshold: float = 0.5,
    ) -> None:
        """Bind a non-RTC model without starting its worker.

        Args:
            name: Name of the node within the graph.
            model: Model to run on the inference worker.
            camera_names: Names of external camera inputs.
            task: Initial task instruction for inference.
            request_threshold: Fraction of the last chunk's length below which to
                request a refill. Rounded down to whole actions; zero waits for
                an empty buffer.

        Raises:
            ValueError: If the threshold is outside [0, 1].
        """
        if not 0 <= request_threshold <= 1:
            msg = "request_threshold must be between 0 and 1"
            raise ValueError(msg)
        super().__init__(name, model, camera_names=camera_names, task=task)
        check_export_mode(model, type(self).__name__, rtc=False)
        self._execution = AsyncExecution(request_threshold=request_threshold)

    def setup(self) -> None:
        """Start a new episode and initialize the model on the worker."""
        self._execution.start(self._model, self._actions, nonblocking=True)
        super().setup()

    def _next_action(self, inputs: dict[str, Any]) -> np.ndarray | None:
        """Refill the buffer and emit an action without waiting for inference.

        Returns:
            One new action, the last action during a hold, or None before the first result.
        """
        waiting_for_first_action = self._last_action is None and not self._actions.remaining
        self._execution.maybe_request(inputs)
        if waiting_for_first_action:
            return None
        return self._hold_or_emit(self._execution.pop_action())


class RTCExecutionNode(ExecutionNode[RTCExecution]):
    """Run RTC inference on a worker using the unsent tail as guidance."""

    def __init__(
        self,
        name: str,
        model: InferenceModel,
        *,
        rate_hz: float,
        camera_names: Sequence[str] = (),
        task: str | None = None,
        chunk_size: int | None = None,
        horizon: int = 15,
    ) -> None:
        """Bind an RTC export. Set ``rate_hz`` to the action group's tick rate."""
        self._rtc_queue = RTCActionQueue()
        super().__init__(name, model, camera_names=camera_names, task=task, action_queue=self._rtc_queue)
        check_export_mode(model, type(self).__name__, rtc=True)
        self._execution = RTCExecution(chunk_size=chunk_size, execution_horizon=horizon, fps=rate_hz)

    def setup(self) -> None:
        """Start the RTC worker and schedule the initial model reset."""
        self._execution.start(self._model, self._rtc_queue, nonblocking=True)
        super().setup()

    def _next_action(self, inputs: dict[str, Any]) -> np.ndarray | None:
        """Request a refill before advancing the cursor for this tick.

        Returns:
            An RTC action, the last action during a hold, or None before the first result.
        """
        waiting_for_first_action = self._last_action is None and not self._rtc_queue.remaining
        self._execution.maybe_request(inputs)
        if waiting_for_first_action:
            return None
        return self._hold_or_emit(self._rtc_queue.pop())
