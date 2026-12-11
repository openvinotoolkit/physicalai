# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Real-Time Chunking (RTC) execution strategy.

Runs inference in a background daemon thread, injecting RTC-specific
inputs (prev_chunk_left_over, inference_delay, etc.) and
managing a dual-track action queue for continuous robot control.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from physicalai.config import export_config
from physicalai.inference.constants import (
    ACTION,
    PREV_CHUNK_LEFT_OVER,
    RTC_EXECUTION_HORIZON,
    RTC_INFERENCE_DELAY,
    RTC_MAX_GUIDANCE_WEIGHT,
    STATE,
)
from physicalai.runtime.events import InferenceEvent
from physicalai.runtime.execution.base import Execution, WorkerDiedError, check_export_mode

if TYPE_CHECKING:
    from physicalai.inference.callbacks.rtc_latency import RTCLatencyTracker
    from physicalai.inference.model import InferenceModel
    from physicalai.runtime._callback_bus import _CallbackBus
    from physicalai.runtime.execution.rtc_queue import RTCActionQueue

logger = logging.getLogger(__name__)

_NOT_STARTED = "start() must be called before this method"
_IDLE_SLEEP_S: float = 0.005
_ERROR_RETRY_DELAY_S: float = 0.5
_MAX_CONSECUTIVE_ERRORS: int = 10
_JOIN_TIMEOUT_S: float = 5.0
_STRAGGLER_GRACE_S: float = 2.0
_WARMUP_TIMEOUT_S: float = 120.0
_LATENCY_WINDOW_SIZE = 100
# RTC inpainting needs at least as many guided actions as fresh ones, so the
# execution horizon may cover at most half of a chunk.
_MAX_HORIZON_DIVISOR: int = 2
_CHUNK_RANK = 2


@dataclass
class _WarmupSignal:
    """Completion state for one blocking warmup request."""

    event: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


@dataclass(frozen=True)
class _RTCRequest:
    observation: dict[str, Any]
    incarnation: int
    cursor: int
    published_at: float
    signal: _WarmupSignal | None = None


@export_config(class_path="physicalai.runtime.RTCExecution")
class RTCExecution(Execution):
    """Async RTC execution strategy with background inference thread.

    The background thread continuously predicts action chunks and
    merges them into an :class:`RTCActionQueue`. The main thread pops
    one action per tick — never blocking on inference.

    Tuning (defaults validated on π0.5 at 30 fps):

    * ``execution_horizon`` (15) — fresh actions used per chunk before
      re-planning. Raise for smoother, more open-loop motion; lower for
      more reactive motion at the cost of more inferences per second.
    * ``max_guidance_weight`` (5) — how tightly each new chunk is pulled
      toward the previous chunk's tail. Lower it if you see jitter or
      oscillation between chunks; raise it if chunk seams look
      discontinuous.

    RTC-specific inputs injected before each inference call:
    - ``prev_chunk_left_over``: unconsumed tail (shape: 1 x chunk x action_dim)
    - ``inference_delay``: integer derived from measured latency
    - ``max_guidance_weight``: classifier-free guidance weight
    - ``execution_horizon``: number of fresh actions per chunk

    Args:
        chunk_size: Number of actions per model output chunk. If None, is
            automatically inferred from the model's manifest or model metadata.
        execution_horizon: Number of fresh actions to execute from each
            chunk before re-inferring (default 15). Larger = smoother
            and more open-loop (re-plans less often); smaller = more
            reactive (re-plans more often, more model calls per second).
        fps: Robot control frequency in Hz.
        max_guidance_weight: Strength of the RTC inpainting guidance
            (paper's β, default 5). Higher pulls each new chunk more
            tightly toward the previous chunk's tail (smoother seams)
            but can oscillate if pushed too high with few denoising
            steps; lower it if you see jitter between chunks.
        queue_threshold: Re-infer when queue drops below this level. If None,
            is dynamically computed as ``execution_horizon + latency_delay_actions``
            derived from worst-case inference latency and robot control rate (fps).
            Explicit values are kept as configured; the worker warns if the
            threshold is below the steady-state delay plus two ticks.
        latency_tracker: Optional model-latency metrics callback to reset during warmup.
            RTC always measures delay from observation publication to queue merge.
        warmup_inferences: Number of initial inferences treated as warmup.
            Their latency seeds the delay without entering the steady-state window.

    Raises:
        ValueError: If a tuning value is outside its allowed range. Values that
            depend on the resolved chunk size are checked in :meth:`start`.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        execution_horizon: int = 15,
        fps: float = 30.0,
        max_guidance_weight: float = 5.0,
        queue_threshold: int | None = None,
        latency_tracker: RTCLatencyTracker | None = None,
        warmup_inferences: int = 2,
    ) -> None:
        """Configure RTC timing, guidance, and warmup."""
        self._chunk_size_param = chunk_size
        self._execution_horizon = execution_horizon
        self._fps = fps
        self._max_guidance_weight = max_guidance_weight
        self._queue_threshold_param = queue_threshold
        self._latency_tracker = latency_tracker
        self._warmup_inferences = max(1, warmup_inferences)

        self._rtc_queue: RTCActionQueue | None = None
        self._model: InferenceModel | None = None

        # Discovered/inferred state
        self._chunk_size: int = 50
        self._chunk_size_discovered: int = 0

        # Thread state
        self._obs_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._obs_slot: _RTCRequest | None = None
        self._nonblocking = False
        self._reset_pending = False
        self._guidance_width: int | None = None
        self._delay_ticks = 0  # Published by the worker under _obs_lock.
        self._delay_clamp_warned = False
        self._warmup_signal: _WarmupSignal | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._death_cause: BaseException | None = None
        self._inference_count: int = 0
        # Incarnation counter bumped by start()/reset(). Each observation handed
        # to the worker carries the current value; if reset() lands while
        # inference is in flight, the worker's incarnation no longer matches
        # and the result is discarded instead of reaching the queue.
        self._incarnation: int = 0
        # Separate from _inference_count, which restarts each run. This gate
        # prevents RTC's own cold-start discard from re-arming. A caller may
        # still reset the model's latency callback at an incarnation boundary.
        self._lifetime_inferences: int = 0
        self._bus: _CallbackBus | None = None
        self._session_id: str = ""

        self._validate_tuning()

    def _validate_tuning(self) -> None:
        """Check the model-independent RTC tuning values.

        Raises:
            ValueError: If a tuning value is outside its allowed range.
        """
        if self._execution_horizon <= 0:
            msg = f"RTC execution_horizon must be positive, got {self._execution_horizon}."
            raise ValueError(msg)
        if self._max_guidance_weight < 0:
            msg = f"RTC max_guidance_weight must be non-negative, got {self._max_guidance_weight}."
            raise ValueError(msg)
        if not math.isfinite(self._fps) or self._fps <= 0:
            msg = f"RTC fps must be positive and finite, got {self._fps}."
            raise ValueError(msg)
        if self._chunk_size_param is not None and self._chunk_size_param <= 0:
            msg = f"RTC chunk_size must be positive, got {self._chunk_size_param}."
            raise ValueError(msg)
        if self._queue_threshold_param is not None and self._queue_threshold_param < 0:
            msg = f"RTC queue_threshold must be non-negative, got {self._queue_threshold_param}."
            raise ValueError(msg)

    def _validate_chunk_size(self) -> None:
        """Check the resolved chunk size against the execution horizon.

        Raises:
            ValueError: If the chunk size is not positive, or does not leave
                room for both the execution horizon and the guided remainder.
        """
        if self._chunk_size <= 0:
            msg = f"RTC chunk_size must be positive, got {self._chunk_size}."
            raise ValueError(msg)
        max_horizon = self._chunk_size // _MAX_HORIZON_DIVISOR
        if self._execution_horizon > max_horizon:
            msg = (
                "RTC execution_horizon is restricted to at most half the chunk size: "
                f"{self._execution_horizon} > {max_horizon} (chunk_size={self._chunk_size})."
            )
            raise ValueError(msg)

    @property
    def chunk_size(self) -> int:
        """Discovered chunk size (from warmup or config)."""
        return self._chunk_size_discovered or self._chunk_size

    @property
    def queue_threshold(self) -> int:
        """Threshold below which a new chunk inference is requested.

        If not explicitly passed during initialization, is dynamically computed
        as ``execution_horizon + latency_delay_actions``, where
        ``latency_delay_actions`` is derived from the measured worst-case
        inference latency and robot control rate of the loop.
        """
        with self._obs_lock:
            return self._queue_threshold_locked()

    def _queue_threshold_locked(self) -> int:
        if self._queue_threshold_param is not None:
            return self._queue_threshold_param
        return self._execution_horizon + self._delay_ticks

    @property
    def inference_count(self) -> int:
        """Number of completed inference calls."""
        return self._inference_count

    def start(self, model: InferenceModel, action_queue: RTCActionQueue, *, nonblocking: bool = False) -> None:  # type: ignore[override]
        """Bind model and queue, spawn background thread.

        Args:
            model: The inference model.
            action_queue: The RTC dual-track action queue.
            nonblocking: Schedule model resets on the worker and join it fully
                at stop. Use ``maybe_request`` to start inference without warmup.

        Raises:
            RuntimeError: If the previous worker is still inside the model after
                a short grace period. Running anyway would put two threads
                through one ``InferenceModel``, which is not synchronised.
            ExecutionModeError: If the model's manifest lists none or only some
                of the RTC inputs, or its graph takes other RTC inputs than its
                manifest lists. A refused start() raises before changing
                anything, so the execution stays exactly as it was.
            ValueError: If the resolved chunk size does not admit the configured
                execution horizon.
        """  # noqa: DOC502 — Export checks and worker startup can raise these errors.
        # An export without RTC inputs would drop them and run every chunk unguided.
        check_export_mode(model, type(self).__name__, rtc=True)

        # Wake direct warmup callers before waiting on or refusing an active
        # worker. Otherwise they can remain blocked until the 120 s timeout.
        with self._obs_lock:
            self._incarnation += 1
            self._obs_slot = None
            self._cancel_warmup_locked("RTCExecution warmup cancelled by restart")

        # Before model/queue bindings are changed, refuse to run two workers
        # through the same unsynchronised model.
        self._await_previous_worker()

        self._model = model
        self._rtc_queue = action_queue
        self._nonblocking = nonblocking

        # Infer chunk_size
        features = getattr(model, "input_features", None)
        guidance_shape = (
            next(
                (getattr(feature, "shape", None) for feature in features if feature.name == PREV_CHUNK_LEFT_OVER), None
            )
            if nonblocking and isinstance(features, list)
            else None
        )
        self._guidance_width = None
        if guidance_shape is not None:
            if len(guidance_shape) != _CHUNK_RANK or min(guidance_shape) <= 0:
                msg = "RTC guidance input must have shape (chunk_size, action_dim)"
                raise ValueError(msg)
            if self._chunk_size_param is not None and self._chunk_size_param != guidance_shape[0]:
                msg = "RTC chunk size does not match the model's guidance input"
                raise ValueError(msg)
            self._guidance_width = guidance_shape[1]
        if self._chunk_size_param is not None:
            self._chunk_size = self._chunk_size_param
        elif guidance_shape is not None:
            self._chunk_size = guidance_shape[0]
        else:
            rtc_config = (model.manifest.model_extra or {}).get("rtc", {}) if hasattr(model, "manifest") else {}
            if isinstance(rtc_config, dict) and "chunk_size" in rtc_config:
                self._chunk_size = int(rtc_config["chunk_size"])
            elif model.chunk_size > 1:
                self._chunk_size = model.chunk_size
            else:
                self._chunk_size = 50  # fallback default to Pi05 chunk size

        self._validate_chunk_size()

        # Fresh events rather than clearing the shared ones: a worker that
        # outlived stop() keeps its own set stop event, so it cannot be revived
        # by this start(), and its in-flight chunk is discarded.
        self._stop_event = threading.Event()
        self._inference_count = 0
        self._delay_clamp_warned = False
        # A death from the previous run must not fail this one, and a stale
        # observation must not be inferred on as if it were current.
        self._death_cause = None
        with self._obs_lock:
            self._obs_slot = None
            self._reset_pending = False
            if nonblocking:
                self._delay_ticks = 0
        self._thread = threading.Thread(
            target=self._rtc_loop,
            args=(self._stop_event,),
            name="rtc-inference",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "RTCExecution started (fps=%.1f, chunk=%d, horizon=%d, threshold=%d)",
            self._fps,
            self._chunk_size,
            self._execution_horizon,
            self.queue_threshold,
        )

    def warmup(self, sample_observation: dict[str, Any]) -> None:
        """Run one inference to seed the queue and discover chunk size.

        Blocks until the first chunk is produced by the background
        thread (or timeout).

        Raises:
            RuntimeError: If start() was not called, another warmup is in
                progress, the warmup times out, or it is cancelled by reset(),
                stop(), a restart, a failed inference, or a refill that replaces the queue.
            WorkerDiedError: If the RTC thread died before or during warmup.
        """
        queue = self._rtc_queue
        if self._model is None or queue is None:
            raise RuntimeError(_NOT_STARTED)

        signal = _WarmupSignal()
        with self._obs_lock:
            if self._death_cause is not None:
                msg = f"RTC thread died before warmup: {self._death_cause}"
                raise WorkerDiedError(msg) from self._death_cause
            if self._warmup_signal is not None:
                msg = "RTCExecution warmup is already in progress"
                raise RuntimeError(msg)
            self._warmup_signal = signal
            self._obs_slot = _RTCRequest(
                deepcopy(sample_observation), self._incarnation, queue.get_action_index(), time.perf_counter(), signal
            )

        # Wait for the first chunk with a generous timeout
        timed_out = False
        if not signal.event.wait(timeout=_WARMUP_TIMEOUT_S):
            with self._obs_lock:
                # The worker completes the signal under this lock, so it may have
                # accepted the chunk between the wait and here. Only a signal that
                # is still unset is a timeout.
                timed_out = not signal.event.is_set()
                if timed_out:
                    if self._warmup_signal is signal:
                        self._warmup_signal = None
                    # The abandoned request may still be in the model. Its chunk
                    # must not seed the queue after warmup has reported failure.
                    self._incarnation += 1
                    self._obs_slot = None
        if timed_out:
            if self._death_cause is not None:
                msg = f"RTC thread died during warmup: {self._death_cause}"
                raise WorkerDiedError(msg) from self._death_cause
            msg = "RTCExecution warmup timed out waiting for first chunk"
            raise RuntimeError(msg)

        with self._obs_lock:
            if self._warmup_signal is signal:
                self._warmup_signal = None
            error = signal.error
        if error is not None:
            raise error

        self._chunk_size_discovered = self._chunk_size
        logger.info("RTCExecution warmup complete — chunk_size=%d", self._chunk_size_discovered)

    def maybe_request(self, observation: dict[str, Any]) -> None:
        """Publish the observation for the background thread if the queue is low.

        Raises:
            WorkerDiedError: If the inference thread has died.
        """
        if self._thread is not None and not self._thread.is_alive() and self._death_cause is not None:
            msg = f"RTC inference thread died: {self._death_cause}"
            raise WorkerDiedError(msg) from self._death_cause

        if self._rtc_queue is None:
            return
        if not self._rtc_queue.below_threshold(self.queue_threshold):
            return

        with self._obs_lock:
            if not self._rtc_queue.below_threshold(self._queue_threshold_locked()):
                return
            snapshot = (
                deepcopy(observation)
                if self._nonblocking
                else {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in observation.items()}
            )
            # Anchor the refill before the control loop pops this tick's action.
            self._obs_slot = _RTCRequest(
                snapshot, self._incarnation, self._rtc_queue.get_action_index(), time.perf_counter()
            )

    def reset(self, *, reset_model: bool = True) -> None:
        """Invalidate pending RTC work and optionally wait for active inference.

        With ``reset_model=True``, waits for inference already inside the model
        unless nonblocking mode schedules the reset on the inference worker.

        Raises:
            RuntimeError: If :meth:`start` has not been called.
        """
        if self._model is None:
            raise RuntimeError(_NOT_STARTED)
        with self._obs_lock:
            self._incarnation += 1
            self._obs_slot = None
            self._cancel_warmup_locked("RTCExecution warmup cancelled by reset")
            if self._nonblocking:
                self._delay_ticks = 0
                if reset_model:
                    self._reset_pending = True
        if reset_model and not self._nonblocking:
            with self._model_lock:
                self._model.reset()

    def stop(self) -> None:
        """Signal the worker and join it, with a timeout in the default mode.

        Best-effort by nature: a worker inside a blocking inference cannot be
        preempted. It is left to finish and discard its chunk, so this never
        raises — teardown must not fail. A worker that outlives the join keeps
        its reference here so the next :meth:`start` can refuse to run
        alongside it.
        """
        with self._obs_lock:
            self._incarnation += 1
            self._obs_slot = None
            self._cancel_warmup_locked("RTCExecution warmup cancelled because execution stopped")
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=None if self._nonblocking else _JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                logger.warning(
                    "RTC worker did not exit within %.1fs — still inside the model. "
                    "It will discard its chunk and exit on its own.",
                    _JOIN_TIMEOUT_S,
                )
            else:
                self._thread = None
            logger.info("RTCExecution stopped (%d inferences)", self._inference_count)

    def _await_previous_worker(self) -> None:
        """Wait briefly for a worker that outlived ``stop()``, then refuse.

        ``InferenceModel`` is not synchronised, so letting a new run start while
        a straggler is still inside the model would put two threads through one
        model instance. Failing loudly here beats corrupting both.

        Raises:
            RuntimeError: If the straggler is still running after the grace period.
        """
        previous = self._thread
        if previous is None or not previous.is_alive():
            return

        logger.warning(
            "Previous RTC worker is still running — waiting up to %.1fs for it to exit.",
            _STRAGGLER_GRACE_S,
        )
        previous.join(timeout=_STRAGGLER_GRACE_S)
        if previous.is_alive():
            msg = (
                "Previous RTC worker is still inside the model after "
                f"{_JOIN_TIMEOUT_S + _STRAGGLER_GRACE_S:.1f}s. Refusing to start a second "
                "worker: InferenceModel is not safe for concurrent use. Wait for the "
                "inference to finish, or build a new execution with its own model."
            )
            raise RuntimeError(msg)

    def _rtc_loop(self, stop_event: threading.Event) -> None:
        """Run the worker loop for one run and record why it stopped early.

        Nothing propagates out of this thread. An error anywhere in the loop,
        not only inside the model, is kept in ``_death_cause`` so the control
        thread sees it as ``WorkerDiedError`` on the next ``maybe_request()``.
        A warmup that is waiting fails with it at once instead of waiting for
        the warmup timeout.
        """
        try:
            self._infer_until_stopped(stop_event)
        except Exception as e:
            if stop_event.is_set():
                # This run has already ended, so its error must not fail a later one.
                logger.exception("RTC worker failed after its run ended")
                return
            logger.exception("RTC inference thread died")
            with self._obs_lock:
                # Set under the lock so warmup() either sees the death or has
                # already registered the signal woken below.
                self._death_cause = e
                signal = self._warmup_signal
                if signal is not None and not signal.event.is_set():
                    error = WorkerDiedError(f"RTC thread died during warmup: {e}")
                    error.__cause__ = e
                    signal.error = error
                    signal.event.set()

    def _infer_until_stopped(self, stop_event: threading.Event) -> None:  # noqa: PLR0915
        """Infer chunks and merge them into the queue until *stop_event* is set.

        Takes its own events rather than reading ``self``, so a worker that
        outlives ``stop()`` keeps observing its own set stop event even after a
        later ``start()`` has installed fresh ones. Keep request handling and
        result delivery in order so cancellation points are visible.

        Raises:
            RuntimeError: If the model or queue is not bound.
        """
        if self._model is None or self._rtc_queue is None:
            raise RuntimeError(_NOT_STARTED)
        consecutive_errors = 0
        latency_window: deque[float] = deque(maxlen=_LATENCY_WINDOW_SIZE)
        latency_incarnation = None
        threshold_warned = False

        while not stop_event.is_set():
            # Snapshot observation and consume the slot so a stale sample
            # (e.g. the warmup observation) is never reused for a later refill.
            with self._obs_lock:
                request = self._obs_slot
                self._obs_slot = None
                delay_ticks = self._delay_ticks
                reset_pending = self._reset_pending
                self._reset_pending = False
            if reset_pending:
                with self._model_lock:
                    self._model.reset()
            if request is None:
                time.sleep(_IDLE_SLEEP_S)
                continue
            if request.incarnation != latency_incarnation:
                latency_window.clear()
                latency_incarnation = request.incarnation
            tail = self._rtc_queue.get_left_over(from_index=request.cursor)
            inputs = self._inject_rtc_inputs(deepcopy(request.observation), tail, delay_ticks)

            # Run inference (callbacks fire inside model.__call__)
            try:
                t0 = time.perf_counter()
                with self._model_lock:
                    with self._obs_lock:
                        if request.incarnation != self._incarnation:
                            self._cancel_signal_locked(request.signal, "RTCExecution warmup cancelled by reset")
                            continue
                    outputs = self._model(inputs)
                    elapsed = time.perf_counter() - t0
                consecutive_errors = 0
            except Exception:
                with self._obs_lock:
                    self._cancel_signal_locked(request.signal, "RTCExecution warmup inference failed")
                consecutive_errors += 1
                logger.exception(
                    "RTC inference error (%d/%d)",
                    consecutive_errors,
                    _MAX_CONSECUTIVE_ERRORS,
                )
                if consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
                    self._death_cause = RuntimeError("Too many consecutive RTC errors")
                    logger.exception("RTC thread shutting down after %d consecutive errors", consecutive_errors)
                    return
                time.sleep(_ERROR_RETRY_DELAY_S)
                continue

            if stop_event.is_set():
                # This run ended while the inference was in flight. The chunk
                # describes an observation from a finished session, so it must
                # not reach a later run's queue.
                with self._obs_lock:
                    self._cancel_signal_locked(
                        request.signal, "RTCExecution warmup cancelled because execution stopped"
                    )
                return

            if (processed_actions := self._accept_result(outputs, request, latency_window)) is None:
                continue

            threshold_warned = threshold_warned or self._warn_if_threshold_too_low()

            # Emit inference event so callbacks (e.g. RerunCallback) can
            # plot predicted future actions.
            if self._bus:
                self._bus.emit_inference(
                    InferenceEvent(
                        session_id=self._session_id,
                        timestamp=time.time(),
                        latency_s=elapsed,
                        offset=0,
                        chunk=processed_actions,
                    )
                )

            logger.debug(
                "RTC chunk: latency=%.3fs remaining=%d",
                elapsed,
                self._rtc_queue.remaining,
            )

    def _warn_if_threshold_too_low(self) -> bool:
        """Warn on the worker, outside the observation lock, using steady-state timing.

        Returns:
            Whether the warning was logged.
        """
        threshold = self._queue_threshold_param
        if threshold is None or self._lifetime_inferences <= self._warmup_inferences:
            return False
        # Requests start when remaining < threshold. Leave one extra action
        # in case the result arrives just after its due tick's pop.
        recommended = self._delay_ticks + 2
        if threshold >= recommended:
            return False
        logger.warning(
            "RTC queue_threshold=%d may cause holds: the estimated delay is %d ticks. "
            "Set queue_threshold to at least %d or omit it to use automatic scheduling.",
            threshold,
            self._delay_ticks,
            recommended,
        )
        return True

    def _accept_result(
        self,
        outputs: dict[str, np.ndarray],
        request: _RTCRequest,
        latency_window: deque[float],
    ) -> np.ndarray | None:
        """Merge a result only if it belongs to the current incarnation.

        Returns:
            Processed actions, or ``None`` when the incarnation has changed.

        Raises:
            RuntimeError: If the queue is not bound.
            ValueError: If a nonblocking prediction is incompatible with the guidance shape.
        """
        if self._rtc_queue is None:
            raise RuntimeError(_NOT_STARTED)
        with self._obs_lock:
            # Check before reading the outputs, so a malformed chunk from an
            # episode that was reset mid-inference is discarded, not raised.
            if request.incarnation != self._incarnation:
                self._cancel_signal_locked(request.signal, "RTCExecution warmup cancelled by reset")
                return None

            raw_actions = outputs[ACTION]
            if raw_actions.ndim == _CHUNK_RANK + 1 and (not self._nonblocking or len(raw_actions) == 1):
                raw_actions = raw_actions[0]
            if self._nonblocking:
                if (
                    raw_actions.ndim != _CHUNK_RANK
                    or len(raw_actions) != self._chunk_size
                    or (self._guidance_width is not None and raw_actions.shape[1] != self._guidance_width)
                    or not raw_actions.size
                ):
                    msg = "RTC prediction shape does not match its guidance input"
                    raise ValueError(msg)
                raw_actions = raw_actions.copy()
            processed_actions = raw_actions

            self._rtc_queue.merge(
                raw_actions,
                processed_actions,
                action_index_before_inference=request.cursor,
            )
            latency = time.perf_counter() - request.published_at
            self._lifetime_inferences += 1
            warming_up = self._lifetime_inferences <= self._warmup_inferences
            if not warming_up:
                latency_window.append(latency)
                latency = max(latency_window)
            elif self._latency_tracker is not None:
                self._latency_tracker.on_reset()
            # Delays longer than a whole chunk have the same scheduling effect.
            self._delay_ticks = math.ceil(min(latency * self._fps, self._chunk_size))
            self._inference_count += 1
            # Pending requests captured their cursor against the replaced chunk.
            if self._obs_slot is not None:
                self._cancel_signal_locked(
                    self._obs_slot.signal,
                    "RTCExecution warmup cancelled because a refill replaced the action queue",
                )
                self._obs_slot = None
            if request.signal is not None:
                request.signal.event.set()
            return processed_actions

    def _cancel_warmup_locked(self, message: str) -> None:
        signal = self._warmup_signal
        if signal is None:
            return
        self._cancel_signal_locked(signal, message)
        self._warmup_signal = None

    @staticmethod
    def _cancel_signal_locked(signal: _WarmupSignal | None, message: str) -> None:
        if signal is None or signal.event.is_set():
            return
        signal.error = RuntimeError(message)
        signal.event.set()

    def _inject_rtc_inputs(
        self, inputs: dict[str, Any], prev_chunk: np.ndarray | None, delay_ticks: int
    ) -> dict[str, Any]:
        """Add RTC-specific model inputs.

        Returns:
            Updated inputs dict with RTC keys added.
        """
        if prev_chunk is None:
            prev_chunk_padded = np.zeros(
                (1, self._chunk_size, self._guidance_width or inputs[STATE].shape[-1]),
                dtype=np.float32,
            )
            # Suppress correction on the first step since there's no real previous trajectory
            max_guidance_weight = 1e-8
            execution_horizon = 1
            delay = 0
        else:
            remaining = prev_chunk.shape[0]

            # Reshape to (1, remaining, action_dim) and pad time to chunk_size
            prev_chunk_padded = prev_chunk.reshape(1, remaining, -1)
            pad_len = self._chunk_size - remaining
            if pad_len > 0:
                prev_chunk_padded = np.pad(prev_chunk_padded, ((0, 0), (0, pad_len), (0, 0)))

            max_guidance_weight = self._max_guidance_weight
            # Padded values aren't actions and must not guide the next chunk.
            execution_horizon = min(self._execution_horizon, remaining)
            delay = self._clamped_delay(delay_ticks, execution_horizon)

        updated_inputs = dict(inputs)
        updated_inputs[PREV_CHUNK_LEFT_OVER] = prev_chunk_padded
        updated_inputs[RTC_INFERENCE_DELAY] = np.int64(delay)
        updated_inputs[RTC_MAX_GUIDANCE_WEIGHT] = np.float32(max_guidance_weight)
        updated_inputs[RTC_EXECUTION_HORIZON] = np.int64(execution_horizon)

        return updated_inputs

    def _clamped_delay(self, delay: int, execution_horizon: int) -> int:
        """Measured inference delay, held inside the range the model accepts.

        Clamps rather than raises: the delay tracks live latency, so a slow tick
        must degrade the guidance rather than kill the inference thread.

        Returns:
            Delay in actions, within ``[0, execution_horizon]``.
        """
        clamped = min(max(delay, 0), execution_horizon)
        if clamped != delay and not self._delay_clamp_warned:
            self._delay_clamp_warned = True
            logger.warning(
                "RTC inference_delay %d is outside [0, %d] — clamping to %d. "
                "Inference is slower than the execution horizon covers; "
                "raise execution_horizon or lower fps.",
                delay,
                execution_horizon,
                clamped,
            )
        return clamped
