# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for ActionLimitsCallback."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pytest

from physicalai.runtime import ActionLimitsCallback, LowPassFilterCallback
from physicalai.runtime._callback_bus import _CallbackBus
from physicalai.runtime.events import LifecycleEvent


def _event(event: str) -> LifecycleEvent:
    return LifecycleEvent(session_id="s", timestamp=0.0, event=event, metadata={})


def _send(cb: ActionLimitsCallback, action: np.ndarray, step: int) -> np.ndarray:
    """Run one tick the way the runtime does: check the action, then report it sent."""
    result = cb.on_action_ready(action=action, step=step)
    cb.on_action_sent(action=result, step=step)
    return result


class TestFiniteCheck:
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("mode", ["raise", "clip"])
    def test_non_finite_action_always_raises(self, bad: float, mode: Literal["raise", "clip"]) -> None:
        cb = ActionLimitsCallback(joint_min=-1.0, joint_max=1.0, on_violation=mode)

        with pytest.raises(ValueError, match=r"step 3: non-finite value\(s\) at index \[1\]"):
            cb.on_action_ready(action=np.array([0.0, bad, 0.0]), step=3)

    def test_finite_check_can_be_disabled_when_nothing_is_bounded(self) -> None:
        cb = ActionLimitsCallback(check_finite=False)
        action = np.array([np.nan, 1.0])

        assert cb.on_action_ready(action=action, step=0) is action

    @pytest.mark.parametrize("mode", ["raise", "clip"])
    def test_nan_still_fails_a_bound_when_the_finite_check_is_off(self, mode: Literal["raise", "clip"]) -> None:
        cb = ActionLimitsCallback(check_finite=False, joint_min=-1.0, joint_max=1.0, on_violation=mode)

        with pytest.raises(ValueError, match=r"NaN at index \[1\]"):
            cb.on_action_ready(action=np.array([0.0, np.nan]), step=0)

    def test_nan_still_fails_the_delta_check_when_the_finite_check_is_off(self) -> None:
        cb = ActionLimitsCallback(check_finite=False, max_step_delta=0.1, on_violation="clip")
        _send(cb, np.array([0.0]), step=0)

        with pytest.raises(ValueError, match="NaN"):
            cb.on_action_ready(action=np.array([np.nan]), step=1)

    def test_non_finite_action_is_not_used_as_the_delta_baseline(self) -> None:
        cb = ActionLimitsCallback(check_finite=False, max_step_delta=0.1)
        _send(cb, np.array([np.nan]), step=0)  # first action: no baseline yet, nothing bounds it

        # The NaN was not stored, so the delta window is not [nan, nan] and the next value is not checked against it.
        np.testing.assert_allclose(_send(cb, np.array([0.0]), step=1), [0.0])
        with pytest.raises(ValueError, match="max_step_delta"):
            cb.on_action_ready(action=np.array([5.0]), step=2)


class TestJointLimits:
    def test_safe_action_is_returned_unchanged(self) -> None:
        cb = ActionLimitsCallback(joint_min=[-1.0, -2.0], joint_max=[1.0, 2.0])
        action = np.array([0.5, -1.5], dtype=np.float32)

        assert cb.on_action_ready(action=action, step=0) is action

    def test_raise_reports_violating_joints(self) -> None:
        cb = ActionLimitsCallback(joint_min=[-1.0, -1.0, -1.0], joint_max=[1.0, 1.0, 1.0])

        with pytest.raises(ValueError, match=r"step 7: joint limits violated at index \[0, 2\]"):
            cb.on_action_ready(action=np.array([-1.5, 0.0, 1.2]), step=7)

    def test_clip_keeps_dtype_and_clamps_each_joint(self) -> None:
        cb = ActionLimitsCallback(joint_min=[-1.0, 0.0], joint_max=[1.0, 0.5], on_violation="clip")
        action = np.array([-3.0, 0.9], dtype=np.float32)

        result = cb.on_action_ready(action=action, step=0)

        assert result.dtype == np.float32
        np.testing.assert_allclose(result, [-1.0, 0.5])
        np.testing.assert_allclose(action, [-3.0, 0.9])  # the input is not modified

    def test_one_sided_limit(self) -> None:
        cb = ActionLimitsCallback(joint_max=0.0, on_violation="clip")

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([-5.0, 5.0]), step=0), [-5.0, 0.0])

    def test_infinite_limits_mean_unbounded(self) -> None:
        cb = ActionLimitsCallback(joint_min=[-np.inf, -1.0], joint_max=[np.inf, 1.0], on_violation="clip")

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([-1e9, 5.0]), step=0), [-1e9, 1.0])

    def test_bounds_that_do_not_match_the_action_shape_raise_clearly(self) -> None:
        cb = ActionLimitsCallback(joint_min=[-1.0, -1.0], joint_max=[1.0, 1.0])

        with pytest.raises(ValueError, match=r"Action shape \(3,\) does not match the joint limits bounds"):
            cb.on_action_ready(action=np.zeros(3), step=0)

    def test_an_action_with_fewer_joints_than_the_bounds_raises(self) -> None:
        # Without explicit broadcasting, [0.0] would be compared against both joints and pass.
        cb = ActionLimitsCallback(joint_min=[-1.0, -2.0], joint_max=[1.0, 2.0])

        with pytest.raises(ValueError, match=r"Action shape \(1,\) does not match"):
            cb.on_action_ready(action=np.array([0.0]), step=0)


class TestDtype:
    def test_float32_rounding_never_lands_above_the_limit(self) -> None:
        cb = ActionLimitsCallback(joint_max=0.1, on_violation="clip")

        result = cb.on_action_ready(action=np.array([0.5], dtype=np.float32), step=0)

        assert result.dtype == np.float32
        assert float(result[0]) <= 0.1

    def test_integer_action_is_rounded_inside_the_delta_window(self) -> None:
        cb = ActionLimitsCallback(joint_min=-10, joint_max=10, max_step_delta=1.5, on_violation="clip")
        _send(cb, np.array([1]), step=0)

        result = cb.on_action_ready(action=np.array([5]), step=1)

        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, [2])  # 2.5 would be the float clip; 2 is the closest int inside

    def test_integer_clip_does_not_round_outside_the_window(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1, on_violation="clip")
        _send(cb, np.array([1]), step=0)

        # Clipping 0 into [0.9, 1.1] gives 0.9, which would cast to 0, a jump of 1; the only valid int is 1.
        np.testing.assert_array_equal(cb.on_action_ready(action=np.array([0]), step=1), [1])

    def test_unrepresentable_range_raises(self) -> None:
        cb = ActionLimitsCallback(joint_min=0.2, joint_max=0.8, on_violation="clip")

        with pytest.raises(ValueError, match="cannot be represented as int64"):
            cb.on_action_ready(action=np.array([5]), step=0)


class TestMaxStepDelta:
    def test_first_action_is_not_delta_checked(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1)
        action = np.array([5.0, -5.0])

        assert cb.on_action_ready(action=action, step=0) is action

    def test_raise_on_large_jump(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1)
        _send(cb, np.array([0.0, 0.0]), step=0)

        with pytest.raises(ValueError, match=r"step 1: max_step_delta violated at index \[1\]"):
            cb.on_action_ready(action=np.array([0.05, 0.5]), step=1)

    def test_clip_limits_each_step_relative_to_the_previous_output(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=[0.1, 0.2], on_violation="clip")
        _send(cb, np.array([0.0, 0.0]), step=0)

        first = _send(cb, np.array([1.0, -1.0]), step=1)
        second = _send(cb, np.array([1.0, -1.0]), step=2)

        np.testing.assert_allclose(first, [0.1, -0.2])
        np.testing.assert_allclose(second, [0.2, -0.4])

    def test_clip_applies_delta_and_joint_limits_together(self) -> None:
        cb = ActionLimitsCallback(joint_min=-1.0, joint_max=0.25, max_step_delta=0.5, on_violation="clip")
        _send(cb, np.array([0.0]), step=0)

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([2.0]), step=1), [0.25])

    def test_failed_send_keeps_the_last_delivered_baseline(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1, on_violation="clip")
        _send(cb, np.array([0.0]), step=0)

        for step in (1, 2):  # both sends fail: the runtime emits send_error, then still calls on_action_sent
            cb.on_action_ready(action=np.array([1.0]), step=step)
            cb.on_lifecycle(_event("send_error"))
            cb.on_action_sent(action=np.array([0.1 * step]), step=step)

        # Relative to the last delivered 0.0, not to the dropped 0.2.
        np.testing.assert_allclose(_send(cb, np.array([1.0]), step=3), [0.1])

    def test_new_session_forgets_the_previous_action(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1)
        _send(cb, np.array([0.0]), step=0)

        cb.on_lifecycle(_event("start"))

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([3.0]), step=0), [3.0])

    @pytest.mark.parametrize("event", ["obs_error", "shutdown"])
    def test_other_lifecycle_events_keep_the_previous_action(self, event: str) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1)
        _send(cb, np.array([0.0]), step=0)

        cb.on_lifecycle(_event(event))

        with pytest.raises(ValueError, match="max_step_delta"):
            cb.on_action_ready(action=np.array([3.0]), step=1)

    def test_shape_change_resets_the_previous_action(self) -> None:
        cb = ActionLimitsCallback(max_step_delta=0.1)
        _send(cb, np.array([0.0, 0.0]), step=0)

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([3.0, 3.0, 3.0]), step=1), [3.0, 3.0, 3.0])


class TestClipLogging:
    def test_first_clip_is_logged_then_rate_limited(self, caplog: pytest.LogCaptureFixture) -> None:
        cb = ActionLimitsCallback(joint_max=1.0, on_violation="clip")

        with caplog.at_level(logging.WARNING):
            for step in range(5):
                cb.on_action_ready(action=np.array([2.0]), step=step)

        clip_logs = [r for r in caplog.records if "Clipped action" in r.getMessage()]
        assert len(clip_logs) == 1
        assert "step 0" in clip_logs[0].getMessage()
        assert "joint limits at index [0]" in clip_logs[0].getMessage()

    def test_shutdown_logs_the_clip_count(self, caplog: pytest.LogCaptureFixture) -> None:
        cb = ActionLimitsCallback(joint_max=1.0, on_violation="clip")
        for step in range(3):
            cb.on_action_ready(action=np.array([2.0]), step=step)

        with caplog.at_level(logging.WARNING):
            cb.on_lifecycle(_event("shutdown"))

        assert "clipped 3 action(s) this run" in caplog.text

    def test_shutdown_is_quiet_without_clips(self, caplog: pytest.LogCaptureFixture) -> None:
        cb = ActionLimitsCallback(joint_max=1.0, on_violation="clip")
        cb.on_action_ready(action=np.array([0.5]), step=0)

        with caplog.at_level(logging.WARNING):
            cb.on_lifecycle(_event("shutdown"))

        assert caplog.text == ""


class TestCallbackOrder:
    def test_warns_when_a_transform_runs_after_it(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            _CallbackBus([ActionLimitsCallback(), LowPassFilterCallback()])

        assert "ActionLimitsCallback should be the last callback: LowPassFilterCallback" in caplog.text

    def test_quiet_when_it_is_last(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            _CallbackBus([LowPassFilterCallback(), ActionLimitsCallback()])

        assert caplog.text == ""


class TestValidation:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"on_violation": "ignore"}, "on_violation"),
            ({"joint_min": [0.0, 1.0], "joint_max": [1.0, 0.5]}, "joint_min must be less than or equal"),
            ({"joint_min": [0.0, 0.0], "joint_max": [1.0, 1.0, 1.0]}, "incompatible shapes"),
            ({"max_step_delta": 0.0}, "max_step_delta must be greater than 0"),
            ({"max_step_delta": [0.1, -0.1]}, "max_step_delta must be greater than 0"),
            ({"joint_min": [[0.0]]}, "1-D"),
            ({"joint_max": [np.nan]}, "NaN"),
            ({"joint_max": []}, "joint_max must not be empty"),
            ({"joint_min": np.inf}, r"joint_min must not be \+inf"),
            ({"joint_max": [1.0, -np.inf]}, "joint_max must not be -inf"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            ActionLimitsCallback(**kwargs)
