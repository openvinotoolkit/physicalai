# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for ActionSafetyCallback."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from physicalai.runtime import ActionSafetyCallback
from physicalai.runtime.events import LifecycleEvent


def _start_event() -> LifecycleEvent:
    return LifecycleEvent(session_id="s", timestamp=0.0, event="start", metadata={})


class TestFiniteCheck:
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("mode", ["raise", "clip"])
    def test_non_finite_action_always_raises(self, bad: float, mode: Literal["raise", "clip"]) -> None:
        cb = ActionSafetyCallback(joint_min=-1.0, joint_max=1.0, on_violation=mode)

        with pytest.raises(ValueError, match=r"step 3: non-finite value\(s\) at index \[1\]"):
            cb.on_action_ready(action=np.array([0.0, bad, 0.0]), step=3)

    def test_finite_check_can_be_disabled(self) -> None:
        cb = ActionSafetyCallback(check_finite=False)
        action = np.array([np.nan, 1.0])

        assert cb.on_action_ready(action=action, step=0) is action


class TestJointLimits:
    def test_safe_action_is_returned_unchanged(self) -> None:
        cb = ActionSafetyCallback(joint_min=[-1.0, -2.0], joint_max=[1.0, 2.0])
        action = np.array([0.5, -1.5], dtype=np.float32)

        assert cb.on_action_ready(action=action, step=0) is action

    def test_raise_reports_violating_joints(self) -> None:
        cb = ActionSafetyCallback(joint_min=[-1.0, -1.0, -1.0], joint_max=[1.0, 1.0, 1.0])

        with pytest.raises(ValueError, match=r"step 7: joint limits violated at index \[0, 2\]"):
            cb.on_action_ready(action=np.array([-1.5, 0.0, 1.2]), step=7)

    def test_clip_keeps_dtype_and_clamps_each_joint(self) -> None:
        cb = ActionSafetyCallback(joint_min=[-1.0, 0.0], joint_max=[1.0, 0.5], on_violation="clip")
        action = np.array([-3.0, 0.9], dtype=np.float32)

        result = cb.on_action_ready(action=action, step=0)

        assert result.dtype == np.float32
        np.testing.assert_allclose(result, [-1.0, 0.5])
        np.testing.assert_allclose(action, [-3.0, 0.9])  # the input is not modified

    def test_one_sided_limit(self) -> None:
        cb = ActionSafetyCallback(joint_max=0.0, on_violation="clip")

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([-5.0, 5.0]), step=0), [-5.0, 0.0])

    def test_bounds_that_do_not_match_the_action_shape_raise_clearly(self) -> None:
        cb = ActionSafetyCallback(joint_min=[-1.0, -1.0], joint_max=[1.0, 1.0])

        with pytest.raises(ValueError, match=r"Action shape \(3,\) does not match the joint limits bounds"):
            cb.on_action_ready(action=np.zeros(3), step=0)


class TestMaxStepDelta:
    def test_first_action_is_not_delta_checked(self) -> None:
        cb = ActionSafetyCallback(max_step_delta=0.1)
        action = np.array([5.0, -5.0])

        assert cb.on_action_ready(action=action, step=0) is action

    def test_raise_on_large_jump(self) -> None:
        cb = ActionSafetyCallback(max_step_delta=0.1)
        cb.on_action_ready(action=np.array([0.0, 0.0]), step=0)

        with pytest.raises(ValueError, match=r"step 1: max_step_delta violated at index \[1\]"):
            cb.on_action_ready(action=np.array([0.05, 0.5]), step=1)

    def test_clip_limits_each_step_relative_to_the_previous_output(self) -> None:
        cb = ActionSafetyCallback(max_step_delta=[0.1, 0.2], on_violation="clip")
        cb.on_action_ready(action=np.array([0.0, 0.0]), step=0)

        first = cb.on_action_ready(action=np.array([1.0, -1.0]), step=1)
        second = cb.on_action_ready(action=np.array([1.0, -1.0]), step=2)

        np.testing.assert_allclose(first, [0.1, -0.2])
        np.testing.assert_allclose(second, [0.2, -0.4])

    def test_clip_applies_delta_and_joint_limits_together(self) -> None:
        cb = ActionSafetyCallback(joint_min=-1.0, joint_max=0.25, max_step_delta=0.5, on_violation="clip")
        cb.on_action_ready(action=np.array([0.0]), step=0)

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([2.0]), step=1), [0.25])

    def test_new_session_forgets_the_previous_action(self) -> None:
        cb = ActionSafetyCallback(max_step_delta=0.1)
        cb.on_action_ready(action=np.array([0.0]), step=0)

        cb.on_lifecycle(_start_event())

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([3.0]), step=0), [3.0])

    @pytest.mark.parametrize("event", ["obs_error", "shutdown"])
    def test_other_lifecycle_events_keep_the_previous_action(self, event: str) -> None:
        cb = ActionSafetyCallback(max_step_delta=0.1)
        cb.on_action_ready(action=np.array([0.0]), step=0)

        cb.on_lifecycle(LifecycleEvent(session_id="s", timestamp=0.0, event=event, metadata={}))

        with pytest.raises(ValueError, match="max_step_delta"):
            cb.on_action_ready(action=np.array([3.0]), step=1)

    def test_shape_change_resets_the_previous_action(self) -> None:
        cb = ActionSafetyCallback(max_step_delta=0.1)
        cb.on_action_ready(action=np.array([0.0, 0.0]), step=0)

        np.testing.assert_allclose(cb.on_action_ready(action=np.array([3.0, 3.0, 3.0]), step=1), [3.0, 3.0, 3.0])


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
        ],
    )
    def test_invalid_arguments_raise(self, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            ActionSafetyCallback(**kwargs)
