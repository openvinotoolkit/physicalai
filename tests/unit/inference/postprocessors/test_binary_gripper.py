# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest

from physicalai.inference.component_factory import component_registry
from physicalai.inference.postprocessors import BinaryGripperPostprocessor


def test_binary_gripper_thresholds_open_close_and_midpoint_without_mutating_input() -> None:
    post = BinaryGripperPostprocessor(index=2, threshold=0.5, open_command=-1.0, close_command=1.0)
    raw = np.array([[[0.1, 0.2, 0.8], [0.3, 0.4, 0.2], [0.5, 0.6, 0.5]]], dtype=np.float32)
    snapshot = raw.copy()

    result = post({"action": raw, "extra": np.array([1.0])})

    np.testing.assert_array_equal(raw, snapshot)
    expected = np.array([[[0.1, 0.2, -1.0], [0.3, 0.4, 1.0], [0.5, 0.6, 0.0]]], dtype=np.float32)
    np.testing.assert_allclose(result["action"], expected)
    assert "extra" in result
    assert "BinaryGripperPostprocessor" in repr(post)


def test_binary_gripper_is_registered_in_component_registry() -> None:
    assert "binary_gripper" in component_registry
    assert component_registry.get_class("binary_gripper") is BinaryGripperPostprocessor


def test_binary_gripper_promotes_integer_actions_for_fractional_commands() -> None:
    post = BinaryGripperPostprocessor(index=1, threshold=1.0, open_command=0.75, close_command=0.25)
    raw = np.array([[10, 2], [20, 0], [30, 1]], dtype=np.int32)
    snapshot = raw.copy()

    result = post({"action": raw})

    np.testing.assert_array_equal(raw, snapshot)
    assert np.issubdtype(result["action"].dtype, np.floating)
    expected = np.array([[10.0, 0.75], [20.0, 0.25], [30.0, 0.5]])
    np.testing.assert_allclose(result["action"], expected)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_binary_gripper_rejects_non_finite_predictions(bad_value: float) -> None:
    post = BinaryGripperPostprocessor(index=1, threshold=0.5, open_command=1.0, close_command=0.0)
    raw = np.array([[0.1, bad_value]], dtype=np.float32)

    with pytest.raises(ValueError, match="non-finite"):
        post({"action": raw})
