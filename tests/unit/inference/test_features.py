# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for InferenceFeatureDtype conversions."""

from __future__ import annotations

import pytest

from physicalai.inference.data import InferenceFeatureDtype


@pytest.mark.parametrize(
    ("torch_dtype", "expected"),
    [
        ("torch.float32", InferenceFeatureDtype.FLOAT32),
        ("float16", InferenceFeatureDtype.FLOAT16),
        ("torch.half", InferenceFeatureDtype.FLOAT16),
        ("torch.uint8", InferenceFeatureDtype.UINT8),
        ("torch.long", InferenceFeatureDtype.INT64),
        ("torch.bool", InferenceFeatureDtype.BOOL),
    ],
)
def test_from_torch(torch_dtype: str, expected: InferenceFeatureDtype) -> None:
    assert InferenceFeatureDtype.from_torch(torch_dtype) is expected


@pytest.mark.parametrize(
    ("numpy_dtype", "expected"),
    [
        ("float32", InferenceFeatureDtype.FLOAT32),
        ("float16", InferenceFeatureDtype.FLOAT16),
        ("uint8", InferenceFeatureDtype.UINT8),
        ("int64", InferenceFeatureDtype.INT64),
        ("bool", InferenceFeatureDtype.BOOL),
        ("<U12", InferenceFeatureDtype.STRING),
    ],
)
def test_from_numpy(numpy_dtype: str, expected: InferenceFeatureDtype) -> None:
    assert InferenceFeatureDtype.from_numpy(numpy_dtype) is expected


def test_unsupported_dtypes_raise() -> None:
    with pytest.raises(ValueError, match="Unsupported torch dtype"):
        InferenceFeatureDtype.from_torch("torch.complex64")
    with pytest.raises(ValueError, match="Unsupported numpy dtype"):
        InferenceFeatureDtype.from_numpy("complex128")
