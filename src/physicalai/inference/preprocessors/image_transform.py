# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy image layout, dtype, flip, and channel-swap preprocessor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from typing_extensions import override

from physicalai.inference.preprocessors.base import Preprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

_IMAGE_3D = 3
_IMAGE_4D = 4
_MIN_RGB_CHANNELS = 3
_VALID_LAYOUTS = frozenset({"BCHW_to_BHWC", "BHWC_to_BCHW", "CHW_to_HWC", "HWC_to_CHW"})
_VALID_DTYPES = frozenset({"uint8", "float32"})


class ImageTransformPreprocessor(Preprocessor):
    """Transform image arrays using pure NumPy.

    Args:
        keys: Observation keys to transform. If ``None``, no keys are modified.
        layout: Optional layout conversion (``"BCHW_to_BHWC"``, ``"BHWC_to_BCHW"``,
            ``"CHW_to_HWC"``, or ``"HWC_to_CHW"``).
        dtype: Optional target dtype (``"uint8"`` or ``"float32"``).
        flip_vertical: Flip image height axis.
        flip_horizontal: Flip image width axis.
        swap_rb: Swap red and blue channels (RGB <-> BGR).
    """

    def __init__(
        self,
        *,
        keys: Sequence[str] | None = None,
        layout: str | None = None,
        dtype: str | None = None,
        flip_vertical: bool = False,
        flip_horizontal: bool = False,
        swap_rb: bool = False,
    ) -> None:
        """Validate and store image transform options.

        Raises:
            ValueError: If *layout* or *dtype* is not supported.
        """
        if layout is not None and layout not in _VALID_LAYOUTS:
            msg = f"Unsupported layout {layout!r}; expected one of {sorted(_VALID_LAYOUTS)}"
            raise ValueError(msg)
        if dtype is not None and dtype not in _VALID_DTYPES:
            msg = f"Unsupported dtype {dtype!r}; expected one of {sorted(_VALID_DTYPES)}"
            raise ValueError(msg)

        self.keys = tuple(keys) if keys is not None else ()
        self.layout = layout
        self.dtype = dtype
        self.flip_vertical = flip_vertical
        self.flip_horizontal = flip_horizontal
        self.swap_rb = swap_rb

    @override
    def __call__(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Apply configured transforms to matching image keys.

        Returns:
            A shallow copy of *inputs* with configured image keys transformed.

        Raises:
            KeyError: If any configured key in ``self.keys`` is missing from *inputs*.
        """
        if not self.keys:
            return dict(inputs)

        outputs = dict(inputs)
        for key in self.keys:
            if key not in outputs:
                msg = f"ImageTransformPreprocessor expected key {key!r} in inputs"
                raise KeyError(msg)
            outputs[key] = self._transform_array(np.asarray(outputs[key]))
        return outputs

    def _transform_array(self, arr: np.ndarray) -> np.ndarray:
        """Apply layout, spatial flips, channel swap, and dtype conversion.

        Returns:
            The transformed contiguous NumPy array.
        """
        result = self._apply_layout(arr)
        channel_last = self._is_channel_last(result)
        h_axis, w_axis, c_axis = self._spatial_and_channel_axes(result.ndim, channel_last=channel_last)

        if self.flip_vertical and h_axis is not None:
            result = np.flip(result, axis=h_axis)
        if self.flip_horizontal and w_axis is not None:
            result = np.flip(result, axis=w_axis)
        if self.swap_rb and c_axis is not None and result.shape[c_axis] >= _MIN_RGB_CHANNELS:
            result = self._swap_red_blue(result, c_axis)

        result = self._convert_dtype(result)
        return np.ascontiguousarray(result)

    def _apply_layout(self, arr: np.ndarray) -> np.ndarray:
        """Transpose image axes when a matching layout conversion is configured.

        Returns:
            Transposed array view, or *arr* unchanged.

        Raises:
            ValueError: If *arr* does not have the expected number of dimensions for ``self.layout``.
        """
        if self.layout is None:
            return arr
        expected_ndim = _IMAGE_4D if self.layout in {"BCHW_to_BHWC", "BHWC_to_BCHW"} else _IMAGE_3D
        if arr.ndim != expected_ndim:
            msg = f"Layout {self.layout!r} requires a {expected_ndim}D array, got {arr.ndim}D"
            raise ValueError(msg)
        if self.layout == "BCHW_to_BHWC":
            return np.transpose(arr, (0, 2, 3, 1))
        if self.layout == "BHWC_to_BCHW":
            return np.transpose(arr, (0, 3, 1, 2))
        if self.layout == "CHW_to_HWC":
            return np.transpose(arr, (1, 2, 0))
        return np.transpose(arr, (2, 0, 1))

    def _convert_dtype(self, arr: np.ndarray) -> np.ndarray:
        """Convert image dtype and value range when ``self.dtype`` is configured.

        Returns:
            Converted array, or *arr* unchanged.
        """
        if self.dtype == "uint8":
            if np.issubdtype(arr.dtype, np.floating):
                return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            return arr.astype(np.uint8, copy=False)
        if self.dtype == "float32":
            if arr.dtype == np.uint8:
                return (arr.astype(np.float32) / 255.0).astype(np.float32, copy=False)
            return arr.astype(np.float32, copy=False)
        return arr

    def _is_channel_last(self, arr: np.ndarray) -> bool:
        """Infer whether *arr* is channel-last after layout conversion.

        Returns:
            ``True`` when the channel dimension is last.
        """
        if self.layout in {"BCHW_to_BHWC", "CHW_to_HWC"}:
            return True
        if self.layout in {"BHWC_to_BCHW", "HWC_to_CHW"}:
            return False
        return arr.ndim >= _IMAGE_3D and arr.shape[-1] in {1, 3, 4}

    @staticmethod
    def _spatial_and_channel_axes(ndim: int, *, channel_last: bool) -> tuple[int | None, int | None, int | None]:
        if ndim == _IMAGE_4D:
            return (1, 2, 3) if channel_last else (2, 3, 1)
        if ndim == _IMAGE_3D:
            return (0, 1, 2) if channel_last else (1, 2, 0)
        return (None, None, None)

    @staticmethod
    def _swap_red_blue(arr: np.ndarray, c_axis: int) -> np.ndarray:
        idx = [slice(None)] * arr.ndim
        idx[c_axis] = [2, 1, 0, *range(3, arr.shape[c_axis])]
        return arr[tuple(idx)]


__all__ = ["ImageTransformPreprocessor"]
