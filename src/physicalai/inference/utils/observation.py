# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy observation and modality-mapping helpers shared by inference adapters."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from physicalai.inference.constants import IMAGES, STATE, TASK

_IMAGES_PREFIX = f"{IMAGES}."
_OBSERVATION_IMAGES_PREFIX = f"observation.{IMAGES}."
_OBSERVATION_STATE = f"observation.{STATE}"
_BATCH_IMAGE_NDIM = 4
_IMAGE_NDIM = 3
_VECTOR_BATCH_NDIM = 2
_SLICE_BOUNDS = 2
_GRAYSCALE_CHANNELS = 1
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4
_CHANNEL_COUNTS = frozenset({_GRAYSCALE_CHANNELS, _RGB_CHANNELS, _RGBA_CHANNELS})
_UNIT_SCALE_MAX = 1.0
_UINT8_MAX = 255.0


def extract_images(
    inputs: Mapping[str, Any],
    *,
    default_camera: str | None = None,
) -> dict[str, Any]:
    """Collect camera images from nested and dotted observation keys.

    Reads ``inputs["images"]`` when it is a mapping (or assigns a lone non-mapping
    value to *default_camera* when provided), then merges ``images.<camera>`` and
    ``observation.images.<camera>`` entries.

    Returns:
        Dictionary mapping camera names to their image values.
    """
    images: dict[str, Any] = {}
    nested = inputs.get(IMAGES)
    if isinstance(nested, Mapping):
        for camera, image in nested.items():
            images[str(camera)] = image
    elif nested is not None and default_camera is not None:
        images[default_camera] = nested

    for key, value in inputs.items():
        if key.startswith(_IMAGES_PREFIX):
            camera = key.removeprefix(_IMAGES_PREFIX)
            if camera:
                images[camera] = value
        elif key.startswith(_OBSERVATION_IMAGES_PREFIX):
            camera = key.removeprefix(_OBSERVATION_IMAGES_PREFIX)
            if camera:
                images[camera] = value

    return images


def to_hwc_uint8(
    image: np.ndarray,
    *,
    layout: Literal["auto", "hwc", "chw"] = "auto",
) -> np.ndarray:
    """Normalize an image array into contiguous ``(H, W, 3)`` ``uint8`` RGB.

    Rejects empty or non-finite images, squeezes a unit batch dimension on 4D inputs,
    transposes ``CHW`` to ``HWC`` according to *layout*, scales floating-point values in
    ``[0, 1]`` by ``255``, expands grayscale to 3 channels, and drops alpha channels.

    Args:
        image: 3D image (or 4D with batch size 1).
        layout: Channel axis order: ``"hwc"``, ``"chw"``, or ``"auto"`` (default).
            Pass ``"chw"`` or ``"hwc"`` explicitly when spatial dimensions overlap
            channel counts (for example, a ``(3, 8, 4)`` CHW image).

    Returns:
        Contiguous ``(H, W, 3)`` ``np.uint8`` image array.

    Raises:
        ValueError: If *layout* is invalid, or *image* is empty, non-finite, not 3D
            (after squeezing batch 1), or has an unsupported channel count.
    """
    if layout not in {"auto", "hwc", "chw"}:
        msg = f"Invalid image layout {layout!r}; expected 'auto', 'hwc', or 'chw'."
        raise ValueError(msg)
    arr = np.asarray(image)
    if arr.size == 0 or not np.isfinite(arr).all():
        msg = "Expected a non-empty image with finite pixel values."
        raise ValueError(msg)
    if arr.ndim == _BATCH_IMAGE_NDIM and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != _IMAGE_NDIM:
        msg = f"Expected a 3D image (or 4D with batch size 1), got shape {arr.shape}."
        raise ValueError(msg)

    if layout == "chw" or (
        layout == "auto" and arr.shape[0] in _CHANNEL_COUNTS and arr.shape[-1] not in _CHANNEL_COUNTS
    ):
        arr = np.transpose(arr, (1, 2, 0))

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            scale = _UINT8_MAX if float(arr.max()) <= _UNIT_SCALE_MAX and float(arr.min()) >= 0.0 else 1.0
            arr = np.rint(np.clip(arr * scale, 0.0, _UINT8_MAX)).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, int(_UINT8_MAX)).astype(np.uint8)

    channels = arr.shape[-1]
    if channels == _GRAYSCALE_CHANNELS:
        arr = np.repeat(arr, _RGB_CHANNELS, axis=-1)
    elif channels == _RGBA_CHANNELS:
        arr = arr[..., :_RGB_CHANNELS]
    elif channels != _RGB_CHANNELS:
        msg = f"Expected 1, 3, or 4 image channels, got {channels} (shape {arr.shape})."
        raise ValueError(msg)

    return np.ascontiguousarray(arr)


def extract_task(inputs: Mapping[str, Any]) -> str:
    """Extract a task prompt string from ``inputs["task"]``.

    Unwraps a single-element :class:`numpy.ndarray` or non-string sequence.

    Returns:
        The task prompt string.

    Raises:
        KeyError: If ``"task"`` is missing or does not unwrap to a ``str``.
    """
    raw: Any = inputs.get(TASK)
    if isinstance(raw, np.ndarray):
        if raw.size == 1:
            raw = raw.item()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) and len(raw) == 1:
        raw = raw[0]

    if not isinstance(raw, str):
        msg = f"Expected string {TASK!r} in inputs."
        raise KeyError(msg)

    return raw


def _parse_slices(value: object, *, label: str) -> dict[str, tuple[int, int]]:
    if not isinstance(value, Mapping):
        msg = f"Invalid {label} mapping."
        raise TypeError(msg)
    slices: dict[str, tuple[int, int]] = {}
    for key, bounds in value.items():
        if not isinstance(key, str):
            msg = f"Invalid {label} key {key!r}."
            raise TypeError(msg)
        if isinstance(bounds, Mapping):
            if "start" not in bounds or "end" not in bounds:
                msg = f"Invalid slice for {key!r}: {bounds!r}."
                raise ValueError(msg)
            raw_start, raw_end = bounds["start"], bounds["end"]
        elif isinstance(bounds, (list, tuple)) and len(bounds) == _SLICE_BOUNDS:
            raw_start, raw_end = bounds
        else:
            msg = f"Invalid slice for {key!r}: {bounds!r}."
            raise ValueError(msg)
        if type(raw_start) is not int or type(raw_end) is not int or not 0 <= raw_start < raw_end:
            msg = f"Invalid slice for {key!r}: {bounds!r}."
            raise ValueError(msg)
        slices[key] = (raw_start, raw_end)
    end = 0
    for start, stop in sorted(slices.values()):
        if start < end:
            msg = f"Overlapping {label} slices."
            raise ValueError(msg)
        end = stop
    return slices


@dataclass(frozen=True)
class ModalityIoSpec:
    """Map named camera, state, and action modalities to Runtime channels and vector slices.

    Attributes:
        cameras: Policy video key to Runtime camera name.
        state: Policy state key to its non-overlapping ``[start, end)`` slice of the Runtime state vector.
        action: Policy action key to its non-overlapping ``[start, end)`` slice of the flat Runtime action.
    """

    cameras: dict[str, str]
    state: dict[str, tuple[int, int]]
    action: dict[str, tuple[int, int]]

    def __post_init__(self) -> None:
        """Normalize camera, state, and action mappings and validate slice bounds.

        Raises:
            ValueError: If any camera mapping or slice bound is malformed or overlapping.
        """
        if not isinstance(self.cameras, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in self.cameras.items()
        ):
            msg = "Cameras must map string video keys to string Runtime camera names."
            raise ValueError(msg)
        object.__setattr__(self, "cameras", dict(self.cameras))
        object.__setattr__(self, "state", _parse_slices(self.state, label="state"))
        object.__setattr__(self, "action", _parse_slices(self.action, label="action"))

    @property
    def state_dim(self) -> int:
        """Length of the Runtime state vector (``0`` when *state* is empty)."""
        return max((end for _, end in self.state.values()), default=0)

    @property
    def action_dim(self) -> int:
        """Length of one flat Runtime action vector (``0`` when *action* is empty)."""
        return max((end for _, end in self.action.values()), default=0)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "cameras": dict(self.cameras),
            "state": {key: list(bounds) for key, bounds in self.state.items()},
            "action": {key: list(bounds) for key, bounds in self.action.items()},
        }

    @classmethod
    def from_dict(cls, data: Any) -> ModalityIoSpec:  # noqa: ANN401  # ruff: ignore[noqa-comments] - validates untrusted JSON input.
        """Build and validate a :class:`ModalityIoSpec` from a JSON-like mapping.

        Returns:
            Validated :class:`ModalityIoSpec`.

        Raises:
            ValueError: If *data* is not a valid mapping or fails validation.
        """
        if not isinstance(data, Mapping) or set(data) != {"cameras", "state", "action"}:
            msg = "I/O mapping needs cameras, state, and action entries."
            raise ValueError(msg)
        return cls(
            cameras=data["cameras"],
            state=_parse_slices(data["state"], label="state"),
            action=_parse_slices(data["action"], label="action"),
        )

    @classmethod
    def from_modality_json(cls, path: Path) -> ModalityIoSpec:
        """Derive a :class:`ModalityIoSpec` from a dataset's ``meta/modality.json``.

        Returns:
            The I/O mapping recorded in *path*.
        """
        modality = json.loads(Path(path).read_text(encoding="utf-8"))
        cameras = {
            str(key): str(spec.get("original_key", f"{_OBSERVATION_IMAGES_PREFIX}{key}")).removeprefix(
                _OBSERVATION_IMAGES_PREFIX
            )
            for key, spec in modality["video"].items()
        }
        return cls(
            cameras=cameras,
            state=_parse_slices(modality["state"], label="state"),
            action=_parse_slices(modality["action"], label="action"),
        )


def split_observation(inputs: Mapping[str, Any], io: ModalityIoSpec) -> dict[str, Any]:
    """Split a Runtime observation dict into named ``video``, ``state``, and ``task`` groups.

    Automatically maps a lone non-mapping ``inputs["images"]`` value when *io* defines a
    single camera, validates finite pixel and state values, and normalizes video frames
    to contiguous ``(H, W, 3)`` ``uint8`` RGB.

    Returns:
        Dictionary ``{"video": ..., "state": ..., "task": ...}``.

    Raises:
        KeyError: If a required camera, state, or task is missing.
        ValueError: If image or state values are invalid or non-finite.
    """
    default_camera = next(iter(io.cameras.values())) if len(io.cameras) == 1 else None
    images = extract_images(inputs, default_camera=default_camera)
    video: dict[str, np.ndarray] = {}
    for key, camera in io.cameras.items():
        if camera not in images:
            msg = f"Observation is missing camera {camera!r} for video key {key!r}."
            raise KeyError(msg)
        video[key] = to_hwc_uint8(images[camera])

    state: dict[str, np.ndarray] = {}
    if io.state:
        raw_state = inputs.get(STATE, inputs.get(_OBSERVATION_STATE))
        if raw_state is None:
            msg = "Observation is missing 'state'."
            raise KeyError(msg)
        vector = np.asarray(raw_state, dtype=np.float32)
        if vector.ndim == _VECTOR_BATCH_NDIM and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1 or vector.size < io.state_dim or not np.isfinite(vector).all():
            msg = f"Observation state must be a finite 1D vector covering {io.state_dim} values."
            raise ValueError(msg)
        state = {key: vector[start:end][np.newaxis].copy() for key, (start, end) in io.state.items()}

    return {"video": video, "state": state, "task": extract_task(inputs)}


def pack_action_chunk(actions: Mapping[str, Any], io: ModalityIoSpec) -> np.ndarray:
    """Pack per-key policy actions into one flat Runtime action chunk.

    Returns:
        Finite float32 array with shape ``(1, horizon, io.action_dim)``.

    Raises:
        KeyError: If a mapped action key is missing.
        ValueError: If the mapping is empty or action shapes, horizons, or values are invalid.
    """
    if not io.action:
        msg = "Action mapping is empty."
        raise ValueError(msg)

    horizon: int | None = None
    chunk: np.ndarray | None = None
    for key, (start, end) in io.action.items():
        if key not in actions:
            msg = f"Worker did not return action {key!r}."
            raise KeyError(msg)
        value = np.asarray(actions[key], dtype=np.float32)
        expected_width = end - start
        if value.ndim != _VECTOR_BATCH_NDIM or value.shape[0] == 0 or value.shape[1] != expected_width:
            msg = f"Action {key!r} has shape {value.shape}, expected ({horizon or 'horizon'}, {expected_width})."
            raise ValueError(msg)
        if not np.isfinite(value).all():
            msg = f"Action {key!r} contains non-finite values."
            raise ValueError(msg)
        if horizon is None:
            horizon = value.shape[0]
            chunk = np.zeros((1, horizon, io.action_dim), dtype=np.float32)
        elif value.shape[0] != horizon:
            msg = f"Action groups have different horizons: {key!r} has {value.shape[0]}, expected {horizon}."
            raise ValueError(msg)
        chunk[0, :, start:end] = value  # type: ignore[index]

    assert chunk is not None  # noqa: S101  # Guaranteed non-empty by check above.
    return chunk


__all__ = [
    "ModalityIoSpec",
    "extract_images",
    "extract_task",
    "pack_action_chunk",
    "split_observation",
    "to_hwc_uint8",
]
