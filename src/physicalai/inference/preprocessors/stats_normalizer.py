# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stats-based observation normalizer for exported model packages.

Loads dataset statistics from a `safetensors` file and normalizes
observation features before inference.  Designed for use with models
exported by LeRobot where normalization is *not* baked into the
model graph.

Supports two normalization modes:

- **mean_std**: ``(x - mean) / (std + eps)``
- **min_max**: ``2 * (x - min) / (max - min + eps) - 1`` → [-1, 1]
- **quantiles**: ``2 * (x - q01) / (q99 - q01 + eps) - 1`` → [-1, 1]

For the bounded modes (``min_max``, ``quantiles``), ``degenerate="zero"``
maps constant channels (bounds equal) to ``0`` instead of ``-1``, and
``clip=True`` clamps the result to ``[-1, 1]``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from typing_extensions import override

from physicalai.inference.preprocessors.base import Preprocessor

_EPS = 1e-8
_BOUNDED_MODES = {"min_max", "quantiles"}
_DEGENERATE_POLICIES = {"eps", "zero"}


class StatsNormalizer(Preprocessor):
    """Normalize observation features using dataset statistics.

    Statistics are loaded lazily on first call (or eagerly via
    :meth:`load_stats`) from a ``safetensors`` file whose keys follow
    the ``{feature}/{stat}`` convention (e.g.
    ``observation.state/mean``, ``observation.state/std``).

    Only keys listed in *features* are transformed; all other keys
    pass through unchanged.

    Args:
        stats_path: Path to the ``safetensors`` file containing
            normalization statistics.
        mode: Normalization mode — ``"mean_std"`` or ``"min_max"``.
            Defaults to ``"mean_std"``.
        features: Feature names to normalize.  When empty,
            **all** features found in the stats file are normalized.
        artifact: Alias for *stats_path* used by manifest artifact
            resolution.  Provide one or the other, not both.

    Examples:
        Constructed via manifest (type-based resolution)::

            {"type": "normalize", "mode": "mean_std",
             "artifact": "stats.safetensors",
             "features": ["observation.state"]}

        Constructed via manifest (class_path-based resolution)::

            {"class_path": "physicalai.inference.preprocessors.StatsNormalizer",
             "init_args": {"stats_path": "stats.safetensors",
                           "mode": "mean_std",
                           "features": ["observation.state"]}}
    """

    def __init__(
        self,
        stats_path: str | None = None,
        mode: str = "mean_std",
        features: list[str] | None = None,
        *,
        artifact: str | None = None,
        stats: dict[str, dict[str, Any]] | None = None,
        degenerate: str = "eps",
        clip: bool = False,
    ) -> None:
        """Initialize with stats file path and normalization config.

        Args:
            stats_path: Absolute or relative path to the safetensors
                stats file.  Mutually exclusive with *artifact*.
            mode: ``"mean_std"`` or ``"min_max"``.
            features: Feature names to normalize.  If ``None`` or empty,
                all features present in the stats file are normalized.
            artifact: Alias for *stats_path*, used when the path is
                supplied via manifest ``artifact`` resolution.
            stats: Optional pre-loaded stats dict.  If provided, skips
                lazy loading from file.  Leaf values may be lists, scalars,
                or numpy arrays; they are coerced to ``np.ndarray``.
            degenerate: How bounded modes treat constant channels (equal
                bounds). ``"eps"`` (default, LeRobot-compatible) divides
                by ``eps``, so the bound value maps to ``-1``. ``"zero"``
                (GR00T / RLDX) maps the channel to ``0``.
            clip: Clamp bounded-mode outputs to ``[-1, 1]``.

        Raises:
            ValueError: If *mode* or *degenerate* is not recognized,
                *clip* is set for an unbounded mode, or neither
                *stats_path* nor *artifact* is provided.
        """
        valid_modes = {"mean_std", "min_max", "quantiles", "identity"}
        if mode not in valid_modes:
            msg = f"Unknown normalization mode {mode!r}. Expected one of {sorted(valid_modes)}"
            raise ValueError(msg)
        if degenerate not in _DEGENERATE_POLICIES:
            msg = f"Unknown degenerate policy {degenerate!r}. Expected one of {sorted(_DEGENERATE_POLICIES)}"
            raise ValueError(msg)
        if clip and mode not in _BOUNDED_MODES:
            msg = f"clip=True requires a bounded mode {sorted(_BOUNDED_MODES)}, got {mode!r}"
            raise ValueError(msg)

        resolved_path = stats_path or artifact
        if resolved_path is None and stats is None:
            msg = "Either stats_path, artifact, or stats must be provided"
            raise ValueError(msg)

        self._stats_path = resolved_path
        self._mode = mode
        self._degenerate = degenerate
        self._clip = clip
        self._features: set[str] = set(features) if features else set()
        self._stats: dict[str, dict[str, np.ndarray]] | None = self._enforce_numpy(stats) if stats else None

    @staticmethod
    def _enforce_numpy(stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
        """Convert every value in a nested stats dict to a numpy array.

        Args:
            stats: Nested dict mapping feature names to stat-name → value dicts.
                Values may be lists, scalars, or already numpy arrays.

        Returns:
            A copy of the dict with all leaf values as ``np.ndarray``.
        """
        return {
            feature: {stat: np.asarray(val) for stat, val in stat_dict.items()} for feature, stat_dict in stats.items()
        }

    def load_stats(self) -> None:
        """Eagerly load stats from the safetensors file.

        Called automatically on first ``__call__`` if not already loaded.
        """
        from safetensors.numpy import load_file  # noqa: PLC0415

        raw = load_file(self._stats_path)
        self._stats = _parse_flat_stats(raw)

    @override
    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._stats is None:
            self.load_stats()

        assert self._stats is not None  # noqa: S101

        if self._mode == "identity":
            return inputs

        outputs = dict(inputs)
        target_keys = self._features or set(self._stats.keys())

        for key in target_keys:
            if key not in outputs or key not in self._stats:
                continue
            outputs[key] = _normalize(
                outputs[key],
                self._stats[key],
                self._mode,
                degenerate=self._degenerate,
                clip=self._clip,
            )

        return outputs

    def __repr__(self) -> str:
        """Return string representation."""
        features = sorted(self._features) if self._features else "all"
        return f"{self.__class__.__name__}(stats_path={self._stats_path!r}, mode={self._mode!r}, features={features})"


def _parse_flat_stats(raw: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Group flat ``{feature}/{stat}`` keys into nested dicts.

    ``{"observation.state/mean": ..., "observation.state/std": ...}``
    becomes ``{"observation.state": {"mean": ..., "std": ...}}``.

    Returns:
        Nested dict mapping feature names to stat-name → array dicts.
    """
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for flat_key, array in raw.items():
        if "/" not in flat_key:
            continue
        feature, stat_name = flat_key.rsplit("/", maxsplit=1)
        grouped.setdefault(feature, {})[stat_name] = array
    return grouped


def _normalize(
    tensor: np.ndarray,
    stats: dict[str, np.ndarray],
    mode: str,
    *,
    degenerate: str = "eps",
    clip: bool = False,
) -> np.ndarray:
    """Apply forward normalization to a single tensor.

    Returns:
        Normalized array.

    Raises:
        ValueError: If any stats array contains NaN or Inf.
    """
    transformed = tensor
    lower = upper = None
    if mode == "mean_std":
        mean = stats["mean"]
        std = stats["std"]
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            msg = "mean_std stats contain NaN or Inf — the model artifact may be corrupted"
            raise ValueError(msg)
        transformed = (tensor - mean) / (std + _EPS)

    elif mode == "min_max":
        min_val = stats["min"]
        max_val = stats["max"]
        if not np.all(np.isfinite(min_val)) or not np.all(np.isfinite(max_val)):
            msg = "min_max stats contain NaN or Inf — the model artifact may be corrupted"
            raise ValueError(msg)
        denom = max_val - min_val + _EPS
        transformed = 2.0 * (tensor - min_val) / denom - 1.0
        lower, upper = min_val, max_val

    elif mode == "quantiles":
        q01 = stats["q01"]
        q99 = stats["q99"]
        if not np.all(np.isfinite(q01)) or not np.all(np.isfinite(q99)):
            msg = "quantiles stats contain NaN or Inf — the model artifact may be corrupted"
            raise ValueError(msg)
        denom = q99 - q01
        denom = np.where(denom == 0, _EPS, denom)
        transformed = 2.0 * (tensor - q01) / denom - 1.0
        lower, upper = q01, q99

    if lower is not None and upper is not None:
        if clip:
            transformed = np.clip(transformed, -1.0, 1.0)
        if degenerate == "zero":
            transformed = np.where(np.isclose(upper, lower), 0.0, transformed)

    mask = stats.get("mask")
    return np.where(mask.astype(np.bool_), transformed, tensor) if mask is not None else transformed
