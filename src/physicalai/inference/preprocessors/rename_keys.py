# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Key-remapping observation preprocessor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from typing_extensions import override

from physicalai.inference.preprocessors.base import Preprocessor

if TYPE_CHECKING:
    from collections.abc import Mapping


class RenameKeysPreprocessor(Preprocessor):
    """Rename observation dictionary keys without mutating the input dict.

    Args:
        mapping: Mapping of ``source_key -> target_key``.
    """

    def __init__(self, mapping: Mapping[str, str]) -> None:
        """Configure the key mapping."""
        self.mapping = dict(mapping)

    @override
    def __call__(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return a shallow copy of *inputs* with mapped keys renamed."""
        return {self.mapping.get(key, key): value for key, value in inputs.items()}

    def __repr__(self) -> str:
        """Return string representation of the preprocessor."""
        return f"{self.__class__.__name__}(mapping={self.mapping!r})"


__all__ = ["RenameKeysPreprocessor"]
