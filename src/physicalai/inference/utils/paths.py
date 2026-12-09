# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib path containment helpers for validating artifact files and folders."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal


def _check_no_symlinks(root_resolved: Path, rel_path: Path, root: Path, rel_str: str) -> None:
    if ".." in rel_path.parts:
        msg = f"Relative path {rel_str!r} must not contain '..'."
        raise ValueError(msg)
    current = root_resolved
    for part in rel_path.parts:
        current /= part
        if current.is_symlink():
            msg = f"Symbolic link is not allowed inside {root}: {rel_str!r}."
            raise ValueError(msg)


def _check_kind(resolved: Path, kind: Literal["file", "dir", "any"], root: Path, rel_str: str) -> None:
    if kind == "file":
        if not resolved.is_file():
            msg = f"Expected file does not exist inside {root}: {rel_str!r}."
            raise ValueError(msg)
    elif kind == "dir":
        if not resolved.is_dir():
            msg = f"Expected directory does not exist inside {root}: {rel_str!r}."
            raise ValueError(msg)
    elif kind == "any":
        if not resolved.exists():
            msg = f"Path does not exist inside {root}: {rel_str!r}."
            raise ValueError(msg)
    else:
        msg = f"Invalid kind {kind!r}; expected 'file', 'dir', or 'any'."
        raise ValueError(msg)


def contained_path(
    root: Path,
    relative: str | Path,
    *,
    kind: Literal["file", "dir", "any"] = "any",
    allow_symlinks: bool = False,
) -> Path:
    """Resolve *relative* inside *root*, rejecting escapes, missing targets, and symlinks.

    Args:
        root: Trusted base directory that must contain the resolved target.
        relative: Non-empty relative path inside *root*.
        kind: Required filesystem entry kind (``"file"``, ``"dir"``, or ``"any"``).
        allow_symlinks: When ``False`` (default), reject any symbolic link along *relative*.

    Returns:
        The resolved absolute :class:`~pathlib.Path` inside *root*.

    Raises:
        ValueError: If *relative* is invalid, escapes *root*, traverses a disallowed symlink,
            or does not exist with the requested *kind*.
    """
    if not isinstance(relative, (str, os.PathLike)):
        msg = f"Contained paths must be non-empty relative paths, got {relative!r}."
        raise ValueError(msg)  # noqa: TRY004  # ruff: ignore[noqa-comments] - validates untrusted descriptor values.
    rel_str = os.fspath(relative)
    if not isinstance(rel_str, str) or not rel_str:
        msg = f"Contained paths must be non-empty relative paths, got {relative!r}."
        raise ValueError(msg)
    rel_path = Path(rel_str)
    if rel_path.is_absolute():
        msg = f"Contained paths must be relative, got {rel_str!r}."
        raise ValueError(msg)

    root_resolved = Path(root).resolve()
    resolved = (root_resolved / rel_path).resolve()
    if not resolved.is_relative_to(root_resolved):
        msg = f"Path {rel_str!r} escapes {root}."
        raise ValueError(msg)
    if not allow_symlinks:
        _check_no_symlinks(root_resolved, rel_path, root, rel_str)
    _check_kind(resolved, kind, root, rel_str)
    return resolved


__all__ = ["contained_path"]
