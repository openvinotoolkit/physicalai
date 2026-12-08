# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prepare locked Python environments and launch trusted process sessions and RPC workers.

This package uses only the Python standard library and the ``uv``/``git``
executables (``uv`` from the ``uv`` Python package when it is installed). It
does not import other ``physicalai`` packages; ``numpy`` is imported lazily only
when a :class:`Worker` frame carries array buffers.
"""

from ._accelerator import canonical_accelerator, resolve_accelerator
from ._environment import (
    PreparedEnvironment,
    Provider,
    UvProvider,
    environment_record,
    list_prepared,
    locked_version,
    prepare,
    remove_prepared,
    require_environment,
)
from ._runner import ExternalInterpreter, Session, run, start
from ._sources import (
    BundledPatches,
    BundledProject,
    GitProject,
    PatchFile,
    PatchSeries,
    ProjectSource,
    PublishedPatches,
)
from ._types import Environment, SyncProfile
from ._worker import (
    ProtocolError,
    Worker,
    WorkerCancelledError,
    WorkerError,
    WorkerProtocolError,
    call,
    run_command,
    run_handler,
)

__all__ = [
    "BundledPatches",
    "BundledProject",
    "Environment",
    "ExternalInterpreter",
    "GitProject",
    "PatchFile",
    "PatchSeries",
    "PreparedEnvironment",
    "ProjectSource",
    "ProtocolError",
    "Provider",
    "PublishedPatches",
    "Session",
    "SyncProfile",
    "UvProvider",
    "Worker",
    "WorkerCancelledError",
    "WorkerError",
    "WorkerProtocolError",
    "call",
    "canonical_accelerator",
    "environment_record",
    "list_prepared",
    "locked_version",
    "prepare",
    "remove_prepared",
    "require_environment",
    "resolve_accelerator",
    "run",
    "run_command",
    "run_handler",
    "start",
]
