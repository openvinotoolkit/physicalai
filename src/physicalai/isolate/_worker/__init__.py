# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker package: host client, shared wire protocol, and child runner.

- ``host.py`` and ``__init__.py`` run on the host (Python 3.11+).
- ``__main__.py`` and ``protocol.py`` also execute inside isolated child
  environments (Python 3.10+) and must remain pure standard library, importing
  ``numpy`` lazily only when a binary frame actually carries array buffers.
"""

from .host import (
    Worker,
    WorkerCancelledError,
    WorkerError,
    WorkerProtocolError,
    call,
    run_command,
    run_handler,
)
from .protocol import ProtocolError

__all__ = [
    "ProtocolError",
    "Worker",
    "WorkerCancelledError",
    "WorkerError",
    "WorkerProtocolError",
    "call",
    "run_command",
    "run_handler",
]
