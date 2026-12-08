# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pickle-free framed messages shared by the host and isolated workers.

A frame is ``MAGIC (4B) | header_len (uint32 BE) | UTF-8 JSON header | raw array buffers``.
The JSON header carries the message body with NumPy arrays replaced by indexed
placeholders. Only fixed-size numeric and boolean dtypes are allowed, so
decoding a frame never executes peer-controlled code.

This module runs on both sides of the process boundary (Python 3.10+ workers
and Python 3.11+ hosts) and stays pure standard library whenever messages carry
no arrays: ``numpy`` is checked via ``sys.modules`` on encode and imported
lazily on decode only when a frame includes raw array buffers.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from typing import TYPE_CHECKING, Any, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Mapping

MAGIC = b"PAI1"
PROTOCOL_VERSION = 1
_PREFIX = struct.Struct(">4sI")
_ARRAY_KEY = "__ndarray__"
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024 * 1024
_ALLOWED_DTYPES = frozenset({
    "|b1",
    "|u1",
    "|i1",
    "<u2",
    "<i2",
    "<u4",
    "<i4",
    "<u8",
    "<i8",
    "<f2",
    "<f4",
    "<f8",
})


class ProtocolError(RuntimeError):
    """Raised when a frame is malformed or contains a disallowed value."""


def encode(message: Mapping[str, Any]) -> bytes:
    """Serialize *message* into one framed packet.

    Args:
        message: JSON-compatible mapping that may contain NumPy arrays and scalars.

    Returns:
        Encoded frame bytes.

    Raises:
        ProtocolError: If *message* contains a disallowed value or exceeds size limits.
    """
    buffers: list[bytes] = []
    body = _pack(dict(message), buffers)
    sizes = [len(buf) for buf in buffers]
    try:
        encoded = json.dumps({"body": body, "sizes": sizes}, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except ValueError as exc:
        msg = f"Message contains non-JSON-compliant value: {exc}"
        raise ProtocolError(msg) from exc
    if len(encoded) > _MAX_HEADER_BYTES or sum(sizes) > _MAX_PAYLOAD_BYTES:
        msg = "Frame exceeds the protocol size limit."
        raise ProtocolError(msg)
    return b"".join([_PREFIX.pack(MAGIC, len(encoded)), encoded, *buffers])


def write_frame(stream: BinaryIO, message: Mapping[str, Any]) -> None:
    """Write one frame to *stream* and flush it."""
    stream.write(encode(message))
    stream.flush()


def read_frame(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one frame from *stream*.

    Args:
        stream: Binary input stream.

    Returns:
        The decoded message dict, or ``None`` when the peer closed the stream
        cleanly between frames.

    Raises:
        ProtocolError: If the frame is malformed or truncated mid-frame.
    """
    first = stream.read(1)
    if not first:
        return None
    magic, header_size = _PREFIX.unpack(first + _read_exact(stream, _PREFIX.size - 1))
    if magic != MAGIC or header_size > _MAX_HEADER_BYTES:
        msg = "Invalid frame prefix."
        raise ProtocolError(msg)
    try:
        header = json.loads(_read_exact(stream, header_size).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = "Frame header is not valid JSON."
        raise ProtocolError(msg) from exc
    sizes = header.get("sizes") if isinstance(header, dict) else None
    if not isinstance(sizes, list) or not all(
        isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in sizes
    ):
        msg = "Frame header must be an object with a list of non-negative buffer sizes."
        raise ProtocolError(msg)
    if sum(sizes) > _MAX_PAYLOAD_BYTES:
        msg = "Frame payload exceeds the protocol limit."
        raise ProtocolError(msg)
    buffers = [_read_exact(stream, size) for size in sizes]
    body = _unpack(header.get("body"), buffers)
    if not isinstance(body, dict):
        msg = "Frame body must be an object."
        raise ProtocolError(msg)
    return body


def _pack(value: Any, buffers: list[bytes]) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - JSON-shaped wire values.
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        packed: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or key == _ARRAY_KEY:
                msg = f"Invalid message key {key!r}."
                raise ProtocolError(msg)
            packed[key] = _pack(item, buffers)
        return packed
    if isinstance(value, (list, tuple)):
        return [_pack(item, buffers) for item in value]
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        if isinstance(value, numpy.ndarray):
            array = value if value.flags["C_CONTIGUOUS"] else numpy.ascontiguousarray(value).reshape(value.shape)
            if array.dtype.byteorder == ">":
                array = array.astype(array.dtype.newbyteorder("<"))
            dtype_str = array.dtype.str
            if dtype_str not in _ALLOWED_DTYPES:
                msg = f"Arrays of dtype {array.dtype} cannot cross the worker boundary."
                raise ProtocolError(msg)
            buffers.append(array.tobytes())
            return {_ARRAY_KEY: len(buffers) - 1, "dtype": dtype_str, "shape": list(array.shape)}
        if isinstance(value, numpy.generic):
            return value.item()
    msg = f"Values of type {type(value).__name__} cannot cross the worker boundary."
    raise ProtocolError(msg)


def _unpack(value: Any, buffers: list[bytes]) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - JSON-shaped wire values.
    if isinstance(value, dict):
        if _ARRAY_KEY in value:
            return _decode_array(value, buffers)
        return {key: _unpack(item, buffers) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item, buffers) for item in value]
    return value


def _decode_array(spec: dict[str, Any], buffers: list[bytes]) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - lazy numpy ndarray.
    index = spec.get(_ARRAY_KEY)
    dtype_str = spec.get("dtype")
    shape = spec.get("shape")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(buffers):
        msg = "Array placeholder references a missing buffer."
        raise ProtocolError(msg)
    if dtype_str not in _ALLOWED_DTYPES:
        msg = f"Disallowed array dtype {dtype_str!r}."
        raise ProtocolError(msg)
    if not isinstance(shape, list) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
    ):
        msg = "Array shape must be a list of non-negative integers."
        raise ProtocolError(msg)
    import numpy as np  # noqa: PLC0415  # ruff: ignore[noqa-comments] - imported lazily only for array frames.

    dtype = np.dtype(dtype_str)
    expected = math.prod(shape) if shape else 1
    raw = buffers[index]
    if len(raw) != expected * dtype.itemsize:
        msg = (
            f"Array buffer holds {len(raw)} bytes, but shape {shape} and dtype {dtype_str} "
            f"need {expected * dtype.itemsize}."
        )
        raise ProtocolError(msg)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            msg = "Peer closed the stream in the middle of a frame."
            raise ProtocolError(msg)
        chunks.extend(chunk)
    return bytes(chunks)


__all__ = ["MAGIC", "PROTOCOL_VERSION", "ProtocolError", "encode", "read_frame", "write_frame"]
