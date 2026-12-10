# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve and inspect remote inference endpoints."""

from __future__ import annotations

import errno
import ipaddress
import logging
import signal
import socket
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from jsonargparse import ArgumentParser

from physicalai.cli._spec import SubcommandSpec  # noqa: PLC2701
from physicalai.transport import derive_port, model_key_prefix

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType

    from jsonargparse import Namespace

    from physicalai.inference import InferenceModel

HELP = "Serve a policy over Zenoh or print its deterministic endpoint port."
_SERVE_HELP = "Load and serve an exported policy over Zenoh."
_PORT_HELP = "Print the deterministic Zenoh TCP port for a model name."
_HELP_TEMPLATE = """usage: {prog} {{serve,port}} ...

{description}

subcommands:
  serve   {serve_help}
  port    {port_help}

Run '{prog} serve --help' or '{prog} port --help' for subcommand options.
"""


def _build_serve_parser() -> ArgumentParser:
    parser = ArgumentParser(description=_SERVE_HELP)
    parser.add_argument("--name", required=True, help="Remote inference namespace name")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export-dir", type=Path, help="Exported inference model directory")
    source.add_argument("--hub-id", help="Hugging Face repository or local model path")
    parser.add_argument(
        "--revision",
        default=None,
        help="Hub revision; use a reviewed commit SHA for reproducible model loading",
    )
    parser.add_argument("--policy-name", default=None, help="Policy name; auto-detected from the export if omitted")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Inference backend ('auto' or a registered adapter name)",
    )
    parser.add_argument("--device", default="auto", help="Inference device")
    parser.add_argument("--host", default="127.0.0.1", help="Bind hostname or IP address (default: loopback)")
    parser.add_argument("--port", type=int, help="TCP port; otherwise derived from --name")
    parser.add_argument("--allow-all-interfaces", action="store_true", help="Allow wildcard binds (0.0.0.0 or ::)")
    parser.add_argument("--zenoh-config", type=Path, help="Replace the built-in Zenoh configuration")
    return parser


def _build_port_parser() -> ArgumentParser:
    parser = ArgumentParser(description=_PORT_HELP)
    parser.add_argument("name", help="Model namespace segment, e.g. pi05")
    return parser


def build_parser() -> ArgumentParser:
    """Build the nested ``physicalai inference`` parser.

    Returns:
        The parser containing the serve and port subcommands.
    """
    parser = ArgumentParser(prog="physicalai inference", description=HELP)
    subcommands = parser.add_subcommands(required=True)
    subcommands.add_subcommand("serve", _build_serve_parser(), help=_SERVE_HELP)
    subcommands.add_subcommand("port", _build_port_parser(), help=_PORT_HELP)
    return parser


def print_help(prog: str) -> None:
    """Print lightweight group help."""
    print(  # noqa: T201
        _HELP_TEMPLATE.format(
            prog=prog,
            description=HELP,
            serve_help=_SERVE_HELP,
            port_help=_PORT_HELP,
        )
    )


def _validate_backend(backend: str) -> None:
    from physicalai.inference.adapters import adapter_registry  # noqa: PLC0415

    valid_backends = {"auto", *adapter_registry.names()}
    if backend not in valid_backends:
        choices = ", ".join(sorted(valid_backends))
        msg = f"Invalid inference backend {backend!r}; expected one of: {choices}"
        raise ValueError(msg)


def _load_served_model(cfg: Namespace) -> InferenceModel:
    from physicalai.inference import InferenceModel  # noqa: PLC0415

    if cfg.export_dir is not None:
        return InferenceModel(
            export_dir=cfg.export_dir,
            policy_name=cfg.policy_name,
            backend=cfg.backend,
            device=cfg.device,
        )
    return InferenceModel.from_pretrained(
        cfg.hub_id,
        revision=cfg.revision,
        policy_name=cfg.policy_name,
        backend=cfg.backend,
        device=cfg.device,
    )


def _is_loopback_host(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _is_port_in_use(error: Exception) -> bool:
    message = str(error).lower()
    return (
        (isinstance(error, OSError) and error.errno == errno.EADDRINUSE)
        or "address already in use" in message
        or "eaddrinuse" in message
        or f"errno {errno.EADDRINUSE}" in message
    )


def _close_model(model: object, logger: logging.Logger) -> None:
    close_model = getattr(model, "close", None)
    if not callable(close_model):
        return
    try:
        close_model()
    except Exception:
        logger.exception("Failed to close inference model")


def _cleanup_serve(
    server: object | None,
    model: object,
    previous_handlers: dict[signal.Signals, Callable[[int, FrameType | None], object] | int | None],
    logger: logging.Logger,
) -> None:
    stop = getattr(server, "stop", None)
    if callable(stop):
        try:
            stop()
        except Exception:
            logger.exception("Failed to stop inference server")
    for signum, handler in previous_handlers.items():
        try:
            signal.signal(signum, handler)
        except Exception:
            logger.exception("Failed to restore signal handler for %s", signum)
    _close_model(model, logger)


def _serve(cfg: Namespace) -> int:
    from physicalai.inference.remote import InferenceServer  # noqa: PLC0415

    _validate_backend(cfg.backend)
    model_key_prefix(cfg.name)
    model = _load_served_model(cfg)
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    previous_handlers: dict[signal.Signals, Callable[[int, FrameType | None], object] | int | None] = {}
    server: InferenceServer | None = None

    def stop_server(_signum: int, _frame: object) -> None:
        if server is not None:
            server.stop()

    try:
        server = InferenceServer(
            model,
            cfg.name,
            host=cfg.host,
            port=cfg.port,
            allow_all_interfaces=cfg.allow_all_interfaces,
            zenoh_config=cfg.zenoh_config,
        )
        server.start()
        if _is_loopback_host(server.host):
            port = server.port
            logger.info("SSH tunnel: ssh -N -L %s:127.0.0.1:%s %s", port, port, socket.gethostname())
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, stop_server)
        server.serve_forever()
    except Exception as error:
        if _is_port_in_use(error):
            port = server.port if server is not None else cfg.port
            print(f"port {port} in use — choose another --name or --port", file=sys.stderr)  # noqa: T201
        else:
            logger.exception("Inference server failed")
        return 1
    finally:
        _cleanup_serve(server, model, previous_handlers, logger)
    return 0


def _port(cfg: Namespace) -> int:
    model_key_prefix(cfg.name)
    print(derive_port("inference", cfg.name))  # noqa: T201
    return 0


def _dispatch(parser: ArgumentParser, cfg: Namespace) -> int:
    if cfg.subcommand == "serve":
        try:
            _validate_backend(cfg.serve.backend)
        except ValueError as exc:
            parser.error(str(exc))
        return _serve(cfg.serve)
    if cfg.subcommand == "port":
        return _port(cfg.port)
    msg = f"unknown inference subcommand for {parser.prog}: {cfg.subcommand!r}"
    raise AssertionError(msg)


def register() -> SubcommandSpec:
    """Register ``physicalai inference`` with the CLI host.

    Returns:
        The inference subcommand registration record.
    """
    return SubcommandSpec(name="inference", parser=build_parser(), dispatch=_dispatch, help=HELP)
