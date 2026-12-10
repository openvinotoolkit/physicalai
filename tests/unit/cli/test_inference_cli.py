# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the physicalai inference CLI subcommands."""

from __future__ import annotations

import errno

import pytest

from physicalai.cli import inference
from physicalai.transport._zenoh import derive_port


def test_port_prints_model_derived_port(capsys) -> None:  # noqa: ANN001
    parser = inference.build_parser()
    cfg = parser.parse_args(["port", "pi05"])

    assert inference._dispatch(parser, cfg) == 0  # noqa: SLF001
    assert capsys.readouterr().out.strip() == str(derive_port("inference", "pi05"))


@pytest.mark.parametrize(
    ("name", "expected_port"),
    [("so101-act", 31339), ("cell1-act", 20212), ("cell2-pi05", 37278)],
)
def test_port_matches_reference_values(name: str, expected_port: int, capsys) -> None:  # noqa: ANN001
    parser = inference.build_parser()
    cfg = parser.parse_args(["port", name])

    assert inference._dispatch(parser, cfg) == 0  # noqa: SLF001
    assert capsys.readouterr().out.strip() == str(expected_port)


def test_serve_parser_accepts_required_name_and_export_source() -> None:
    cfg = inference.build_parser().parse_args([
        "serve",
        "--name=pi05",
        "--export-dir=/models/pi05",
        "--policy-name=pi05",
        "--backend=openvino",
        "--device=GPU",
        "--host=127.0.0.1",
        "--port=12345",
    ])

    assert cfg.subcommand == "serve"
    assert cfg.serve.name == "pi05"
    assert cfg.serve.export_dir.as_posix() == "/models/pi05"
    assert cfg.serve.policy_name == "pi05"
    assert cfg.serve.device == "GPU"
    assert cfg.serve.host == "127.0.0.1"
    assert cfg.serve.port == 12345


def test_serve_forwards_hub_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import physicalai.inference as inference_package
    import physicalai.inference.remote as remote_package

    captured: dict[str, object] = {}

    class _ModelLoader:
        @classmethod
        def from_pretrained(cls, hub_id: str, **kwargs: object) -> object:
            captured["hub_id"] = hub_id
            captured.update(kwargs)
            return object()

    class _Server:
        host = "127.0.0.1"
        port = 12345

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def serve_forever(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(inference_package, "InferenceModel", _ModelLoader)
    monkeypatch.setattr(remote_package, "InferenceServer", _Server)
    parser = inference.build_parser()
    cfg = parser.parse_args([
        "serve",
        "--name=pi05",
        "--hub-id=ORG/REPO",
        "--revision=0123456789abcdef0123456789abcdef01234567",
    ])

    assert inference._dispatch(parser, cfg) == 0  # noqa: SLF001
    assert captured["hub_id"] == "ORG/REPO"
    assert captured["revision"] == "0123456789abcdef0123456789abcdef01234567"


def test_serve_defaults_to_loopback_and_a_name_derived_port() -> None:
    cfg = inference.build_parser().parse_args([
        "serve", "--name=pi05", "--export-dir=/models/pi05", "--allow-all-interfaces",
    ])

    assert cfg.serve.host == "127.0.0.1"
    assert cfg.serve.port is None


def test_serve_rejects_public_endpoint_options() -> None:
    for option in ("--listen", "--endpoint"):
        with pytest.raises(SystemExit):
            inference.build_parser().parse_args([
                "serve", "--name=pi05", "--export-dir=/models/pi05", option, "tcp/127.0.0.1:12345",
            ])


def test_serve_requires_name_and_exactly_one_model_source() -> None:
    parser = inference.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--export-dir=/models/pi05"])
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--name=pi05"])
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--name=pi05", "--export-dir=/models/pi05", "--hub-id=repo/pi05"])


def test_serve_port_conflict_returns_nonzero_without_fallback(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # noqa: ANN001
    import physicalai.inference as inference_package
    import physicalai.inference.remote as remote_package

    class _Model:
        def __init__(self, **_kwargs: object) -> None:
            self.policy_name = "pi05"

    class _Server:
        def __init__(self, _model: object, _name: str, *, host: str, port: int, **_kwargs: object) -> None:
            self.host = host
            self.port = port
            self.start_count = 0

        def start(self) -> None:
            self.start_count += 1
            raise OSError(errno.EADDRINUSE, "Address already in use")

        def stop(self) -> None:
            pass

    monkeypatch.setattr(inference_package, "InferenceModel", _Model)
    monkeypatch.setattr(remote_package, "InferenceServer", _Server)
    parser = inference.build_parser()
    cfg = parser.parse_args(["serve", "--name", "pi05", "--export-dir", "/models/pi05", "--port", "23456"])

    assert inference._dispatch(parser, cfg) == 1  # noqa: SLF001
    assert capsys.readouterr().err.strip() == "port 23456 in use — choose another --name or --port"


def test_serve_accepts_plugin_backend_discovered_via_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal
    from types import SimpleNamespace

    import physicalai.inference as inference_package
    import physicalai.inference.adapters._discovery as discovery_module
    import physicalai.inference.adapters.registry as registry_module
    import physicalai.inference.remote as remote_package

    plugin_registry = registry_module.RuntimeAdapterRegistry()
    plugin_registry.register_lazy_module("onnx", "physicalai.inference.adapters.onnx", extensions=(".onnx",))
    fake_ep = SimpleNamespace(
        name="lerobot",
        load=lambda: lambda reg: reg.register_lazy_module(
            "lerobot_native",
            "fake.lerobot.adapter",
            extensions=(".lerobot",),
        ),
    )
    monkeypatch.setattr(discovery_module, "adapter_registry", plugin_registry)
    monkeypatch.setattr(registry_module, "adapter_registry", plugin_registry)
    monkeypatch.setattr(discovery_module, "entry_points", lambda *, group: [fake_ep] if group == discovery_module.ENTRY_POINT_GROUP else [])
    discovery_module._load_external_adapters()  # noqa: SLF001

    events: list[str] = []

    class _Model:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def close(self) -> None:
            events.append("model.close")

    class _Server:
        host = "127.0.0.1"
        port = 12345

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            events.append("server.start")

        def serve_forever(self) -> None:
            events.append("server.serve_forever")
            signal.raise_signal(signal.SIGTERM)

        def stop(self) -> None:
            events.append("server.stop")

    monkeypatch.setattr(inference_package, "InferenceModel", _Model)
    monkeypatch.setattr(remote_package, "InferenceServer", _Server)
    monkeypatch.setattr(inference_package.adapters, "adapter_registry", plugin_registry)

    parser = inference.build_parser()
    cfg = parser.parse_args([
        "serve",
        "--name=lerobot-so101",
        "--export-dir=/models/lerobot",
        "--backend=lerobot_native",
    ])

    assert cfg.serve.backend == "lerobot_native"
    assert inference._dispatch(parser, cfg) == 0  # noqa: SLF001
    assert events.index("server.stop") < events.index("model.close")


def test_serve_rejects_unknown_backend_before_loading_model(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # noqa: ANN001
    import physicalai.inference as inference_package

    class _FailIfLoaded:
        def __init__(self, **_kwargs: object) -> None:
            raise AssertionError("InferenceModel must not be constructed for invalid backend")

        @classmethod
        def from_pretrained(cls, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("from_pretrained must not run for invalid backend")

    monkeypatch.setattr(inference_package, "InferenceModel", _FailIfLoaded)
    parser = inference.build_parser()
    cfg = parser.parse_args([
        "serve",
        "--name=pi05",
        "--hub-id=ORG/REPO",
        "--backend=nonexistent_backend",
    ])

    with pytest.raises(SystemExit) as exc:
        inference._dispatch(parser, cfg)  # noqa: SLF001
    assert exc.value.code == 2
    assert "nonexistent_backend" in capsys.readouterr().err

    with pytest.raises(ValueError, match="nonexistent_backend"):
        inference._serve(cfg.serve)  # noqa: SLF001


@pytest.mark.parametrize("failure_mode", ["normal", "start_error", "stop_error", "close_error"])
def test_serve_closes_model_after_server_stop_and_protects_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    import physicalai.inference as inference_package
    import physicalai.inference.remote as remote_package

    events: list[str] = []

    class _Model:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def close(self) -> None:
            events.append("model.close")
            if failure_mode == "close_error":
                msg = "worker cleanup error"
                raise RuntimeError(msg)

    class _Server:
        host = "127.0.0.1"
        port = 12345

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            events.append("server.start")
            if failure_mode == "start_error":
                msg = "startup failed"
                raise RuntimeError(msg)

        def serve_forever(self) -> None:
            events.append("server.serve_forever")

        def stop(self) -> None:
            events.append("server.stop")
            if failure_mode == "stop_error":
                msg = "stop failed"
                raise RuntimeError(msg)

    monkeypatch.setattr(inference_package, "InferenceModel", _Model)
    monkeypatch.setattr(remote_package, "InferenceServer", _Server)

    parser = inference.build_parser()
    cfg = parser.parse_args(["serve", "--name=pi05", "--export-dir=/models/pi05"])
    exit_code = inference._dispatch(parser, cfg)  # noqa: SLF001

    assert exit_code == (1 if failure_mode == "start_error" else 0)
    assert "server.stop" in events
    assert "model.close" in events
    assert events.index("server.stop") < events.index("model.close")
