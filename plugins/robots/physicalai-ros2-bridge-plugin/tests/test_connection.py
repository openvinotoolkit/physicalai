# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from types import SimpleNamespace

import pytest

from physicalai_ros2_bridge_plugin import RosRobot


class _Client:
    def __init__(self, *, host: str, port: int, transport: str = "twisted") -> None:
        assert transport == "twisted"
        self.is_connected = False
        self.close_count = 0
        self.stop_count = 0
        self.clear_count = 0
        self.factory = SimpleNamespace(
            manager=SimpleNamespace(run=lambda: None),
            stopTrying=self.stop_retrying,
            remove_all_listeners=self.clear_listeners,
            connector=SimpleNamespace(disconnect=self.close),
        )

    def run(self, timeout: float) -> None:
        self.is_connected = True

    def close(self) -> None:
        self.close_count += 1
        self.is_connected = False

    def stop_retrying(self) -> None:
        self.stop_count += 1

    def clear_listeners(self) -> None:
        self.clear_count += 1


@pytest.fixture
def inline_reactor(monkeypatch: pytest.MonkeyPatch) -> None:
    from twisted.internet import reactor

    monkeypatch.setattr(reactor, "callFromThread", lambda callback: callback())


def test_client_is_lazy_and_owned_client_can_reconnect(monkeypatch: pytest.MonkeyPatch, inline_reactor: None) -> None:
    import roslibpy

    created = []

    def create(**kwargs: Any) -> _Client:
        client = _Client(**kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(roslibpy, "Ros", create)
    robot = RosRobot(["j"])
    assert created == []
    robot.disconnect()
    assert created == []
    robot._connect_ros()
    assert robot.ros.is_connected
    robot.disconnect()
    robot.disconnect()
    assert created[0].close_count == 1
    assert created[0].stop_count == 1
    robot._connect_ros()
    assert len(created) == 2
    assert robot.ros.is_connected
    robot.disconnect()


@pytest.mark.parametrize("kwargs", [
    {"host": ""}, {"host": "ws://localhost"}, {"port": 0}, {"port": 65536},
    {"connect_timeout": 0}, {"connect_timeout": float("nan")},
    {"observation_timeout": float("inf")}, {"joint_order": ["j", "j"]},
])
def test_invalid_constructor_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RosRobot(**{"joint_order": ["j"], **kwargs})


@pytest.mark.parametrize("raises", [False, True])
def test_connection_failure_reports_endpoint_and_preserves_cause(raises: bool) -> None:
    failure = TimeoutError("connection timed out")

    class _FailingClient(_Client):
        def run(self, timeout: float) -> None:
            if raises:
                raise failure

    robot = RosRobot(["j"], host="localhost", port=9091, ros=_FailingClient(host="localhost", port=9091))
    with pytest.raises(ConnectionError) as exc_info:
        robot._connect_ros()

    expected = "Failed to connect to rosbridge at localhost:9091"
    assert str(exc_info.value) == (f"{expected}: connection timed out" if raises else expected)
    assert exc_info.value.__cause__ is (failure if raises else None)
    assert not robot.is_connected()


def test_owned_disconnected_client_cancels_retries(inline_reactor: None) -> None:
    client = _Client(host="localhost", port=9090)
    robot = RosRobot(["j"])
    robot._ros = client
    robot.disconnect()
    assert client.stop_count == 1
    assert client.close_count == 1
    assert client.clear_count == 1
    assert robot._ros is None


def test_cleanup_on_reactor_thread_does_not_wait_for_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    from twisted.internet import reactor
    from twisted.python import threadable

    client = _Client(host="localhost", port=9090)
    robot = RosRobot(["j"])
    robot._ros = client
    monkeypatch.setattr(threadable, "isInIOThread", lambda: True)
    monkeypatch.setattr(reactor, "callFromThread", lambda callback: pytest.fail("Already on the reactor thread"))
    robot.disconnect()
    assert robot._ros is None
    assert client.stop_count == 1


def test_cancel_failure_retains_client_for_later_cleanup(inline_reactor: None) -> None:
    client = _Client(host="localhost", port=9090)
    robot = RosRobot(["j"])
    robot._ros = client

    def fail() -> None:
        raise RuntimeError("connector cancellation failed")

    client.factory.stopTrying = fail
    robot.disconnect()
    assert robot._ros is client
    client.factory.stopTrying = client.stop_retrying
    robot.disconnect()
    assert robot._ros is None


def test_real_twisted_factory_cancels_retry_and_initial_connector(
    monkeypatch: pytest.MonkeyPatch, inline_reactor: None
) -> None:
    import roslibpy
    from roslibpy.comm import comm_autobahn
    from twisted.internet.task import Clock

    connector = SimpleNamespace(state="connecting", disconnects=0)

    def disconnect() -> None:
        connector.disconnects += 1
        connector.state = "disconnected"

    connector.disconnect = disconnect
    connector.stopConnecting = lambda: None
    monkeypatch.setattr(comm_autobahn, "connectWS", lambda factory: connector)
    ros = roslibpy.Ros(host="localhost", port=9090, transport="twisted")
    ros.factory._manager = SimpleNamespace(run=lambda: None)
    clock = Clock()
    ros.factory.clock = clock
    ros.factory.retry(connector)
    assert len(clock.getDelayedCalls()) == 1
    robot = RosRobot(["j"])
    robot._ros = ros
    robot.disconnect()
    assert not clock.getDelayedCalls()
    assert not ros.factory.continueTrying
    assert connector.disconnects == 1
    assert not ros.factory.listeners("ready")
    assert robot._ros is None
