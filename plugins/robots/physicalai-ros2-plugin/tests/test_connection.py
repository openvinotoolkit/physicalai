# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest

from physicalai_ros2_plugin import RosRobot


class _Client:
    def __init__(self, *, host: str, port: int) -> None:
        self.is_connected = False
        self.close_count = 0

    def run(self, timeout: float) -> None:
        self.is_connected = True

    def close(self) -> None:
        self.close_count += 1
        self.is_connected = False


def test_client_is_lazy_and_owned_client_can_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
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
