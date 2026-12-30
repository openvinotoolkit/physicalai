from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from physicalai_ros2_bridge_plugin import RosRobot as RosRobotType


class _FakeRos:
    def __init__(self) -> None:
        self.is_connected = False
        self.terminated = False

    def run(self, timeout: float | None = None) -> None:
        self.is_connected = True

    def terminate(self) -> None:
        self.terminated = True
        self.is_connected = False


class _FakeTopic:
    instances: ClassVar[list[_FakeTopic]] = []

    def __init__(self, ros: _FakeRos, name: str, message_type: str) -> None:
        self.ros = ros
        self.name = name
        self.message_type = message_type
        self.callback: Callable[[dict[str, Any]], None] | None = None
        self.advertised = False
        self.published: list[dict[str, Any]] = []
        _FakeTopic.instances.append(self)

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self.callback = callback

    def unsubscribe(self) -> None:
        self.callback = None

    def advertise(self) -> None:
        self.advertised = True

    def unadvertise(self) -> None:
        self.advertised = False

    def publish(self, message: dict[str, Any]) -> None:
        self.published.append(message)


@pytest.fixture
def fake_topics(monkeypatch: pytest.MonkeyPatch) -> list[_FakeTopic]:
    import roslibpy
    from physicalai_ros2_bridge_plugin import _topics

    _FakeTopic.instances = []
    monkeypatch.setattr(_topics, "ManagedTopic", _FakeTopic)
    monkeypatch.setattr(roslibpy, "Message", dict)
    return _FakeTopic.instances


def _make_adapter(**kwargs: object) -> RosRobotType:
    from physicalai_ros2_bridge_plugin import RosRobot

    return RosRobot(["joint_1", "joint_2"], ros=_FakeRos(), **kwargs)


def test_invalid_role_raises() -> None:
    from physicalai_ros2_bridge_plugin import RosRobot

    with pytest.raises(ValueError, match="Invalid role"):
        RosRobot(["joint_1"], role="observer", ros=_FakeRos())


def test_invalid_command_message_type_raises() -> None:
    from physicalai_ros2_bridge_plugin import RosRobot

    with pytest.raises(ValueError, match="Invalid command_message_type"):
        RosRobot(["joint_1"], command_message_type="std_msgs/String", ros=_FakeRos())


def test_empty_joint_order_raises() -> None:
    from physicalai_ros2_bridge_plugin import RosRobot

    with pytest.raises(ValueError, match="at least one joint name"):
        RosRobot([], ros=_FakeRos())


def test_connect_sets_up_topics_and_is_idempotent(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    adapter.connect()

    assert adapter.is_connected()
    assert len(fake_topics) == 2
    subscriber, publisher = fake_topics
    assert subscriber.name == "/joint_states"
    assert subscriber.message_type == "sensor_msgs/JointState"
    assert subscriber.callback is not None
    assert publisher.message_type == "trajectory_msgs/JointTrajectory"
    assert publisher.advertised


def test_get_observation_orders_joints_and_collects_sensor_data(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    subscriber = fake_topics[0]
    subscriber.callback({
        "name": ["joint_2", "joint_1"],
        "position": [2.0, 1.0],
        "velocity": [0.2, 0.1],
    })

    observation = adapter.get_observation()

    assert np.allclose(observation.joint_positions, [1.0, 2.0])
    assert np.allclose(observation.state, [1.0, 2.0])
    assert observation.sensor_data is not None
    assert np.allclose(observation.sensor_data["velocity"], [0.1, 0.2])
    assert "effort" not in observation.sensor_data


def test_get_observation_missing_joint_raises(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    fake_topics[0].callback({"name": ["joint_1"], "position": [1.0]})

    with pytest.raises(KeyError, match="joint_2"):
        adapter.get_observation()


def test_get_observation_times_out_without_messages(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter(observation_timeout=0.05)
    adapter.connect()

    with pytest.raises(RuntimeError, match="No message received"):
        adapter.get_observation()


def test_get_observation_requires_connection() -> None:
    adapter = _make_adapter()

    with pytest.raises(RuntimeError, match="Not connected"):
        adapter.get_observation()


def test_send_action_publishes_joint_trajectory(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()

    adapter.send_action(np.array([0.5, -0.25], dtype=np.float32), goal_time=1.5)

    (message,) = fake_topics[1].published
    assert message["joint_names"] == ["joint_1", "joint_2"]
    (point,) = message["points"]
    assert point["positions"] == pytest.approx([0.5, -0.25])
    assert point["time_from_start"] == {"sec": 1, "nanosec": 500_000_000}


def test_send_action_publishes_float64_multi_array(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter(command_message_type="std_msgs/Float64MultiArray")
    adapter.connect()

    adapter.send_action(np.array([0.5, -0.25], dtype=np.float32))

    (message,) = fake_topics[1].published
    assert message["data"] == pytest.approx([0.5, -0.25])


def test_send_action_rejects_wrong_shape(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()

    with pytest.raises(ValueError, match="Expected action shape"):
        adapter.send_action(np.zeros(3, dtype=np.float32))


def test_send_action_rejected_for_leader(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter(role="leader")
    adapter.connect()

    with pytest.raises(RuntimeError, match="leader arm"):
        adapter.send_action(np.zeros(2, dtype=np.float32))


def test_disconnect_tears_down_topics(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    adapter.disconnect()
    adapter.disconnect()

    subscriber, publisher = fake_topics
    assert subscriber.callback is None
    assert not publisher.advertised
    assert not adapter.is_connected()


def test_leader_never_advertises_commands(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter(role="leader")
    adapter.connect()
    assert len(fake_topics) == 1
    assert not fake_topics[0].advertised


def test_transport_loss_is_reported(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    adapter.ros.is_connected = False
    assert not adapter.is_connected()
    with pytest.raises(RuntimeError, match="Not connected"):
        adapter.send_action(np.zeros(2))


def test_disconnect_preserves_borrowed_client(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    adapter.disconnect()
    assert adapter.ros.is_connected
    assert not adapter.ros.terminated
    adapter.connect()
    assert adapter.is_connected()


def test_disconnect_holds_observed_position(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    fake_topics[0].callback({"name": ["joint_1", "joint_2"], "position": [1.0, 2.0]})
    adapter.disconnect()
    assert fake_topics[1].published[-1]["points"][0]["positions"] == [1.0, 2.0]


@pytest.mark.parametrize("action,goal_time", [
    ([float("nan"), 0], 0.1), ([0, float("inf")], 0.1), ([0, 0], float("nan")), ([0, 0], -1),
])
def test_invalid_command_is_not_published(
    fake_topics: list[_FakeTopic], action: list[float], goal_time: float
) -> None:
    adapter = _make_adapter()
    adapter.connect()
    with pytest.raises(ValueError):
        adapter.send_action(np.array(action), goal_time=goal_time)
    assert fake_topics[1].published == []


def test_trajectory_duration_normalizes_nanosecond_rollover(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    adapter.send_action(np.zeros(2), goal_time=0.9999999999)
    assert fake_topics[1].published[-1]["points"][0]["time_from_start"] == {"sec": 1, "nanosec": 0}


def test_failed_subscription_cleans_up(fake_topics: list[_FakeTopic], monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: _FakeTopic, callback: Callable[[dict[str, Any]], None]) -> None:
        raise RuntimeError("subscription failed")

    monkeypatch.setattr(_FakeTopic, "subscribe", fail)
    adapter = _make_adapter()
    with pytest.raises(RuntimeError, match="subscription failed"):
        adapter.connect()
    assert not adapter.is_connected()
    assert adapter._state_subscriber is None


def test_stale_state_is_not_reused(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter(observation_timeout=0.05)
    adapter.connect()
    fake_topics[0].callback({"name": ["joint_1", "joint_2"], "position": [1, 2]})
    adapter._state_timestamp -= 1.0
    with pytest.raises(RuntimeError, match="stale"):
        adapter.get_observation()


def test_connect_during_transport_loss_reuses_topics(fake_topics: list[_FakeTopic]) -> None:
    adapter = _make_adapter()
    adapter.connect()
    subscriber, publisher = fake_topics
    adapter.ros.is_connected = False
    adapter.connect()
    assert adapter.is_connected()
    assert fake_topics == [subscriber, publisher]
    assert adapter._state_subscriber is subscriber
    assert adapter._command_publisher is publisher
    adapter.disconnect()
    assert subscriber.callback is None
    assert not publisher.advertised
