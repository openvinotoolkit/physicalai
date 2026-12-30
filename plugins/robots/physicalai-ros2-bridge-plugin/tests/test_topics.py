# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from roslibpy.event_emitter import EventEmitterMixin

from physicalai_ros2_bridge_plugin._topics import ManagedTopic


class _Ros(EventEmitterMixin):
    """Real roslibpy event semantics with a manually driven transport."""

    def __init__(self) -> None:
        super().__init__()
        self.factory = self
        self.is_connected = True
        self.messages: list[dict[str, Any]] = []
        self.timers: list[Callable[[], None]] = []
        self._id = 0

    @property
    def id_counter(self) -> int:
        self._id += 1
        return self._id

    def on_ready(self, callback: Callable[..., Any]) -> None:
        if self.is_connected:
            callback(self)
        else:
            self.once("ready", callback)

    def send_ros_message(self, message: dict[str, Any]) -> None:
        self.messages.append(dict(message))

    def send_on_ready(self, message: dict[str, Any]) -> None:
        self.on_ready(lambda proto: proto.send_ros_message(message))

    def call_later(self, delay: float, callback: Callable[[], None]) -> None:
        self.timers.append(callback)

    def lose_connection(self) -> None:
        self.is_connected = False
        self.emit("close", self)

    def run_timers(self) -> None:
        callbacks, self.timers = self.timers, []
        for callback in callbacks:
            callback()

    def recover(self) -> None:
        self.is_connected = True
        self.emit("ready", self)


@pytest.mark.parametrize("publisher", [False, True])
@pytest.mark.parametrize("timer_already_fired", [False, True])
def test_release_cancels_delayed_and_queued_registrations(publisher: bool, timer_already_fired: bool) -> None:
    ros = _Ros()
    topic = ManagedTopic(ros, "/test", "std_msgs/String")
    callback = lambda message: None
    if publisher:
        topic.advertise()
        release = topic.unadvertise
        operation = "advertise"
    else:
        topic.subscribe(callback)
        release = topic.unsubscribe
        operation = "subscribe"

    ros.lose_connection()
    assert len(ros.timers) == 1
    if timer_already_fired:
        ros.run_timers()
        assert len(ros.listeners("ready")) == 1
    release()
    release()
    assert ros.listeners("close") == []
    assert ros.listeners("/test") == []
    # Only an unsubscribe/unadvertise message is allowed to wait for recovery.
    assert len(ros.listeners("ready")) == 1
    ros.run_timers()
    ros.recover()
    assert [message["op"] for message in ros.messages] == [operation, f"un{operation}"]
    assert ros.listeners("ready") == []


def test_recovery_reuses_one_topic_and_one_message_callback() -> None:
    ros = _Ros()
    received = []
    topic = ManagedTopic(ros, "/test", "std_msgs/String")
    topic.subscribe(received.append)
    for _ in range(3):
        ros.lose_connection()
        ros.run_timers()
        ros.recover()
        assert len(ros.listeners("/test")) == 1
        assert len(ros.listeners("close")) == 1
    ros.emit("/test", {"data": "one delivery"})
    assert received == [{"data": "one delivery"}]
    assert len(ros.messages) == 4
    assert len({message["id"] for message in ros.messages}) == 1
    topic.unsubscribe()


def test_unsubscribe_preserves_other_users_of_borrowed_client() -> None:
    ros = _Ros()
    received = []
    first = ManagedTopic(ros, "/test", "std_msgs/String")
    second = ManagedTopic(ros, "/test", "std_msgs/String")
    first.subscribe(lambda message: None)
    second.subscribe(received.append)
    first.unsubscribe()
    ros.emit("/test", {"data": "still subscribed"})
    assert received == [{"data": "still subscribed"}]
    assert len(ros.listeners("/test")) == 1
    assert len(ros.listeners("close")) == 1
    second.unsubscribe()
    assert ros.listeners("/test") == []


def test_late_close_callback_cannot_restore_a_released_topic() -> None:
    ros = _Ros()
    topic = ManagedTopic(ros, "/test", "std_msgs/String")
    topic.subscribe(lambda message: None)
    (close_callback,) = ros.listeners("close")
    topic.unsubscribe()
    # The event emitter can have snapshotted this callback before its removal.
    ros.is_connected = False
    close_callback(ros)
    ros.run_timers()
    ros.recover()
    assert [message["op"] for message in ros.messages] == ["subscribe", "unsubscribe"]
