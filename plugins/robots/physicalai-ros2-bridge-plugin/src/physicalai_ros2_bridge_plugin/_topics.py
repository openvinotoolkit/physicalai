# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Cancellable topic registrations for rosbridge recovery and shutdown.

Import this module only when connecting: roslibpy loads its transport SDK here.
The guarded callbacks compensate for Topic's uncancellable reconnect timers.
"""

from __future__ import annotations

import threading
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import roslibpy

if TYPE_CHECKING:
    from collections.abc import Callable


class ManagedTopic(roslibpy.Topic):
    """A topic whose pending registrations become inert on explicit release."""

    def __init__(self, ros: roslibpy.Ros, name: str, message_type: str) -> None:
        super().__init__(ros, name, message_type)
        self._registration_lock = threading.RLock()
        self._generation = 0
        self._pending_ready: set[Callable[..., Any]] = set()
        self._subscription_callback: Callable[[dict[str, Any]], None] | None = None

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Subscribe once, retaining the callback identity for scoped cleanup."""
        if self.is_subscribed:
            return
        self._subscription_callback = callback
        super().subscribe(callback)

    def _connect_topic(self, message: roslibpy.Message) -> None:
        self._connect_message = message
        self._send_registration(message, self._generation)
        self.ros.on("close", self._reconnect_topic)

    def _reconnect_topic(self, _proto: object) -> None:
        generation = self._generation
        message = self._connect_message
        self.ros.call_later(1, lambda: self._send_registration(message, generation))

    def _send_registration(self, message: roslibpy.Message, generation: int) -> None:
        with self._registration_lock:
            if generation != self._generation or message["id"] not in {self._subscribe_id, self._advertise_id}:
                return

        def send(proto: Any) -> Any:  # noqa: ANN401 - transport protocol types differ by backend
            with self._registration_lock:
                self._pending_ready.discard(send)
                if generation == self._generation and message["id"] in {self._subscribe_id, self._advertise_id}:
                    proto.send_ros_message(message)
            return proto

        # Do not hold our lock while calling the event emitter: it invokes ready
        # callbacks while holding its own lock, potentially on another thread.
        with self._registration_lock:
            self._pending_ready.add(send)
        self.ros.factory.on_ready(send)
        with self._registration_lock:
            cancelled = generation != self._generation
        if cancelled:
            with self._registration_lock:
                self._pending_ready.discard(send)
            self._remove_listener("ready", send)

    def _cancel_registrations(self) -> None:
        with self._registration_lock:
            self._generation += 1
            pending = list(self._pending_ready)
            self._pending_ready.clear()
        self._remove_listener("close", self._reconnect_topic)
        for callback in pending:
            self._remove_listener("ready", callback)

    def _remove_listener(self, event: str, callback: Callable[..., Any]) -> None:
        # A once("ready") handler can already have fired during cleanup.
        with suppress(KeyError):
            self.ros.off(event, callback)

    def unsubscribe(self) -> None:
        """Release only this subscription, including pending resubscriptions."""
        self._cancel_registrations()
        if not self.is_subscribed:
            return
        if self._subscription_callback is not None:
            self._remove_listener(self.name, self._subscription_callback)
        identifier = self._subscribe_id
        self._subscribe_id = None
        self._subscription_callback = None
        self.ros.send_on_ready(roslibpy.Message({"op": "unsubscribe", "id": identifier, "topic": self.name}))

    def unadvertise(self) -> None:
        """Release the publisher and invalidate pending re-advertisements."""
        self._cancel_registrations()
        if not self.is_advertised:
            return
        identifier = self._advertise_id
        self._advertise_id = None
        self.ros.send_on_ready(roslibpy.Message({"op": "unadvertise", "id": identifier, "topic": self.name}))
