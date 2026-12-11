# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""USB catalog tests with no camera connections or hardware queries."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from physicalai.config import Config, instantiate
from physicalai_uvc_plugin.studio_catalog import USBCameraPayload, UVCCameraProbe, build_camera


def test_payload_preserves_studio_defaults_and_bounds() -> None:
    payload = USBCameraPayload(width=640, height=480, fps=30)
    assert payload.model_dump() == {"width": 640, "height": 480, "fps": 30, "exposure": None, "gain": None}
    with pytest.raises(ValueError):
        USBCameraPayload(width=1, height=480, fps=30)


def test_builder_is_unconnected_and_configurable() -> None:
    camera = build_camera(
        SimpleNamespace(fingerprint={"serial": "usb-test"}, payload=USBCameraPayload(width=640, height=480, fps=30))
    )
    assert not camera.is_connected
    recipe = Config.from_instance(camera)
    assert recipe.to_dict()["class_path"] == "physicalai.capture.UVCCamera"
    assert not instantiate(recipe).is_connected


async def test_discovery_preserves_only_usable_and_repairs_off_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.capture import DeviceInfo

    loop_thread = threading.get_ident()
    threads = []
    discover = Mock(side_effect=lambda **_kwargs: threads.append(threading.get_ident()) or [
        DeviceInfo(device_id="0", index=0, name="USB", driver="uvc", hardware_payload={"id": "usb"}),
    ])
    monkeypatch.setattr("physicalai.capture.UVCCamera.discover", discover)
    monkeypatch.setattr("physicalai_uvc_plugin.studio_catalog.fix_zero_frame_intervals",
                        lambda: threads.append(threading.get_ident()))
    devices = await UVCCameraProbe().discover(only_usable=False)
    assert devices[0].fingerprint == {"id": "usb"}
    discover.assert_called_once_with(only_usable=False)
    assert len(threads) == 2 and loop_thread not in threads
