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


def test_builder_is_unconnected_and_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai_uvc_plugin._omnicamera import omni_camera

    query = Mock(side_effect=AssertionError("builder must not probe hardware"))
    monkeypatch.setattr(omni_camera, "query", query)
    camera = build_camera(
        SimpleNamespace(fingerprint={"serial": "usb-test"}, payload=USBCameraPayload(width=640, height=480, fps=30))
    )
    assert not camera.is_connected
    recipe = Config.from_instance(camera)
    assert recipe.to_dict()["class_path"] == "physicalai.capture.UVCCamera"
    assert not instantiate(recipe).is_connected
    query.assert_not_called()


@pytest.mark.asyncio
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


@pytest.mark.asyncio
async def test_query_formats_caches_only_non_empty_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai_studio_plugin import CameraFormat
    from physicalai_uvc_plugin._omnicamera import OmniCamera

    responses = iter([[], [(640, 480, 30)]])
    query = Mock(side_effect=lambda _fp: next(responses))
    monkeypatch.setattr(OmniCamera, "query_formats", query)

    probe = UVCCameraProbe()
    fingerprint = {"serial": "transient-test"}
    assert await probe.query_formats(fingerprint) == []
    assert await probe.query_formats(fingerprint) == [CameraFormat(640, 480, 30)]
    assert await probe.query_formats(fingerprint) == [CameraFormat(640, 480, 30)]
    assert query.call_count == 2


@pytest.mark.asyncio
async def test_is_online_uses_ambiguity_safe_resolver_off_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.capture.errors import CaptureError
    from physicalai_uvc_plugin._omnicamera import OmniCamera, omni_camera

    query = Mock(side_effect=AssertionError("dict fingerprint resolution should not call omni_camera.query"))
    monkeypatch.setattr(omni_camera, "query", query)
    resolve = Mock(side_effect=[SimpleNamespace(index=2), CaptureError("not found")])
    monkeypatch.setattr(OmniCamera, "_resolve_open_target", resolve)

    probe = UVCCameraProbe()
    payload = USBCameraPayload(width=640, height=480, fps=30)
    assert await probe.is_online({"serial": "moved-usb", "index": 0}, payload) is True
    assert await probe.is_online({"serial": "missing-usb", "index": 0}, payload) is False
    query.assert_not_called()
    assert all(call.kwargs == {"require_usable": False} for call in resolve.call_args_list)
