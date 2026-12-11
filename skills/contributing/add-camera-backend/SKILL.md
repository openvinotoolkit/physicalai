---
name: add-camera-backend
description: Adds or modifies a camera backend in the Physical AI Runtime source tree. Use when implementing Camera, extending create_camera or discovery under src/physicalai/capture, adding optional vendor SDK extras, or writing capture tests with fake devices. DO NOT USE FOR configuring an existing camera in a runtime YAML recipe.
license: Apache-2.0
---

# Adding a Camera Backend

Cameras implement the `Camera` interface in `src/physicalai/capture/camera.py`. Factory entry: `create_camera()` in `src/physicalai/capture/factory.py` maps lowercase type names (`uvc`, `realsense`, `basler`, …) to implementations. Drivers live in `plugins/cameras/`; reference layouts are `physicalai-uvc-plugin/src/physicalai_uvc_plugin/`, `physicalai-realsense-plugin/src/physicalai_realsense_plugin/`, and `physicalai-basler-plugin/src/physicalai_basler_plugin/` beneath that directory. `src/physicalai/capture/cameras/` contains backward-compatible lazy shims, not drivers.

## Workflow

1. **Pick a reference backend** closest to the new hardware (UVC for USB video, RealSense for RGB-D, Basler for GenICam industrial).
   - Done when: you can list which modules to mirror (`_camera.py`, `_discover.py`, `__init__.py` exports).
2. **Implement `Camera` in its plugin**: `connect()`, `disconnect()`, `read()` / `read_latest()`, context manager support, monotonic timestamps on `Frame` (`src/physicalai/capture/frame.py`). Preserve existing `@export_config` class paths when migrating a backend.
   - Done when: fake or mocked device tests can exercise connect/read without hardware.
3. **Wire discovery** if the device is enumerable — add helpers in the plugin's `_discover.py`; keep aggregation in `src/physicalai/capture/discovery.py`.
4. **Register the type** in `src/physicalai/capture/factory.py` and export the public class lazily from `src/physicalai/capture/__init__.py` when user-facing. Keep compatibility shims at existing backend import paths, using the approved loader in `src/physicalai/capture/plugins.py`.
5. **Own SDK dependencies in the plugin's `pyproject.toml`**; Runtime's optional extra installs the plugin. Plugins depend on plain `physicalai`, not its camera extras, to avoid dependency cycles. Keep package exports lazy so `pip install physicalai` stays light.
   - Done when: `import physicalai.capture` works without the extra; importing the camera class fails with a clear message if the extra is missing.
6. **Backend tests** in the plugin's `tests/`; keep shared API and compatibility tests in `tests/unit/capture/`. Mock hardware and native SDKs.
   - Done when: the plugin tests and Runtime compatibility tests pass.

## Shared transport

For multi-process access, `create_camera(..., shared=True)` wraps with `SharedCamera` (`physicalai[capture]` / `transport` extra, iceoryx2). Only document shared mode when the transport extra is installed.

## Required checks

- `CameraType` or factory string is documented in `docs/reference/camera-api.md` when user-visible.
- Frame shapes and dtypes match README examples (RGB `(H, W, 3)`).
- No blocking discovery at import time.

## Verify

```bash
uv run pytest --import-mode=importlib tests/unit/capture plugins/cameras/*/tests -q
prek run --files <changed-files>  # or: prek run --from-ref origin/main --to-ref HEAD
```
