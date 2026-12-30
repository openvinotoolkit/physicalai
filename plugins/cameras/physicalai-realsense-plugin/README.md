# PhysicalAI RealSense Camera Plugin

Catalog integration for Intel RealSense RGB-D cameras in [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It registers the stable `realsense` camera type, discovers cameras using their serial numbers, exposes supported RGB stream profiles, and builds the Runtime `RealSenseCamera` adapter.

## Installation

Install this plugin in the Studio backend environment and restart Studio so it can load the catalog entry point:

```bash
uv add 'physicalai-realsense-plugin'
```

The plugin installs the Runtime `realsense` extra, which provides the `pyrealsense2` Python package. Install Intel's supported librealsense SDK, udev/device permissions, and any platform prerequisites for the target host before use.

## Studio behavior

- Select **Intel RealSense RGB-D Camera** in the camera catalog.
- Choose an attached camera. Studio stores its stable serial number in the camera fingerprint.
- Choose one of the discovered RGB width, height, and FPS profiles.
- Studio creates a `RealSenseCamera` and owns the `SharedCamera` transport wrapper.

The Studio integration exposes RGB streams only. The Runtime adapter supports direct depth and RGB-D access, but Studio preview, recording, datasets, and policy inputs remain RGB-only.

## Development

```bash
uv run pytest plugins/cameras/physicalai-realsense-plugin/tests/
```
