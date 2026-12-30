# PhysicalAI Basler Camera Plugin

Catalog integration for Basler industrial cameras in [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It registers the stable `basler` camera type, discovers cameras by serial number, and builds Runtime `BaslerCamera` instances.

## Installation

Install this plugin in the Studio backend environment and restart Studio so it can load the catalog entry point:

```bash
uv add 'physicalai-basler-plugin'
```

The plugin installs the Runtime `basler` extra, which provides `pypylon`. Install Basler's supported pylon SDK, configure device permissions, and meet the vendor's platform prerequisites on the target host before use.

## Studio behavior

- Select **Basler Camera** in the camera catalog.
- Choose an attached camera. Studio stores its stable serial number in the camera fingerprint.
- Enter the requested RGB width, height, and FPS.
- Studio creates a plain `BaslerCamera` and owns the `SharedCamera` transport wrapper.

The Runtime Basler adapter has serial discovery but no non-streaming API for enumerating supported profiles. Therefore Studio treats the profile as requested settings. Runtime captures the full sensor image and resizes RGB output when requested; the camera may reject unsupported FPS settings.

## Development

```bash
uv run pytest plugins/cameras/physicalai-basler-plugin/tests/
```
