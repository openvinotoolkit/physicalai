# PhysicalAI IP Camera Plugin

Catalog integration for RTSP and HTTP IP cameras in [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It registers the stable `ipcam` camera type and builds Runtime `IPCamera` instances from a stream endpoint and requested width, height, and FPS.

## Installation

Install this plugin in the Studio backend environment and restart Studio so it can load the catalog entry point:

```bash
uv add 'physicalai-ip-camera-plugin'
```

## Studio behavior

- Select **IP Camera** in the camera catalog.
- Enter the RTSP, HTTP, or HTTPS stream endpoint. The camera is manually configured; it is not discovered on the local network.
- Select the requested width, height, and FPS stream profile.
- Studio creates a plain Runtime `IPCamera` and owns the shared camera transport wrapper.

The endpoint can contain credentials when required by the camera. Runtime redacts URL credentials from camera identity and log messages. Use trusted camera networks; Runtime does not verify TLS certificates for HTTPS streams.

## Development

```bash
uv run pytest plugins/cameras/physicalai-ip-camera-plugin/tests/
```
