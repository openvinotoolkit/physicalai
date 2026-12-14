# Camera Plugins

Camera plugins provide independently packaged camera integrations for
[Physical AI Runtime](../../README.md) and
[Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio).
They add camera backends without adding vendor-specific capture code to Studio.

Each package owns its camera drivers, vendor SDK dependencies, Studio catalog
definitions, and backend tests. Runtime supplies the common `Camera` interface,
frames, configuration system, and shared-camera transport. Studio discovers the
installed plugins and supplies device selection, generated configuration forms,
stream-profile selection, camera claims, and publisher-process orchestration.

A driver can be used directly with Runtime without running Studio. Its Studio
integration lives separately in `studio_catalog.py`, using the
[`physicalai-studio-plugin` SDK](../physicalai-studio-plugin/README.md).
Existing `physicalai.capture` and `physicalai.capture.cameras.*` imports remain
supported through lazy compatibility shims; saved camera config class paths remain
unchanged.

## Packages in This Directory

| Package                                                              | Integration                                  | Studio catalog type |
| -------------------------------------------------------------------- | -------------------------------------------- | ------------------- |
| [physicalai-uvc-plugin](physicalai-uvc-plugin/README.md)             | USB cameras through OmniCamera or Linux V4L2 | `usb_camera`        |
| [physicalai-ip-camera-plugin](physicalai-ip-camera-plugin/README.md) | RTSP and HTTP network streams                | `ipcam`             |
| [physicalai-realsense-plugin](physicalai-realsense-plugin/README.md) | Intel RealSense RGB-D cameras                | `realsense`         |
| [physicalai-basler-plugin](physicalai-basler-plugin/README.md)       | Basler industrial cameras through pypylon    | `basler`            |

Each package has its own `pyproject.toml`, `src/`, and `tests/`. Camera plugins require
Python 3.12+, like the Studio plugin SDK. Runtime itself still supports Python
3.11, but its camera extras do not install these packages on 3.11. See each
package's README for installation and device requirements.

Studio catalog types are persisted identifiers, not necessarily Runtime factory
tokens. For example, Studio uses `usb_camera` and `ipcam`, while
`create_camera()` uses `uvc` and `ip`. See the
[Camera API reference](../../docs/reference/camera-api.md) for Runtime extras and
supported factory names.

## Build a Camera Plugin

Start with these references rather than copying Studio internals:

- [Runtime Camera API](../../docs/reference/camera-api.md): the `Camera` interface,
  color modes, frame-reading semantics, and multi-camera synchronization.
- [Camera backend development guide](../../skills/contributing/add-camera-backend/SKILL.md):
  driver implementation, SDK dependency ownership, discovery, compatibility, and tests.
- [Studio camera catalog SDK](../physicalai-studio-plugin/README.md#camera-catalog):
  catalog definitions, builders, and payload UI helpers.
- [Studio catalog contracts](../physicalai-studio-plugin/src/physicalai_studio_plugin/catalog.py):
  `CatalogCamera`, `CameraProbe`, device fingerprints, and stream formats.
- [Studio camera catalog API](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/src/api/camera_catalog.py):
  live catalog, schema, discovery, and format endpoints.

The main implementation steps are:

1. Implement Runtime's `Camera` interface in the plugin package. Keep the driver
   independent of Studio imports and preserve the documented frame shapes, color
   modes, sequence numbers, and monotonic timestamp semantics.
2. Decorate the camera class with `physicalai.config.export_config`. Studio needs
   a construction recipe to start the camera in its publisher process. Preserve
   existing exported class paths when migrating a backend.
3. Declare `physicalai`, `physicalai-studio-plugin`, and vendor dependencies in the
   plugin's `pyproject.toml`. Depend on plain `physicalai`, not its camera extras,
   to avoid dependency cycles. Keep native imports lazy and do not access hardware
   during catalog registration.
4. Define a Pydantic configuration payload and a `CameraCatalogDefinition` with a
   globally unique, stable `type`. Use `camera_payload_ui(...)` and
   `camera_field_ui(...)` for configuration fields, device selection, and stream profiles.
5. Return a plain, unconnected camera from the synchronous builder, not a `SharedCamera`.
   Read the validated `CatalogCamera.payload` and selected device `fingerprint`;
   Studio owns the shared wrapper, publisher, and connection lifetime.
6. Add a `CameraProbe` when the backend supports discovery, format queries, and
   online checks. Keep blocking SDK calls off Studio's event loop. Studio manages
   matching-settings claims; the SDK does not expose a per-plugin claim policy.
7. Test the driver with fake devices or mocked SDKs. Test catalog registration,
   payload validation, builders, discovery, formats, and configuration round-trips
   without requiring physical cameras.

For an existing workspace package, run its tests and build its wheel from the Runtime
repository root. For example:

```bash
uv run --package physicalai-uvc-plugin --extra tests pytest -c plugins/cameras/physicalai-uvc-plugin/pyproject.toml plugins/cameras/physicalai-uvc-plugin/tests
uv build --package physicalai-uvc-plugin --wheel
```

## Integrate with Studio

### Register the Catalog Entry Point

Declare the entry point in the plugin's `pyproject.toml`:

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-camera = "physicalai_my_camera_plugin.studio_catalog:register_physicalai_studio_plugin"
```

The callable receives the catalog registry and calls
`registry.register_camera(definition)` for each camera type. Robots and cameras use
the same entry-point group; a plugin can register either or both. Studio loads the
definitions at backend startup and generates camera forms from their payload models,
so ordinary integrations do not need plugin-specific React components.

### Install into the Studio Backend Environment

For local development, run the following from your Studio checkout, replacing the
plugin path with your own package:

```bash
cd application/backend
uv add --editable /path/to/physicalai/plugins/cameras/physicalai-uvc-plugin
uv sync
```

Restart the backend after installation or changes to entry points, catalog definitions,
or payload schemas. Installing into another Python environment does not make a plugin
available to Studio. After restarting, Studio shows a discoverable camera type in
the new-camera form only when it detects a usable device of that type. A manual
camera type needs no detected device. For example, an installed IP Camera plugin
appears when the Studio IP camera feature flag is enabled and prompts for a stream URL.

Check `/api/cameras/catalog` and `/api/cameras/catalog/{camera_type}/schema` if a type
is missing or its form is incorrect. For discoverable types, use
`/{camera_type}/discover` and `/{camera_type}/formats` under the same catalog prefix
to inspect devices and supported profiles. Backend startup logs report entry-point
import failures, duplicate types, and invalid schemas.

### Offer Installation through Studio's Plugins Page

To make a plugin available on the curated **Plugins** page, submit a reviewed entry
to Studio's `application/backend/src/plugins/manifest.json`. The entry identifies the
Python distribution, its installation source, and the camera types it provides under
`cameras`.

The manifest controls what the UI offers to install; the package entry point registers
the actual camera definitions. A privately installed plugin can be available in camera
setup without being listed on the Plugins page. See Studio's
[plugin installation guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/robot-plugins.md)
for the shared installation and backend-restart workflow.
