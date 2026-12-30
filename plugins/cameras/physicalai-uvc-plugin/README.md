# Physical AI UVC plugin

Provide USB camera drivers and register them with Studio under the stable `usb_camera` type.
Studio owns shared capture, connection lifetimes, and camera claims. This package
provides the UVC facade, OmniCamera and Linux V4L2 backends, payload schema, device
discovery, stream profiles, and unconnected builder. It owns the `pynokhwa` and
Linux `PyTurboJPEG` dependencies; installing it does not install unrelated camera SDKs.

Import `UVCCamera` from `physicalai_uvc_plugin`, or continue using the compatible
`physicalai.capture.UVCCamera` import. Saved config class paths remain unchanged.

Discovery and format queries run outside Studio's event loop. Linux discovery
repairs UVC devices reporting a zero frame interval before querying their profiles.
Importing the catalog does not load a native capture SDK or access hardware.

For source development, install this package and `physicalai-studio-plugin` editably
with `uv`; use a released version after the camera SDK and plugin are published.
