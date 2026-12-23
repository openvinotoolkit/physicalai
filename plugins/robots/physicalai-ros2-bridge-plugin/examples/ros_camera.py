"""Capture images from a ROS camera topic through rosbridge.

Examples::

    # Capture 10 images from the default camera topic
    uv run --extra plugin-ros2-bridge python plugins/robots/physicalai-ros2-bridge-plugin/examples/ros_camera.py \\
        --count 10 \\
        --output-dir ./captures

    # Force compressed transport and capture JPEG files
    uv run --extra plugin-ros2-bridge python plugins/robots/physicalai-ros2-bridge-plugin/examples/ros_camera.py \\
        --topic /camera/image_raw/compressed \\
        --message-type sensor_msgs/CompressedImage \\
        --count 25 \\
        --interval 0.2 \\
        --extension jpg
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from physicalai_ros2_bridge_plugin.camera import RosCamera
from physicalai_ros2_bridge_plugin.constants import (
    COMPRESSED_IMAGE_MESSAGE_TYPE,
    DEFAULT_IMAGE_TOPIC,
    DEFAULT_ROSBRIDGE_HOST,
    DEFAULT_ROSBRIDGE_PORT,
    IMAGE_MESSAGE_TYPE,
)


def _image_for_writing(data: np.ndarray) -> np.ndarray:
    """Convert a camera frame to an image format supported by OpenCV writers."""
    image = data
    if image.dtype.kind == "f":
        finite = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        lower = float(finite.min())
        upper = float(finite.max())
        if lower >= 0.0 and upper <= 1.0:
            image = finite * 255.0
        elif upper > lower:
            image = (finite - lower) * (255.0 / (upper - lower))
        else:
            image = np.zeros_like(finite)
        image = np.clip(image, 0, 255).astype(np.uint8)
    elif image.dtype not in (np.uint8, np.uint16):
        image = np.clip(image, 0, np.iinfo(np.uint16).max).astype(np.uint16)

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    return image


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture images from a ROS camera via rosbridge.")
    parser.add_argument("--topic", default=DEFAULT_IMAGE_TOPIC, help=f"Camera topic (default: {DEFAULT_IMAGE_TOPIC}).")
    parser.add_argument("--host", default=DEFAULT_ROSBRIDGE_HOST, help=f"Rosbridge host (default: {DEFAULT_ROSBRIDGE_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_ROSBRIDGE_PORT, help=f"Rosbridge port (default: {DEFAULT_ROSBRIDGE_PORT}).")
    parser.add_argument(
        "--message-type",
        choices=[IMAGE_MESSAGE_TYPE, COMPRESSED_IMAGE_MESSAGE_TYPE],
        default=None,
        help="Force a ROS image message type; auto-detect compressed transport by default.",
    )
    parser.add_argument(
        "--no-compressed",
        action="store_false",
        dest="use_compressed",
        help="Do not probe for or prefer a compressed topic when message type is not forced.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("captures"), help="Directory for captured images (default: captures).")
    parser.add_argument("--count", type=int, default=10, help="Number of images to capture (default: 10).")
    parser.add_argument("--interval", type=float, default=0.0, help="Seconds to wait between captures (default: 0).")
    parser.add_argument("--timeout", type=float, default=5.0, help="Seconds to wait for each image (default: 5).")
    parser.add_argument(
        "--extension",
        choices=["png", "jpg", "jpeg"],
        default="png",
        help="Image file format and extension (default: png).",
    )
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    if args.interval < 0:
        parser.error("--interval must not be negative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    camera = RosCamera(
        topic=args.topic,
        host=args.host,
        port=args.port,
        message_type=args.message_type,
        use_compressed=args.use_compressed,
    )

    try:
        camera.connect(timeout=args.timeout)
        print(f"Capturing {args.count} images from {camera.device_id} into {args.output_dir}")
        for index in range(args.count):
            frame = camera.read_latest() if index == 0 else camera.read(timeout=args.timeout)
            output_path = args.output_dir / f"image_{index:06d}.{args.extension}"
            if not cv2.imwrite(str(output_path), _image_for_writing(frame.data)):
                raise OSError(f"Could not write image to {output_path}")
            print(output_path)
            if index + 1 < args.count and args.interval:
                time.sleep(args.interval)
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
