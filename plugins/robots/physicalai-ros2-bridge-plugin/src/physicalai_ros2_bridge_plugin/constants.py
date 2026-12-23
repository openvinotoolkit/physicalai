# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package constants for the ROS 2 plugin."""

from __future__ import annotations

from typing import Final

import numpy as np

VALID_ROLES: Final = frozenset({"leader", "follower"})

DEFAULT_ROSBRIDGE_HOST: Final = "localhost"
DEFAULT_ROSBRIDGE_PORT: Final = 9090

JOINT_STATE_MESSAGE_TYPE: Final = "sensor_msgs/JointState"
JOINT_TRAJECTORY_MESSAGE_TYPE: Final = "trajectory_msgs/JointTrajectory"
FLOAT64_MULTI_ARRAY_MESSAGE_TYPE: Final = "std_msgs/Float64MultiArray"

VALID_COMMAND_MESSAGE_TYPES: Final = frozenset({
    JOINT_TRAJECTORY_MESSAGE_TYPE,
    FLOAT64_MULTI_ARRAY_MESSAGE_TYPE,
})

DEFAULT_IMAGE_TOPIC: Final = "/camera/image_raw"
DEFAULT_COMPRESSED_IMAGE_TOPIC: Final = "/camera/image_raw/compressed"

IMAGE_MESSAGE_TYPE: Final = "sensor_msgs/Image"
COMPRESSED_IMAGE_MESSAGE_TYPE: Final = "sensor_msgs/CompressedImage"

VALID_IMAGE_MESSAGE_TYPES: Final = frozenset({
    IMAGE_MESSAGE_TYPE,
    COMPRESSED_IMAGE_MESSAGE_TYPE,
})

# dtype and channel count for supported sensor_msgs/Image "encoding" values.
IMAGE_ENCODING_SPECS: Final = {
    "rgb8": (np.dtype("uint8"), 3),
    "bgr8": (np.dtype("uint8"), 3),
    "rgba8": (np.dtype("uint8"), 4),
    "bgra8": (np.dtype("uint8"), 4),
    "mono8": (np.dtype("uint8"), 1),
    "8UC1": (np.dtype("uint8"), 1),
    "mono16": (np.dtype("uint16"), 1),
    "16UC1": (np.dtype("uint16"), 1),
    "32FC1": (np.dtype("float32"), 1),
}
