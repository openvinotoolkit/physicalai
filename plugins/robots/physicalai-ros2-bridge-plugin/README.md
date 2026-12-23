# physicalai-ros2-bridge-plugin

ROS 2 plugin for [PhysicalAI](https://github.com/openvinotoolkit/physicalai).

Connects to a [rosbridge](https://github.com/RobotWebTools/rosbridge_suite)
server with [roslibpy](https://roslibpy.readthedocs.io/), so no local ROS 2
installation is required. Two adapters are provided:

- `RosRobot` implements PhysicalAI's `Robot` protocol
  - joint positions are read from a `sensor_msgs/JointState` topic
  - commands are published as `trajectory_msgs/JointTrajectory` (default) or
    `std_msgs/Float64MultiArray`
- `RosCamera` implements PhysicalAI's `Camera` interface
  - reads raw `sensor_msgs/Image` topics, or compressed
    `sensor_msgs/CompressedImage` topics published by
    `compressed_image_transport` (JPEG/PNG)

```python
import numpy as np
from physicalai_ros2_bridge_plugin import RosCamera, RosRobot

robot = RosRobot(
    ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
    host="localhost",
    port=9090,
    command_topic="/joint_trajectory_controller/joint_trajectory",
)
robot.connect()
observation = robot.get_observation()
robot.send_action(np.zeros(6, dtype=np.float32), goal_time=1.0)
robot.disconnect()

camera = RosCamera(
    "/camera/image_raw/compressed",
    host="localhost",
    port=9090,
    message_type="sensor_msgs/CompressedImage",
)
camera.connect()
frame = camera.read()
camera.disconnect()
```

Start a rosbridge server on the robot side with:

```bash
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
```

## Installation and Studio

Requires Python 3.12+. Install the plugin in the environment running Studio:

```bash
uv add physicalai-ros2-bridge-plugin
```

Restart Studio to discover **ROS 2 Follower (rosbridge)** (`ROS2_Follower`),
**ROS 2 Leader (rosbridge)** (`ROS2_Leader`), and **ROS 2 Camera (rosbridge)**
(`ROS2_Camera`). Configure the rosbridge host/port,
joint order and topics. Leaders only subscribe; followers publish position
commands. The generic plugin provides no automatic discovery or robot-specific
URDF preview. ROS owns calibration and motor control.

`observation_timeout` bounds the first joint-state wait and the maximum age of
cached observations. Stale joint states raise an error rather than being reused.

Both adapters support `physicalai.config.Config.from_instance(...).instantiate()`
and trusted Runtime YAML recipes. Construction does not open a connection or
create a ROS client. An explicitly supplied `ros=` client is borrowed, remains
open on disconnect, and cannot be exported as configuration; omit it in recipes.

Owned clients use roslibpy's Twisted transport. Disconnect cancels their pending
connection attempts and retries without terminating the process-wide reactor.
Topic registrations survive transport recovery without creating duplicate
subscriptions; explicit disconnect invalidates delayed resubscriptions.

Camera frames are decoded once per received message. Cached `read_latest()` calls
preserve the frame's timestamp and sequence instead of making old pixels appear
fresh. RGBA/BGRA images lose their alpha channel to match Runtime's RGB/BGR frame
contract.

## Safety and network boundary

The default endpoint is `localhost:9090`. A remote host is an explicit opt-in:
use a trusted, isolated robot-cell network or an authenticated tunnel. This
adapter does not authenticate rosbridge peers or encrypt the websocket link.
Do not expose rosbridge to an untrusted network.

Commands are **joint positions in the ROS controller's units** (normally radians
for revolute joints). `Float64MultiArray` must target a position controller, never
a velocity or effort controller. Joint order must match the policy's training
conventions. The plugin does not enforce joint limits or collision avoidance.

Disconnect attempts to replace a follower's pending trajectory with a hold at
its latest observed pose. This is best-effort: the ROS controller must enforce
limits and a watchdog/emergency stop for missing observations, process crashes
and lost connections. Closing a websocket alone does not stop a robot.

## Runtime teleoperation

Edit the joint names, endpoints and topics in
[`examples/runtime/teleop.yaml`](examples/runtime/teleop.yaml), then run:

```bash
uv run --extra plugin-ros2-bridge physicalai run --config plugins/robots/physicalai-ros2-bridge-plugin/examples/runtime/teleop.yaml
```

Use `--print_config` to validate the recipe without connecting to hardware.

## Development

```bash
uv sync --extra plugin-ros2-bridge
uv run --no-sync pytest plugins/robots/physicalai-ros2-bridge-plugin/tests
```

The original rosbridge adapter implementation was contributed by Johannes Quast.
