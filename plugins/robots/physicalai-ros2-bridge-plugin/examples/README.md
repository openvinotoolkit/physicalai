# Test environment setup

The ROS test environment could be set up on the same machine or a remote one. If a remote one is used, the _rosbridge host_ parameter has to be set accordingly (defaulting to _localhost_).

## ROS2 PAI Demo setup

The external ROS Physical AI Demo repository is used as a reproducible test environment. It manages its own bundled ROS 2 stack with `pixi` (the `physicalai-ros2-bridge-plugin` examples below use `uv`). For details see:
https://github.com/ros-physical-ai/demos

```bash
git clone https://github.com/ros-physical-ai/demos.git
cd demos
pixi install
pixi run install-source-deps
pixi run build
```

## Start the ROS2 stack with SO-101 Mujoco simulation

Inside the _demos_ folder:

In a first terminal:
`pixi run zenoh-router`

In a second terminal, start the stack, simulator & rosbridge:
`pixi run so-arm-mujoco mcp:=true`

### Obtain images from cameras

From the Runtime repository root, run the _ros_camera.py_ example.
If the ROS2 stack is running on a different host, you have to add a matching `--host <HOSTNAME or IP>` parameter.

`uv run --extra plugin-ros2-bridge python plugins/robots/physicalai-ros2-bridge-plugin/examples/ros_camera.py --topic /static_camera/image_raw`

Some images are saved to the _capture_ folder.

### Test teleoperation

In a third terminal, start the leader arm controller with teleop node.
Adapt _usb_port_ path to your setup:
`ros2 launch pai_leader_teleop leader_bringup.launch.py usb_port:=/dev/so101_leader use_sim_time:=true`

Now, you could teleoperate the simulated follower arm within ROS.

For teleoperation via the _physicalai-ros2-bridge-plugin_ against this unmodified demo setup, terminate the demo's _leader_teleop_node_ first so it does not compete on the follower command topic (a dedicated ROS deployment would omit that node from its launch instead):

`pkill -f leader_teleop_node`

Now, teleoperation should no longer work.

From the Runtime repository root, run the _ros_teleop.py_ example.
If the ROS2 stack is running on a different host, you have to add matching `--leader-host <HOSTNAME or IP>` and `--follower-host <HOSTNAME or IP>` parameters.

`uv run --extra plugin-ros2-bridge python plugins/robots/physicalai-ros2-bridge-plugin/examples/ros_teleop.py --follower-joint-states-topic /joint_states --follower-command-topic /forward_position_controller/commands --follower-command-message-type std_msgs/Float64MultiArray`

With this teleop example app running, you could again control the simulated follower with the leader.
