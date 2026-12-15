---
sidebar_position: 5
sidebar_label: OpenArm
---

# PhysicalAI OpenArm Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/robots/physicalai-openarm-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-openarm-plugin.svg)](https://pypi.org/project/physicalai-openarm-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-openarm-plugin.svg)](https://pypi.org/project/physicalai-openarm-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-openarm-plugin
```

Direct control of [OpenArm](https://github.com/enactic/openarm) arms in
[PhysicalAI](https://github.com/openvinotoolkit/physicalai) over Damiao motors on
CAN, with single-arm and bimanual followers and leaders registered in
[Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/openarm-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/openarm-hardware-light.png" />
    <img alt="OpenArm bimanual robot hardware" src="docs/openarm-hardware.png" width="640" />
  </picture>
</div>

## Supported Hardware

| Driver class              | Role / Hardware                                             | Studio catalog type        | Interface                                                 |
| ------------------------- | ----------------------------------------------------------- | -------------------------- | --------------------------------------------------------- |
| `OpenArmFollower`         | One follower arm, position-controlled with safety limits    | `OpenArm_Follower`         | SocketCAN (`can0`, …); experimental Damiao USB-CAN serial |
| `OpenArmLeader`           | One hand-guided leader arm, read-only                       | `OpenArm_Leader`           | SocketCAN (`can0`, …); experimental Damiao USB-CAN serial |
| `BimanualOpenArmFollower` | Left and right `OpenArmFollower` as one 16-joint robot      | `BimanualOpenArm_Follower` | Two SocketCAN interfaces (`left_port`, `right_port`)      |
| `BimanualOpenArmLeader`   | KER exoskeleton leader, retargeted to the bimanual follower | `BimanualOpenArm_Leader`   | KER USB (default) or serial                               |

### Features

- Single-arm `OpenArmFollower` and read-only `OpenArmLeader` drivers over SocketCAN
- Bimanual `BimanualOpenArmFollower` and `BimanualOpenArmLeader` for 16-joint control and KER teleoperation
- Side-specific joint limits, `max_relative_target` caps, and manual release for posing by hand
- Bundled OpenArm v2 URDFs and COLLADA meshes, plus RealSense D405 wrist-camera variants
- Studio catalog entries for single-arm and bimanual OpenArm types

## Safety

OpenArm is powerful hardware. Secure each arm, keep clear of its reach, keep an
emergency stop within reach, and follow OpenArm's official safety guide.

- Connecting a follower enables its motors and holds every joint where it is.
  Support the arms before you connect, and expect them to stiffen.
- Disconnecting a follower disables its motors (`disable_torque_on_disconnect`,
  default on), and the arms drop. Support them first.
- Only one process may use a CAN interface at a time. Do not run this plugin
  alongside LeRobot, ROS 2 or another OpenArm controller on the same bus.
- The plugin does not set motor IDs, write motor parameters, calibrate or zero
  encoders. Do that with OpenArm's own tools before the first run.
- Test a new setup with `max_relative_target` set (the examples use 5 degrees
  per step) before running a policy.

## Installation

```bash
uv add physicalai-openarm-plugin
```

Alternatively, `pip install "physicalai[plugin-openarm]"` or
`pip install physicalai-openarm-plugin`. Python 3.12 or newer. The CAN
drivers need Linux SocketCAN; the package installs anywhere, so Studio can show
the robot types and their 3D model on any machine. The plugin defaults to
OpenArm's CAN-FD configuration: 1 Mbps arbitration and 5 Mbps data rate.

## Quick Start

```python
from physicalai.robot import connect
from physicalai_openarm_plugin import OpenArmFollower

robot = OpenArmFollower(port="can0", side="right", max_relative_target=5.0)

with connect(robot) as arm:
    obs = arm.get_observation()
    arm.send_action(obs.joint_positions)
```

### Run with the PhysicalAI CLI

The example configs in `examples/runtime/` use `CHANGE_ME` placeholders for
ports. Edit them, then run from the repo root:

```bash
# One leader arm driving one follower arm
uv run physicalai run --config plugins/robots/physicalai-openarm-plugin/examples/runtime/teleop.yaml

# Two follower arms driven by a KER exoskeleton
uv run physicalai run --config plugins/robots/physicalai-openarm-plugin/examples/runtime/bimanual-teleop.yaml
```

Add `--print_config` to check a config without hardware.

## Physical AI Studio

Installing the plugin next to Studio's backend registers four robot types:

| Type                       | Settings                                        |
| -------------------------- | ----------------------------------------------- |
| `OpenArm_Follower`         | `port` (e.g. `can0`), `side` (`left`/`right`)   |
| `OpenArm_Leader`           | `port`                                          |
| `BimanualOpenArm_Follower` | `left_port`, `right_port`                       |
| `BimanualOpenArm_Leader`   | KER: `transport`, `port` (serial), `use_hampel` |

The CAN settings (`can_adapter`, bitrates, `max_relative_target`,
`disable_torque_on_disconnect`) and `gripper_position_kp` have defaults and are
under the advanced settings. Studio cannot discover CAN interfaces, so enter
the interface names yourself. The plugin never probes the motors to report a
robot online: it validates all eight motors when Studio connects.

## CAN Setup

Bring up the interfaces (`can0` to `can3`) in CAN-FD mode with OpenArm's script:

```bash
openarm-can-configure-socketcan-4-arms -fd
```

Without `-fd` the interfaces come up in classic CAN 2.0 and the motors appear
dead. This setting is not persistent: run the script again after every reboot
and every time the arms or USB-CAN adapters are reconnected to the computer.

Also enable automatic bus-off recovery with a 100 ms restart. Without it, one
bus error leaves the interface bus-off until you reconfigure it:

```bash
for can in can0 can1 can2 can3; do
  sudo ip link set "$can" down
  sudo ip link set "$can" type can restart-ms 100
  sudo ip link set "$can" up
done
```

The plugin allows 0.5 s of silence for this recovery before it reports an arm as
disconnected. If disconnects keep triggering, the bus keeps going bus-off
(check `ip -details -statistics link show can0`); look for a loose cable or
missing termination.

### CAN adapters

Set `port` to a SocketCAN interface such as `can0`. USB-CAN adapters work when
the host exposes them as SocketCAN, including `slcand` adapters (which appear as
`slcan0`).

`can_adapter: damiao` (with `port: /dev/ttyACM0` and `dm_serial_baud`) drives a
Damiao USB-CAN serial adapter directly through `motorbridge`. It is
experimental: it has not been tested with OpenArm's eight motors per bus or
CAN-FD timing, and it checks no replies to position commands, so it cannot
confirm a release for posing by hand (`set_released` raises "release
unconfirmed"). Keep to SocketCAN for real work.

## KER Leader

`BimanualOpenArmLeader` reads Enactic's KER exoskeleton through `openarm-ker`
and retargets its 16 encoder angles onto the bimanual follower's joints, in
degrees. It is read-only.

- `transport: usb` (default) opens the device (USB ID `303a:4002`) through
  libusb, not a serial port. Give your user access with a udev rule, for example
  `/etc/udev/rules.d/99-m5stack.rules` containing
  `SUBSYSTEM=="usb", ATTRS{idVendor}=="303a", MODE="0666"`, then
  `sudo udevadm control --reload-rules` and replug the device.
- `transport: serial` with `port: /dev/ttyACM0` uses the serial link instead.
- Plug the KER into a port on the computer itself. On a front-panel hub it has
  been seen to drop out after its bootloader starts (`303a:1001`) and never come
  back as `303a:4002`. Check with `lsusb -d 303a:`.
- `use_hampel: true` filters single-sample encoder spikes.

The leader's grippers read 60 degrees open and -10 fully squeezed on the left
(-60 and 10 on the right); the follower clips them to its 0 to 65 (0 to -65)
range.

## Joints

Positions are in **degrees**, in this order:

```text
shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_yaw, wrist_pitch, wrist_roll, gripper
```

The bimanual classes use the left arm's eight joints followed by the right arm's,
prefixed `left_` and `right_`.

Followers need `side: left` or `side: right` and clip targets to the joint
limits in `constants.py`; the two sides differ only in gripper direction. The
gripper is the motor angle: 0 closed, 65 open on the left and -65 open on the
right. Set `max_relative_target` (degrees) to cap how far a single step may
move. `gripper_position_kp` (default 12) is the gripper's position gain: higher
grips harder, but a long squeeze at 25 has overheated the gripper motor. Leaders are read-only; force feedback is not implemented.

### Posing by hand

`OpenArmFollower.set_released(released=True)` (on the bimanual follower, one
`side` or both) drops the stiffness of every joint, the gripper included, and
keeps the damping, so you can pose the arm by hand. It is not a torque-off: the
motors stay enabled and nothing compensates gravity, so a released arm sinks,
damped, unless you hold it. `send_action` raises while an arm is released.
`set_released(released=False)` holds the arm where it is: it refuses while a
joint still moves faster than 15 deg/s, then brings the stiffness back over
0.5 s.

## URDF Assets

Studio draws OpenArm v2 from the bundled URDFs in `urdf/openarm/`:
`openarm_bimanual.urdf` for the bimanual types, and `openarm_right.urdf`
for the single-arm types (Studio picks one model per robot type, so a left arm
is drawn as a right arm; `openarm_left.urdf` is its mirror image). The
shoulders hang 335 mm above the floor, as on the OpenArm Cell's lifter above
its table, so arms that hang straight down reach below Studio's floor.

If your arms carry an Intel RealSense D405 on each hand, start Studio's backend
with `PHYSICALAI_OPENARM_WRIST_CAMERAS=d405`: Studio then draws the `_d405`
models (`openarm_bimanual_d405.urdf`, `openarm_right_d405.urdf`), with the
camera on its printed mount and its colour lens's optical frame as the
`openarm_<side>_wrist_camera` link (z forward, x right, y down).

The meshes are COLLADA files with the colours, specular highlights and smooth
shading of the MuJoCo plugin's OpenArm.

Studio turns each joint's degrees into radians. The gripper motor turns 65
degrees from closed to open while the fingers turn 45, so each gripper drives a
virtual `gripper_joint` that both fingers follow (`mimic`) at 45/65. The joint
limits in the URDFs are the driver's (`constants.py`), so Studio's joint
controls offer exactly the targets the driver accepts.

Known limitation: because a single left arm uses the right arm's model, Studio
shows its joints 1 and 6 and its gripper turning the wrong way, and its gripper
control offers the right gripper's 0 to -65 range, which a left follower clips
to closed. Use the bimanual types for a left arm until there are separate
left and right single-arm types.

The URDFs and meshes are generated by `scripts/build_openarm_urdf.py` from
`v2/openarm_bimanual.xml` in Enactic's
[`openarm-mujoco`](https://github.com/enactic/openarm_mujoco) 2.3.0, the model
the MuJoCo plugin's OpenArm twin runs, so the joints move the same way. Enactic
publishes that model and its meshes under Apache-2.0; `NOTICE` lists the
source and what was changed (converted to URDF and COLLADA, decimated, the left
arm's meshes mirrored). OpenArm's CAD in `openarm_hardware` is under
CERN-OHL-S-2.0 and is not used here.

## Troubleshooting

- If the motors appear dead, check that the CAN interfaces were brought up in
  CAN-FD mode with `openarm-can-configure-socketcan-4-arms -fd` and that the
  setting is still active after reboot or adapter reconnection (see [CAN Setup](#can-setup)).
- If disconnects keep triggering, the bus keeps going bus-off; check
  `ip -details -statistics link show can0` for a loose cable or missing
  termination.
- With the experimental Damiao USB-CAN serial adapter, `set_released` raises
  "release unconfirmed"; keep to SocketCAN for real work.

## Development

```bash
uv sync --all-packages --extra tests
uv run pytest --import-mode=importlib plugins/robots/physicalai-openarm-plugin/tests/
```

To rebuild the 3D model, download the source archive (its SHA-256 is checked)
and run the build script from this directory:

```bash
curl -LO https://files.pythonhosted.org/packages/d7/cf/d4ce0f428aef402af4adbdb0d2c22392b644c7d9853d066fb5652d757735/openarm_mujoco-2.3.0.tar.gz
uv run --no-project --with trimesh==4.8.3 --with fast-simplification==0.2.0 --with numpy --with scipy \
    --with networkx --with defusedxml python scripts/build_openarm_urdf.py openarm_mujoco-2.3.0.tar.gz
```
