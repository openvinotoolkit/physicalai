---
sidebar_position: 3
sidebar_label: reBot B601
---

# PhysicalAI reBot B601 Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/robots/physicalai-rebot-b601-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-rebot-b601-plugin.svg)](https://pypi.org/project/physicalai-rebot-b601-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-rebot-b601-plugin.svg)](https://pypi.org/project/physicalai-rebot-b601-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-rebot-b601-plugin
```

Seeed reBot B601 robot arm plugin for [PhysicalAI](https://github.com/openvinotoolkit/physicalai), the Python library and runtime for robot control, transport, and CLI workflows. It registers with [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio), the application that discovers catalog plugins and provides robot setup, teleoperation, and workflow experiences.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebot-b601-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/rebot-b601-hardware-light.png" />
    <img alt="reBot B601 robot hardware" src="docs/rebot-b601-hardware.png" width="640" />
  </picture>
</div>

## Supported Hardware

| Driver class  | Role / Hardware                                                                           | Studio catalog type      | Interface                                               |
| ------------- | ----------------------------------------------------------------------------------------- | ------------------------ | ------------------------------------------------------- |
| `ReBotB601DM` | B601-DM follower, Damiao motors (via `motorbridge`), POS_VEL / FORCE_POS (default) or MIT | `ReBot_B601_DM_Follower` | Damiao USB serial (`can_adapter="damiao"`) or SocketCAN |
| `ReBotB601RS` | B601-RS follower, RobStride motors (via `motorbridge`), MIT mode + force-limited gripper  | `ReBot_B601_RS_Follower` | SocketCAN (`can_adapter="socketcan"`)                   |

### Features

- Concrete implementations of the `Robot` protocol — no inheritance or registration required
- B601-DM (Damiao) and B601-RS (RobStride) follower drivers
- Gravity and velocity feedforward in MIT mode, a smooth start-up move, and a fold into the rest
  pose on disconnect (see [Control](#control))
- Optional Star Arm leader → follower teleoperation
- Bundled URDFs for gravity compensation and kinematics

DM and RS expose the same LeRobot-compatible public joint frame. DM motor
directions are `+1` and RS motor directions are `-1`; the public gripper range is
`-270..0` degrees with no additional magnitude conversion in either follower.
Commands use LeRobot's DM and RS soft limits in the same public frame.
Both variants support an optional public-frame `max_relative_target`; `None` or
the Studio value `-1` disables the limit. RS remains MIT-controlled by default,
matching LeRobot's RS defaults, which do not provide POS_VEL velocity settings.

## Safety

reBot B601 is a powered robot arm. Secure the arm and keep clear of its reach while it moves.
Connecting a follower enables torque and holds the arm where it is. By default, disconnecting
folds the arm into its rest pose before torque is released (`park_on_disconnect`); without it,
or with `disable_torque_on_disconnect=False`, the arm can fall or stay powered when your script
exits — support it first and never leave it unattended.

## Installation

```bash
uv add physicalai-rebot-b601-plugin
```

`motorbridge` is included as a core dependency.

## Quick Start

```python
import numpy as np
from physicalai.robot import Robot, connect
from physicalai_rebot_b601_plugin import ReBotB601DM

robot = ReBotB601DM(port="/dev/ttyACM0", can_adapter="damiao")

with connect(robot) as arm:
    obs = arm.get_observation()
    action = obs.joint_positions.copy()
    arm.send_action(action)
```

All classes satisfy `isinstance(robot, Robot)` — no inheritance or registration
required. Use with `physicalai.robot.connect` and `physicalai.robot.verify_robot`.

### Run with the PhysicalAI CLI

The [PhysicalAI CLI](https://github.com/openvinotoolkit/physicalai) `run`
subcommand executes a `RobotRuntime` from a YAML config. The bundled teleop configs
relay a `StarArm102HDLeader` to a B601 follower. They install
`physicalai-stararm-plugin` for the command only:

```bash
uv run --with physicalai-stararm-plugin physicalai run --config plugins/robots/physicalai-rebot-b601-plugin/examples/runtime/teleop-dm.yaml
uv run --with physicalai-stararm-plugin physicalai run --config plugins/robots/physicalai-rebot-b601-plugin/examples/runtime/teleop-rs.yaml
```

Press `Ctrl+C` to stop.

Sinusoidal motion and joint reading:

```bash
uv run physicalai run --config plugins/robots/physicalai-rebot-b601-plugin/examples/runtime/move-joints-dm.yaml
uv run physicalai run --config plugins/robots/physicalai-rebot-b601-plugin/examples/runtime/move-joints-rs.yaml
uv run physicalai run --config plugins/robots/physicalai-rebot-b601-plugin/examples/runtime/read-joints-dm.yaml
uv run physicalai run --config plugins/robots/physicalai-rebot-b601-plugin/examples/runtime/read-joints-rs.yaml
```

## Physical AI Studio

Installing the plugin next to Studio's backend registers two follower robot types:

| Studio catalog type      | Driver class  | Settings                                                                                                                                                                                                                                                                                     |
| ------------------------ | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ReBot_B601_DM_Follower` | `ReBotB601DM` | `connection_string` / `serial_number`, `can_adapter`, `dm_serial_baud`, `control_mode`, `gripper_control_mode`, `max_relative_target`, `disable_torque_on_disconnect`, `force_pos_torque_ratio`, `gravity_compensation`, `velocity_feedforward`, `approach_speed`, `park_on_disconnect`      |
| `ReBot_B601_RS_Follower` | `ReBotB601RS` | `connection_string` (CAN interface), `max_relative_target`, `mit_kp`, `mit_kd`, `gripper_mit_kp`, `gripper_mit_kd`, `gripper_mit_torque_limit`, `gripper_mit_hold_torque_limit`, `gripper_max_speed`, `gravity_compensation`, `velocity_feedforward`, `approach_speed`, `park_on_disconnect` |

Both types support the Studio zero-pose calibration step (`set_zero_position()`), which disables
torque and stores the arm's current pose as zero on every motor.

## Control

In MIT mode every motor runs a PD law at its own rate:

```text
tau = kp * (q_ref - q) + kd * (dq_ref - dq) + tau_ff
```

A plain PD law sags under gravity by `gravity / kp` and lags a moving target by `kd / kp` seconds.
The drivers fill both feedforward terms, the way Trossen's controller does for the WidowX AI:

- **Gravity compensation** (`gravity_compensation`, default 1): `tau_ff` is the gravity torque of
  the commanded pose, computed from the bundled URDF's link masses, times this share (0 to 1). Weight
  the URDF does not include (a wrist camera, a grasped object) is left to the PD gains.
- **Velocity feedforward** (`velocity_feedforward`, default 0.3): `dq_ref` is this share (0 to 1) of
  the smoothed velocity of the commanded targets, so `kd` holds the arm back less behind a moving
  target. On a real RS arm the full velocity (1) made the arm overshoot fast stops; 0.3 keeps most
  of the lag reduction without it.

Both apply to MIT mode only: `ReBotB601RS` always, `ReBotB601DM` with `control_mode="mit"`. DM's
POS_VEL mode runs the motor's own position loop, which has no feedforward input.

More behaviours apply to both modes:

- **Hold on enable**: when torque is enabled (on connect, or by `enable_torque()`), the driver
  immediately commands the measured pose. An enabled motor otherwise runs its power-up command of
  zero stiffness and torque, and the arm would hang limp until the first action arrives.

- **Start-up approach** (`approach_speed`, default 30 °/s): after torque is enabled, the first
  command eases the arm from where it is to the commanded pose along a straight joint-space line,
  then the driver tracks commands directly. A command that jumps further than any real motion
  (faster than 480 °/s, or more than 24° at once) eases in the same way. Set `-1` to jump straight
  there.
- **Park on disconnect** (`park_on_disconnect`, default on): before torque is released, the arm
  folds into its rest (zero) pose in two smooth stages at up to 30 °/s: the base
  and wrist first, then the shoulder and elbow. In MIT mode it then fades stiffness and gravity
  feedforward out over a second while keeping damping, so a link the rest pose does not support
  (such as the wrist) sinks onto its support slowly. It is skipped while torque is already off and
  stops early if a joint is blocked. Without it, the arm falls when torque is released.
- **Motion limits** (`motion_limits`, default on): every arm command follows its target within
  per-motor speed and acceleration limits (150 °/s and 1000 °/s² for RS-06 and 4340P, twice that for
  RS-00 and 4310), braking in time so it does not overshoot a target that holds still. A light
  leader arm can be swung much faster than the follower should move.
- **Dropout detection**: if every arm motor reports no torque while the arm is more than 5° from its
  command for 10 reads, `get_observation()` raises `ConnectionError` (see [Troubleshooting](#troubleshooting)).

`set_control()` changes `gravity_compensation`, `velocity_feedforward`, `motion_limits` and per-joint
MIT gains while the arm runs, and returns the settings in effect:

```python
robot.set_control(velocity_feedforward=0.0, mit_kd={"shoulder_lift": 12.0})
```

The default MIT gains:

| Joint         | RS `kp` | RS `kd` | DM `kp` | DM `kd` |
| ------------- | ------- | ------- | ------- | ------- |
| shoulder_pan  | 50      | 3       | 120     | 5       |
| shoulder_lift | 150     | 10      | 120     | 5       |
| elbow_flex    | 150     | 10      | 120     | 5       |
| wrist_flex    | 50      | 5       | 30      | 2       |
| wrist_yaw     | 50      | 4       | 30      | 2       |
| wrist_roll    | 50      | 4       | 30      | 2       |
| gripper       | 30      | 0.8     | 8       | 1       |

The RS gains are Seeed's and LeRobot's RobStride defaults. The DM gains are Seeed's Damiao values
with the shoulder and elbow damping capped at 5 and the wrists stiffened from 18 to 30. A Damiao
MIT frame (and an RS-00 one) cannot encode damping above 5, and the drivers reject gains above a
motor's range instead of letting `motorbridge` clamp them silently.

The RS gripper servos on the motor itself and the firmware caps its torque (`limit_torque`) at
`gripper_mit_torque_limit` (1.5 N·m) while it moves and `gripper_mit_hold_torque_limit` (0.5 N·m)
once it stalls, for example on a grasped object. `gripper_max_speed` (400 deg/s) limits how fast
its target moves, and so how hard the jaws hit an object; 3D-printed fingertips broke at the
unlimited speed (about 1000 deg/s). On disconnect the driver restores the motor's full torque range
after letting the gripper go.

## Zero-Pose Calibration

`set_zero_position()` on either B601 variant disables torque and stores the arm's current pose as zero on
every motor. Physical AI Studio runs it from its calibration step when you add a B601 follower:
move the arm into its folded rest pose with the gripper closed, then set zero.

## URDF Assets

Bundled URDF descriptions for gravity compensation and kinematics:

```python
from physicalai_rebot_b601_plugin import get_urdf_path

urdf_dir = get_urdf_path()

# B601-DM / fixend arm (for gravity compensation)
dm_urdf = urdf_dir / "rebot-b601-dm" / "urdf" / "reBot-DevArm_fixend.urdf"

# B601-RS arm
rs_urdf = urdf_dir / "rebot-b601-rs" / "urdf" / "00-arm-rs_asm-v3.urdf"

```

| URDF            | Model            | Use                                    |
| --------------- | ---------------- | -------------------------------------- |
| `rebot-b601-dm` | B601-DM (fixend) | Gravity compensation for `ReBotB601DM` |
| `rebot-b601-rs` | B601-RS v3       | Kinematics for `ReBotB601RS`           |

`rebot-b601-rs/urdf/00-arm-rs_asm-v3_joint_frame.urdf` is a copy of the RS URDF with every arm
axis reversed to match the joint frame `ReBotB601RS` reports. Studio uses it for the 3D preview and
the driver for gravity compensation. The RS link masses are the ones Seeed corrected and checked
against holding torques measured on a real arm (reBotArm_control_py, July 2026).

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common connection, motor communication, joint
behaviour, installation, and runtime issues.

## Development

```bash
uv sync
uv run pytest plugins/robots/physicalai-rebot-b601-plugin/tests/
```

## Acknowledgments

URDF models for the reBot Arm B601 are from the
[reBotArm_control_py](https://github.com/vectorBH6/reBotArm_control_py) project,
released under the MIT License by vectorBH6.
