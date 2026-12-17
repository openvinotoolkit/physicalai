# PhysicalAI Franka Plugin

[Franka Research 3](https://franka.de/research) robot arm plugin for [PhysicalAI](https://github.com/openvinotoolkit/physicalai). It registers single-arm and bimanual FR3 followers with [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio).

[![PyPI version](https://img.shields.io/pypi/v/physicalai-franka-plugin.svg)](https://pypi.org/project/physicalai-franka-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-franka-plugin.svg)](https://pypi.org/project/physicalai-franka-plugin/)

## Features

- Concrete implementation of the `Robot` protocol — no inheritance or registration required
- 7-DOF FR3 follower over the Franka Control Interface (FCI) via the official `pylibfranka` bindings
- Bimanual left/right FR3 follower with deterministic left-then-right action layout
- Optional Franka Hand gripper commanded by width as an extra action element
- 1 kHz control loop in its own process (and the Franka Hand in another), so other
  Python work such as a teleoperation leader cannot stall it
- Torque-mode joint impedance by default, with the gains of Franka's GELLO controller;
  a jerk-limited tracker turns each target into a smooth trajectory
- Passive GELLO / GELLO Duo leaders, with a calibration command that never moves anything
- Bundled FR3 URDF for the PhysicalAI Studio 3D viewer

## Hardware

| Class               | Arm                                         | Protocol              | Units                                             |
| ------------------- | ------------------------------------------- | --------------------- | ------------------------------------------------- |
| `FrankaFR3`         | FR3 follower (7-DOF + optional Franka Hand) | FCI via `pylibfranka` | Arm positions in degrees; gripper width in meters |
| `BimanualFrankaFR3` | Left/right FR3 followers                    | Two FCI connections   | Left arm values followed by right arm values      |

## Installation

```bash
uv add physicalai-franka-plugin[franka]
```

`pylibfranka` is an optional extra because its wheels currently target Python
3.9–3.12 only. Install the plugin without the extra to use the catalog and
driver classes on any supported Python; add the extra (on Python ≤ 3.12) to
control a real robot.

## Quick start

```python
import numpy as np
from physicalai.robot import Robot, connect
from physicalai_franka_plugin import FrankaFR3

robot = FrankaFR3(host="172.16.0.2", gripper_enabled=False)

with connect(robot) as arm:
    obs = arm.get_observation()
    action = obs.joint_positions.copy()
    arm.send_action(action)
```

All classes satisfy `isinstance(robot, Robot)` — no inheritance or registration
required. Use with `physicalai.robot.connect` and `physicalai.robot.verify_robot`.

## Dynamics factor

In Studio's advanced FR3 settings, **Dynamics Factor** (`dynamics_factor`)
scales the tracker's joint velocity, acceleration and jerk limits. Use a value
greater than `0` and at most `1`. For a bimanual FR3, it applies to both arms.
Increasing the default from `0.3` to `0.7` reduced the lag between the GELLO
leader and the FR3 follower to a more acceptable level during teleoperation.

**Upgrading:** Studio and the Python driver now use `0.7` whenever the field
is omitted, including in previously saved configurations. The arm can move
and accelerate faster than before. Review the setting before enabling motion.
Set `0.3` explicitly to retain the previous limits. Explicit values are preserved.

The standalone GELLO teleoperation example keeps a more conservative default
of `0.3` for initial setup. Its `--dynamics-factor` option overrides that value.

## Run with the PhysicalAI CLI

The [PhysicalAI CLI](https://github.com/openvinotoolkit/physicalai) `run`
subcommand executes a `RobotRuntime` from a YAML config:

```bash
uv run physicalai run --config packages/physicalai-franka-plugin/examples/runtime/move-joints.yaml
uv run physicalai run --config packages/physicalai-franka-plugin/examples/runtime/read-joints.yaml
uv run physicalai run --config packages/physicalai-franka-plugin/examples/runtime/bimanual-read-joints.yaml
```

Press `Ctrl+C` to stop. The arm WILL move with `move-joints.yaml` — keep the
workspace clear.

## Gello DUO teleoperation

Studio checks Franka Desk reachability on port 443 for each control unit.
Both must respond for a bimanual FR3 to appear online. This does not confirm
FCI activation or motion readiness. GELLO Duo requires two distinct adapters;
a serial alias and its device node count as one adapter.

`GelloLeader` and `BimanualGelloLeader` are passive USB/serial drivers for the
Franka seven-axis GELLO and GELLO Duo. Each arm uses IDs 1–7 for joints and ID
8 for the trigger. The default calibration matches the preassembled Franka
GELLO; custom values can be pasted as JSON in Studio’s advanced **Calibration**
field.

Studio's GELLO and GELLO Duo builders use the FR3's joint names so their
teleoperation actions match the follower and recorded dataset. Standalone
leaders retain `joint_0` through `joint_6` per arm by default; the
optional `joint_names` argument changes labels only, not ordering or units.

The last value of each arm is the trigger as a fraction: 1 released, 0 fully
pressed. `gripper_open_width_m` turns it into a Franka Hand width command in
meters, the unit `FrankaFR3` takes: the fraction times the given width.
Studio's GELLO builders set it to 0.08 m, because Studio sends the leader's
values to the follower unchanged.

`FrankaFR3` moves the fingers to a commanded width above 0.04 m, so the hand
follows the first half of the trigger. At or below 0.04 m it grasps with
`gripper_force_n`, closing until the fingers meet an object, and holds until
the command opens strictly past 0.048 m. Exactly 0.048 m retains the grasp.
Crossing either threshold takes precedence over the 0.5 mm positioning
deadband. Commands matching the measured width preserve the current hold.

On connection, the driver reads the hand's grasp status. A rejected command,
communication failure or unconfirmed change is logged and leaves the last
confirmed grasp state in effect. Repeating the same target does not retry it;
send a changed command to request another operation. Gripper widths must be finite.

### Teleoperating with the example script

`examples/gello_teleop.py` wraps the drivers in a teleoperation workflow:
`--probe` and `--dry-run` (read only), `--align` (guides the GELLO onto the
robot's pose joint by joint), `--joints 1,2` (only these joints follow), a slow
catch-up to the GELLO pose before tracking, and `--park` (joint-by-joint moves to
a pose or `--home`). Start with one arm and one joint:

```bash
python examples/gello_teleop.py --align --joints 1 \
  --right-host 172.16.1.41 --right-port /dev/serial/by-id/usb-ROBOTIS_OpenRB-150_...
```

Hold the GELLO near the robot's pose: the robot cannot reach the GELLO's folded
rest pose. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for the real-time PC
checklist.

### Calibrating a GELLO

Use the non-actuating calibration command after self-assembly, motor/flange
changes, or when the default mapping does not match the physical leader:

```bash
physicalai-gello-calibrate \
  --port /dev/serial/by-id/usb-ROBOTIS_OpenRB-150_... \
  --side left \
  --output left-gello-calibration.json
```

For a Duo, run it once per USB adapter using `--side left` and `--side right`.
The command pings IDs 1–8, disables torque, reads the official reference pose,
captures released and pressed trigger positions, displays the generated JSON,
and writes only after confirmation. Upload the result through Studio’s
advanced JSON field; it is not read from a runtime filesystem path.

It never enables torque or sends a position command. Use `/dev/serial/by-id/`
paths rather than transient `/dev/ttyACM*` names.

For exact offsets, match a robot whose joints sit on their marks (`--robot
HOST`, read only) or mirror the other, calibrated arm of a Duo
(`--mirror-port`, `--mirror-calibration`); see [calibration.md](calibration.md).

The bundled GELLO visual assets are not collision-certified; verify the physical
mounting and link geometry before using them for collision-sensitive setup.

## Home pose

The `hold_command_mask` tells Studio to retain the last hand command when
control stops, even with no home pose. This requires the Web gripper-hold change.

With the gripper enabled, connection waits up to 15 seconds for the first
hand measurement before starting arm control. Missing or invalid feedback
fails the connection instead of treating an unknown width as closed.
For arm-only operation, explicitly disable the gripper (`gripper_enabled=False`).

The plugin supplies the home pose and session default. The **Send To Home Pose**
button and **Auto-home** switch require the companion Physical AI Studio Web
changes on `feat/auto-home`. Installing the plugin alone does not add these controls.

`FrankaFR3(home_pose_deg=[...])` takes seven joint angles in degrees and
reports them as `home_positions`, in the order of `joint_names`. The gripper
element is NaN so the arm trajectory preserves the last hand command.
By default, Studio commands the hand to open to 80 mm while the arm moves
home. After a successful move, homing accepts a fresh width of at least
76.5 mm if the hand reports no grasp. This tolerance does not affect
ordinary gripper commands. **Held objects may drop along the path.** Studio reports an opening
failure or timeout without stopping the arm. The arm may reach home with
the object still held.

Turn off **Open gripper while homing** in the FR3 advanced settings
(`open_gripper_on_home=False`) to keep the last hand command during both
**Send To Home Pose** and **Auto-home**. Reload a connected environment
after saving. For a bimanual FR3 the setting applies to both hands.

In Studio, the FR3's advanced **Home Pose** setting holds the angles separated
by commas. It defaults to the FR3's standard home, `0, -45, 0, -135, 0, 90, 45`;
disable **Auto-home by default** before clearing the pose. Studio's **Auto-home** switch moves the arm
there when teleoperation is switched off. The move is a straight line in joint
space with no collision checking, so choose a pose the arm can reach safely
from anywhere in your workspace.

The advanced **Auto-home by default** setting starts each session with the
switch on. It is off by default and can be changed in the session. In Python,
`auto_home` must be a boolean, and `auto_home=True` requires `home_pose_deg`.

## Control CPU

`FrankaFR3(cpu=24)` pins the process that runs the 1 kHz control loop to one
CPU core, such as a core isolated from the scheduler with `isolcpus`.
`cpu=[5, 6, 7, 8]` lets it run on any of several cores instead; the scheduler
may then move it between them, and each move can make a cycle late. Without
`cpu` the loop inherits the parent's allowed cores. Explicit pinning requires
Linux affinity support. Python accepts integer core IDs from 0 through 8191,
not strings, booleans or floats. `set_cpu` moves a running loop; that can
make one cycle late, so do it while the arm is at rest. The Franka Hand's
process is not pinned.

In Studio, the FR3's advanced **Control CPU** setting holds one core, a list
such as `5,6,7,8`, a range such as `5-8`, or a mix such as `2,5-8`. The
bimanual FR3 has one setting per arm, and the arms must not share a core.
Studio checks all requested cores when building the driver. The driver verifies
the effective affinity at startup and after live changes. If an update fails,
it attempts to restore each affected thread's previous mask on both arms and
reports any rollback failure. A successful change is included in exported
driver configurations. Swapping cores between arms requires a reconnect so
neither arm has to share a pinned core during the change.

Applying a saved change to an idle, connected follower via `apply_settings`
requires the Studio Web companion `feat/apply-saved-robot-settings`. Without
it, reconnect the driver to use the saved settings. The separate Web branch
`feat/avoid-isolated-cpus` keeps Studio background work off isolated cores;
it is not required for driver pinning.

## URDF Model

Bundled FR3 description for the PhysicalAI Studio 3D viewer:

```python
from physicalai_franka_plugin import get_urdf_path

fr3_urdf = get_urdf_path() / "franka_description" / "urdf" / "fr3.urdf"
```

| URDF                 | Model             | Use                          |
| -------------------- | ----------------- | ---------------------------- |
| `franka_description` | Franka Research 3 | 3D preview and joint mapping |

## Development

```bash
uv sync
uv run pytest packages/physicalai-franka-plugin/tests/
```

## Acknowledgments

The FR3 URDF and meshes are from the
[franka_description](https://github.com/frankarobotics/franka_description)
repository, Copyright Franka Robotics GmbH, released under the Apache License 2.0
(see the bundled `urdf/franka_description/LICENSE`).
