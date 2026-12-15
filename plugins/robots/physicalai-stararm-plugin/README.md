---
sidebar_position: 4
sidebar_label: Star Arm
---

# PhysicalAI Star Arm Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/robots/physicalai-stararm-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-stararm-plugin.svg)](https://pypi.org/project/physicalai-stararm-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-stararm-plugin.svg)](https://pypi.org/project/physicalai-stararm-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-stararm-plugin
```

Fashion Star Arm 102 plugin for [PhysicalAI](https://github.com/openvinotoolkit/physicalai). This package provides Star Arm 102-LD/102-HD leaders and a Star Arm 102-FL follower, and registers all variants with [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/stararm-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/stararm-hardware-light.png" />
    <img alt="Star Arm 102 robot hardware" src="docs/stararm-hardware.png" width="640" />
  </picture>
</div>

## Supported Hardware

| Driver class           | Role / Hardware                                                             | Studio catalog type       | Interface                   |
| ---------------------- | --------------------------------------------------------------------------- | ------------------------- | --------------------------- |
| `StarArm102LDLeader`   | Star Arm 102-LD leader for read-only teleoperation input                    | `StarArm_102_LD_Leader`   | USB serial (`/dev/ttyUSB*`) |
| `StarArm102HDLeader`   | Star Arm 102-HD leader with passive mode (default) and optional assist mode | `StarArm_102_HD_Leader`   | USB serial (`/dev/ttyUSB*`) |
| `StarArm102FLFollower` | Star Arm 102-FL follower for position control                               | `StarArm_102_FL_Follower` | USB serial (`/dev/ttyUSB*`) |

### Features

- Star Arm 102-LD leader driver (`StarArm102LDLeader`) for read-only teleoperation input
- Star Arm 102-HD leader driver (`StarArm102HDLeader`) with passive mode (default) and optional assist mode for hold/action commands
- Star Arm 102-FL follower driver (`StarArm102FLFollower`) for position control
- Studio catalog plugin entries for LD leader, HD leader, and FL follower
- Zero-pose calibration from Studio's calibration step
- Optional reBot B601 follower profile for leader conversion
- Bundled `stararm102` URDF package

## Installation

```bash
uv add physicalai-stararm-plugin
```

Requires Python 3.12 or newer.

## Quick Start

```python
from physicalai.robot import connect
from physicalai_stararm_plugin import StarArm102FLFollower

robot = StarArm102FLFollower(port="/dev/ttyUSB1", baudrate=1_000_000)

with connect(robot) as arm:
    obs = arm.get_observation()
    arm.send_action(obs.joint_positions)
```

### Run with the PhysicalAI CLI

```bash
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/teleop-hd-to-fl.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/teleop-ld-to-fl.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/read-joints-hd.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/read-joints-ld.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/read-joints-fl.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/move-joints-fl.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/hold-hd.yaml
uv run physicalai run --config plugins/robots/physicalai-stararm-plugin/examples/runtime/policy-follow-hd.yaml
```

## Physical AI Studio

Installing the package registers `StarArm_102_LD_Leader`,
`StarArm_102_HD_Leader`, and `StarArm_102_FL_Follower` in the Studio robot
catalog. Leader entries expose a follower-arm profile selector (`native` or
`b601`) and run zero-pose calibration from Studio's calibration step; followers
expose connection and command-interval settings.

## Follower Profiles

Star Arm leaders default to `follower_profile=None`, which preserves their native
joint frame. Set `follower_profile="b601"` when controlling a reBot B601 to emit
LeRobot-compatible actions: the profile applies directions
`[-1, -1, 1, 1, 1, -1, -6]` and clips to the B601 public limits, including a
`-270..0` degree gripper range.

The native default is suitable when a Star Arm leader controls a Star Arm 102-FL
follower.

## Zero-Pose Calibration

`StarArm102HDLeader.set_zero_position()` (also on the LD leader) stores the arm's current pose as
every servo's origin. Physical AI Studio runs it from its calibration step when you add a Star Arm
leader: move the leader into the same rest pose as the follower with the gripper closed, then set
zero.

## URDF Assets

```python
from physicalai_stararm_plugin import get_urdf_path

urdf_dir = get_urdf_path()
hd_urdf = urdf_dir / "stararm102" / "urdf" / "stararm102_hd_description.urdf"
```

The package also bundles `stararm102_ld_description.urdf` and
`stararm102_fl_description.urdf` for the LD leader and FL follower catalog
entries.

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common serial port, servo, and
motion issues.

## Development

```bash
uv sync
uv run pytest plugins/robots/physicalai-stararm-plugin/tests
```
