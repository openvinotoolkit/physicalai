---
sidebar_position: 1
sidebar_label: SO-101
---

# PhysicalAI SO-101 Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/robots/physicalai-so101-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-so101-plugin.svg)](https://pypi.org/project/physicalai-so101-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-so101-plugin.svg)](https://pypi.org/project/physicalai-so101-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-so101-plugin
```

SO-101 robot catalog definitions, hardware drivers, and URDF assets for single-arm and bimanual SO-101 robots, built for [PhysicalAI](https://github.com/openvinotoolkit/physicalai) and integrated with [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/so101-leader-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/so101-leader-hardware-light.png" />
    <img alt="SO-101 leader arm" src="docs/so101-leader-hardware.png" width="47%" />
  </picture>
  <span>&nbsp;&nbsp;&nbsp;&nbsp;</span>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/so101-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/so101-hardware-light.png" />
    <img alt="SO-101 follower arm" src="docs/so101-hardware.png" width="47%" />
  </picture>
</div>

## Supported Hardware

| Driver class    | Role / Hardware                                     | Studio catalog type                              | Interface                      |
| --------------- | --------------------------------------------------- | ------------------------------------------------ | ------------------------------ |
| `SO101`         | Single-arm SO-101 follower or leader                | `SO101_Follower`, `SO101_Leader`                 | USB serial (Feetech servo bus) |
| `BimanualSO101` | Left and right SO-101 arm pair (follower or leader) | `BimanualSO101_Follower`, `BimanualSO101_Leader` | USB serial (two ports)         |

### Features

- Single-arm and bimanual SO-101 follower and leader support
- Normalized and degree body-joint units with a shared `unit` setting
- Calibration support via `SO101Calibration` and `SO101JointCalibration`
- Physical AI Studio catalog entries for single-arm and bimanual robots
- Bundled leader, follower, and bimanual URDF assets
- Bimanual calibration examples and a teleoperation Runtime recipe

## Installation

```bash
uv add physicalai-so101-plugin
```

Requires Python 3.12 or newer.

Installing the package registers `SO101_Follower`, `SO101_Leader`,
`BimanualSO101_Follower`, and `BimanualSO101_Leader` with the Physical AI
Studio robot catalog. It provides `SO101`, `BimanualSO101`, `SO101Calibration`,
and `SO101JointCalibration`.

## Quick Start

```python
from physicalai_so101_plugin import BimanualSO101, SO101

left = SO101(port="/dev/ttyUSB0", calibration="left-calibration.json")
right = SO101(port="/dev/ttyUSB1", calibration="right-calibration.json")
bimanual = BimanualSO101(left=left, right=right)
```

### Run with the PhysicalAI CLI

The repository provides calibration examples and a teleoperation recipe under
[`examples/`](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/robots/physicalai-so101-plugin/examples). Run the recipe from the repository root after editing
the serial ports and calibration paths:

```bash
uv run physicalai run --config plugins/robots/physicalai-so101-plugin/examples/runtime/bimanual_teleop.yaml
```

## Physical AI Studio

Installing the package registers `SO101_Follower`, `SO101_Leader`,
`BimanualSO101_Follower`, and `BimanualSO101_Leader` in the Studio robot
catalog. Single-arm entries support serial discovery or manual port entry,
optional uploaded calibration values (used as-is, skipping guided manual
calibration), and the **Joint units** selector. Bimanual entries require both
serial numbers and accept calibration JSON for each arm. Without calibration,
Studio builds the driver in raw-ticks mode; degree units require calibration.

## Degree-Mode Deployment and Teleoperation

Opt into body degree units through Python or a Runtime recipe:

```python
from physicalai_so101_plugin import SO101

leader = SO101("/dev/ttyACM0", role="leader", calibration="leader.json", unit="degrees")
follower = SO101("/dev/ttyACM1", calibration="follower.json", unit="degrees")
```

```yaml
class_path: physicalai_so101_plugin.SO101
init_args:
  port: /dev/ttyACM0
  role: leader
  calibration: leader.json
  unit: degrees
```

`unit` is the single units setting; there is no separate `use_degrees` flag.
Set both arms to matching units when teleoperating. Degree mode requires
calibration; explicit uncalibrated bringup still uses raw ticks. The default
remains normalized. Studio's single-arm SO101 catalog exposes the same
**Joint units** selector with help text explaining both choices. Existing payloads
without `unit` retain normalized behavior. The setup wizard continues streaming
normalized preview values regardless of the selected deployment units.

The convention matches LeRobot's degree conversion for non-inverted calibration:

- Body position: `(already_homed_tick - (range_min + range_max) / 2) * 360 / 4095`.
  Body reads are not clipped to the recorded range, and hardware homing is not
  subtracted again. Zero degrees is the recorded range midpoint, not an assumed
  fixed encoder tick or an absolute URDF joint angle.
- Body command: `int(degrees * 4095 / 360 + midpoint)`, truncating rather than
  rounding. Body conversion is not clipped to the recorded range; the existing
  driver's final 0–4095 encoder safety clamp still applies to hardware writes.
- The gripper **remains [0, 100]**, not degrees. Degree-mode gripper commands also
  use integer truncation. Observations remain canonically ordered float32 arrays.

These formulas are checked against numeric fixtures derived from
[LeRobot v0.6.0](https://github.com/huggingface/lerobot/blob/v0.6.0/src/lerobot/motors/motors_bus.py)
and the current SO leader `use_degrees` convention, without importing LeRobot in
the plugin or tests. Degree mode does not alter Runtime follower torque behavior,
setup torque-off behavior, or the existing normalized/inversion semantics.
This establishes units parity, not blanket driver equivalence: software/hardware
inversion, normal-driver error handling and disconnect behavior require separate
compatibility review. Policies and consumers must expect the selected mixed
body-degree/gripper-percentage units; normalized policies/previews are not
automatically converted.

## URDF Assets

This package vendors the `Simulation/SO101` directory from
[`TheRobotStudio/SO-ARM100`](https://github.com/TheRobotStudio/SO-ARM100) at
revision `fda892cba81032c46c40976a48c9ceadbf40a9ca`.

```python
from physicalai_so101_plugin import get_urdf_path

follower_urdf = get_urdf_path() / "so101-follower/so101_follower.urdf"
leader_urdf = get_urdf_path() / "so101-leader/urdf/so101_leader.urdf"
bimanual_follower_urdf = get_urdf_path() / "so101-follower/so101_bimanual_follower.urdf"
bimanual_leader_urdf = get_urdf_path() / "so101-leader/urdf/so101_bimanual_leader.urdf"
```

The bimanual models mount the left and right arms 0.4 m apart. Each model uses
the matching role-specific single-arm mesh tree. Leader meshes live beside the
URDFs under `so101-leader/urdf/meshes/`; leader descriptions include
the leader handle and trigger meshes.

## Development

```bash
uv sync
uv run pytest plugins/robots/physicalai-so101-plugin/tests
```
