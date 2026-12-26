---
sidebar_position: 99
sidebar_label: LeRobot
---

# PhysicalAI LeRobot Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/robots/physicalai-lerobot-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-lerobot-plugin.svg)](https://pypi.org/project/physicalai-lerobot-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-lerobot-plugin.svg)](https://pypi.org/project/physicalai-lerobot-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-lerobot-plugin
```

Bridges [LeRobot](https://github.com/huggingface/lerobot) robot and teleoperator configs into [PhysicalAI](https://github.com/openvinotoolkit/physicalai), the Python library and runtime for robot control, transport, and CLI workflows. It registers with [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio), the application that discovers catalog plugins and provides robot setup, teleoperation, and workflow experiences.

## Overview

This plugin lets Studio users select supported LeRobot hardware from a
schema-driven UI, auto-resolve serial devices, and run them through a
PhysicalAI-compatible adapter without writing robot-specific glue code.

Each installed LeRobot follower robot and teleoperator is registered as a
Studio catalog entry:

- follower type: `LeRobot_<follower_type>_Follower`
- leader type: `LeRobot_<teleoperator_type>_Leader`

### Features

- Bridges LeRobot follower robots and teleoperator configs into the PhysicalAI
  runtime, transport, and CLI.
- Registers installed LeRobot followers and leaders in the Physical AI Studio
  catalog.
- Generates payload models dynamically from LeRobot config dataclasses,
  including nested and bimanual configs.
- Resolves serial ports through Studio's schema-driven connection UI.
- Raises structured `RobotCalibrationError` failures that Studio reports as
  `robot_calibration_required`.
- Supports opt-in third-party LeRobot extensions via
  `TRUST_UNVERIFIED_PLUGIN=1`.

## Installation

Requires Physical AI Runtime 0.4.0 or newer for structured calibration errors.

```bash
uv add physicalai-lerobot-plugin
```

## Quick Start

### Run with the PhysicalAI CLI

The [PhysicalAI CLI](https://github.com/openvinotoolkit/physicalai) `run`
subcommand executes a `RobotRuntime` from a YAML config. The bundled config
teleoperates a LeRobot follower with its matching leader teleoperator:

```bash
uv run physicalai run --config plugins/robots/physicalai-lerobot-plugin/examples/runtime/teleop.yaml
```

The example uses the `so101_follower` / `so101_leader` pair; set `config_type`
and `config_kwargs` to any of the bundled follower/leader types below. Press
`Ctrl+C` to stop.

## Physical AI Studio

Installing this package registers each bundled LeRobot follower and
teleoperator as a [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio)
catalog entry through the `physicalai.studio.catalog_plugins` entry point.
Studio lists them as `LeRobot_<follower_type>_Follower` and
`LeRobot_<teleoperator_type>_Leader`, builds payload forms from their LeRobot
config dataclasses, and reports calibration problems as
`robot_calibration_required`.

## Calibration

Adapter connections are non-interactive, including CLI connections. Calibrate
the robot using LeRobot's terminal workflow before connecting from Studio or
the PhysicalAI runtime. The adapters do not automatically recalibrate or write
saved calibration values to motors when they differ.

LeRobot selects `<id>.json` beneath `calibration_dir`. With a null directory,
it uses its environment-dependent default and the device's internal name;
that name can differ from the registered config type (for example,
`so101_leader` uses `so_leader` in LeRobot 0.6). To reuse an existing file,
set `calibration_dir` to its containing directory and `id` to its filename
without `.json`.

Missing, invalid, empty, or mismatched calibration raises a structured
`RobotCalibrationError`. Missing and mismatched calibration include the
device's resolved file path when available. Studio reports these as
`robot_calibration_required` with setup guidance instead of a generic
connection failure. Calibration-free devices remain supported.

## Third-party LeRobot extensions

Install this package first, then install a LeRobot extension into the same
Python environment. Extensions are unverified and are not imported by default.
To trust all installed LeRobot extensions, set `TRUST_UNVERIFIED_PLUGIN=1`
before starting the CLI or Studio. This executes package code from extensions
with names that start with `lerobot_robot_` or `lerobot_teleoperator_`.

For example, after installing a compatible LeSlider package, its registered
follower and leader types appear automatically in the Studio catalog. An
extension must import its config registration code from its package root and
use LeRobot's `register_subclass(...)` mechanism. Hardware SDK dependencies
remain the responsibility of the extension package.

## Bundled LeRobot followers

- `bi_so_follower`
- `bi_rebot_b601_follower`
- `bi_openarm_follower`
- `so100_follower`
- `so101_follower`
- `koch_follower`
- `omx_follower`
- `hope_jr_hand`
- `hope_jr_arm`
- `openarm_follower`
- `rebot_b601_follower`
- `reachy2`
- `earthrover_mini_plus`
- `unitree_g1`
- `lekiwi`
- `lekiwi_client`

## Bundled LeRobot leader teleoperators

- `so100_leader` (for `so100_follower`)
- `so101_leader` (for `so101_follower`)
- `koch_leader` (for `koch_follower`)
- `omx_leader` (for `omx_follower`)
- `openarm_leader` (for `openarm_follower`)
- `rebot_102_leader` (for `rebot_b601_follower`)
- `reachy2_teleoperator` (for `reachy2`)

## Payload models

### How payload fields are built

Payload classes are generated dynamically from each LeRobot config dataclass.

1. Fields are derived directly from the selected LeRobot config dataclass.
2. Complex fields are supported recursively:
   - nested dataclasses, `dict[...]`, `list[...]`, tuples, optional/union types
3. Required/default behavior:
   - fields without dataclass defaults are required
   - fields with defaults/factories are optional in payload
4. Runtime endpoint resolution:
   - `port` fields are resolved at build time through the Studio factory when
     possible (including nested bimanual arm configs)
   - for configs with a serial `port` field, the schema is annotated with a
     Studio "Select robot" connection section bound to that `port`; the payload
     model itself adds no extra Studio fields

### Common payload fields

There is no fixed cross-robot payload contract anymore. Fields come from the
selected LeRobot config type.

### Payload examples

#### 1) `LeRobot_so100_follower_Follower`

```json
{
  "port": "/dev/ttyACM0",
  "disable_torque_on_disconnect": true,
  "use_degrees": true,
  "id": "so100-main"
}
```

#### 2) `LeRobot_hope_jr_hand_Follower`

```json
{
  "port": "/dev/ttyACM1",
  "side": "left",
  "disable_torque_on_disconnect": true,
  "id": "hope-left-hand"
}
```

#### 3) `LeRobot_bi_so_follower_Follower` (nested bimanual config)

```json
{
  "left_arm_config": {
    "port": "/dev/ttyACM0",
    "disable_torque_on_disconnect": true
  },
  "right_arm_config": {
    "port": "/dev/ttyACM1",
    "disable_torque_on_disconnect": true
  },
  "id": "bi-so-main"
}
```

## Notes

- Test-only robots are intentionally not registered by this plugin.
- Payload models are generated from LeRobot config dataclasses, so fields can
  differ by robot type.

## Development

```bash
uv sync
uv run pytest plugins/robots/physicalai-lerobot-plugin/tests
```

See the repository's [contribution guide](https://github.com/openvinotoolkit/physicalai/blob/main/CONTRIBUTING.md) for development information.
