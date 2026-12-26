---
sidebar_position: 2
sidebar_label: Trossen
---

# PhysicalAI Trossen Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/robots/physicalai-trossen-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-trossen-plugin.svg)](https://pypi.org/project/physicalai-trossen-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-trossen-plugin.svg)](https://pypi.org/project/physicalai-trossen-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-trossen-plugin
```

Trossen WidowX AI robot drivers and Physical AI Studio catalog definitions for [PhysicalAI](https://github.com/openvinotoolkit/physicalai) and [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/trossen-leader-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/trossen-leader-hardware-light.png" />
    <img alt="Trossen WidowX AI leader arm" src="docs/trossen-leader-hardware.png" width="47%" />
  </picture>
  <span>&nbsp;&nbsp;&nbsp;&nbsp;</span>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/trossen-hardware.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/trossen-hardware-light.png" />
    <img alt="Trossen WidowX AI follower arm" src="docs/trossen-hardware.png" width="47%" />
  </picture>
</div>

## Supported Hardware

| Driver class       | Role / Hardware                                        | Studio catalog type                                                      | Interface                         |
| ------------------ | ------------------------------------------------------ | ------------------------------------------------------------------------ | --------------------------------- |
| `WidowXAI`         | Single-arm WidowX AI follower or leader                | `Trossen_WidowXAI_Follower`, `Trossen_WidowXAI_Leader`                   | Ethernet (robot IP address)       |
| `BimanualWidowXAI` | Left and right WidowX AI arm pair (follower or leader) | `Trossen_Bimanual_WidowXAI_Follower`, `Trossen_Bimanual_WidowXAI_Leader` | Ethernet (two robot IP addresses) |

### Features

- Single-arm and bimanual Trossen WidowX AI follower and leader drivers
- Physical AI Studio catalog entries for single-arm and bimanual robots
- IP-address connection configuration with network ping probes
- Visual identification by cycling the gripper
- Bundled generated URDFs and mesh assets for catalog entries

## Installation

```bash
uv add physicalai-trossen-plugin
```

The plugin depends on `trossen-arm`. That SDK does not currently publish
wheels for Python 3.14+, so use Python 3.12 or 3.13 when controlling a robot.
The package requires Python `>=3.12,<3.14`.

## Quick Start

```python
from physicalai_trossen_plugin import WidowXAI

robot = WidowXAI(ip="192.168.1.100", role="follower")
```

For two arms, construct `BimanualWidowXAI` from left and right `WidowXAI`
instances. Installing this distribution also registers the Trossen entries in
the Physical AI Studio robot catalog.

## Physical AI Studio

The package registers four catalog types: `Trossen_WidowXAI_Follower`,
`Trossen_WidowXAI_Leader`, `Trossen_Bimanual_WidowXAI_Follower`, and
`Trossen_Bimanual_WidowXAI_Leader`. Single-arm entries take one robot IP
address; bimanual entries take left and right IP addresses. Studio checks
online status by pinging the configured addresses and can visually identify
robots by opening and closing the gripper.

## URDF Assets

This package vendors the generated URDFs and mesh assets required by its
catalog entries from Trossen `trossen_arm_description` revision
`21d8b360c211c2ad8a065d8f462cbec0207626e7`. The source license is preserved
at [`urdf/LICENSE`](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/robots/physicalai-trossen-plugin/urdf/LICENSE).

```python
from physicalai_trossen_plugin import get_urdf_path

urdf_root = get_urdf_path()
single_arm_follower = urdf_root / "urdf/generated/wxai/wxai_follower.urdf"
single_arm_leader = urdf_root / "urdf/generated/wxai/wxai_leader_left.urdf"
bimanual_follower = urdf_root / "urdf/generated/stationary_ai.urdf"
bimanual_leader = urdf_root / "urdf/generated/stationary_ai_leader.urdf"
```

The single-arm leader catalog entry uses the left-handed leader model. The
bimanual leader model includes left- and right-handed leader arms.

## Development

```bash
uv sync
uv run pytest plugins/robots/physicalai-trossen-plugin/tests
```
