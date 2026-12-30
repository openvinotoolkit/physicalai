# Robots

Robots implement a structural interface, so inheritance is not required.

```python
from __future__ import annotations

import numpy as np

from physicalai.robot import RobotObservation


class MyRobot:
    joint_names = ["shoulder", "elbow", "wrist"]

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def get_observation(self) -> RobotObservation: ...
    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None: ...
    def is_connected(self) -> bool: ...

    @property
    def device_ids(self) -> tuple[str, ...]: ...
```

## Loading from YAML

A robot named by `class_path` in a config is checked more strictly than one passed to `RobotRuntime` in Python. Its method signatures must have the same type annotations as the `Robot` protocol:

- Annotate every parameter and return type, as in the example above.
- Declare `RobotObservation` as the return type of `get_observation()`. The object you return can still be your own class.
- Start the module with `from __future__ import annotations`. Without it, a `-> None` return type does not match the protocol.

Otherwise the config is rejected with `does not implement protocol Robot`.

## Observation

A robot observation should expose at least the following fields.

```python
joint_positions: np.ndarray
timestamp: float
sensor_data: dict[str, np.ndarray] | None
images: dict[str, Frame] | None
```

## Action Contract

`send_action()` receives a single action vector whose order matches `joint_names`.

```python
action.shape == (len(robot.joint_names),)
```

Robot implementations are responsible for leaving the hardware in a safe state on disconnect.

## Device Identity

`device_ids` lists the physical devices this instance exclusively owns. It is available after construction, before `connect()`, and comes from constructor parameters with no hardware I/O. Return one scheme-qualified id per device, for example `("serial:ttyUSB0",)`. Return `()` when the robot owns no exclusive device.
