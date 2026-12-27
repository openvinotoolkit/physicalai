# Add Runtime Callbacks

Use callbacks when you need product-specific behavior around the runtime loop.

The following example records observations and actions.

```python
class RecordingCallback:
    def on_action_ready(self, *, action, step):
        recorder.write_policy_action(step, action)
        return action

    def on_action_sent(self, *, action, step):
        recorder.write_sent_action(step, action)
```

Attach the callback when you construct the runtime.

```python
runtime = RobotRuntime(
    robot=robot,
    action_source=PolicySource(model=model, execution=execution),
    fps=30,
    callbacks=[RecordingCallback()],
)
```

The same callback instances receive every `run()` performed before the runtime is disconnected. Use the `start` and `shutdown` lifecycle events to separate per-run state. `RobotRuntime.disconnect()` or context exit closes callback resources exactly once and permanently disposes that runtime.

## Limit outgoing actions

`ActionLimitsCallback` checks every action before it is sent to the robot. It rejects non-finite values and
can bound each joint's position (`joint_min` / `joint_max`) and its change per tick (`max_step_delta`). Bounds
are a scalar for every joint or one value per joint.

```python
from physicalai.runtime import ActionLimitsCallback, LowPassFilterCallback

limits = ActionLimitsCallback(
    joint_min=[-1.5, -1.5, -1.5, -1.5, -1.5, 0.0],
    joint_max=[1.5, 1.5, 1.5, 1.5, 1.5, 1.0],
    max_step_delta=0.05,
    on_violation="raise",
)

runtime = RobotRuntime(
    robot=robot,
    action_source=PolicySource(model=model, execution=execution),
    fps=30,
    callbacks=[LowPassFilterCallback(alpha=0.5), limits],  # limits last
)
```

The same callback in a runtime YAML:

```yaml
runtime:
  # robot, action_source, cameras, fps ...
  callbacks:
    - class_path: physicalai.runtime.LowPassFilterCallback
      init_args:
        alpha: 0.5
    - class_path: physicalai.runtime.ActionLimitsCallback # keep last
      init_args:
        joint_min: [-1.5, -1.5, -1.5, -1.5, -1.5, 0.0]
        joint_max: [1.5, 1.5, 1.5, 1.5, 1.5, 1.0]
        max_step_delta: 0.05
        on_violation: raise
```

Use `class_path` for each callback, including `AsyncCallback.inner`. A bare string such as
`- physicalai.runtime.ConsoleCallback` fails at startup.

If an error says `callbacks[1]` was not instantiated, check the second entry's `class_path` and `init_args`.
For `ActionLimitsCallback`, check that `joint_min` is less than or equal to `joint_max` for every joint.

Choose what happens on a violation:

- `on_violation="raise"` (default) raises `ValueError` and stops the run before the action is sent.
- `on_violation="clip"` clips the action into range and sends it. The first clip, then at most one per second,
  is logged as a warning, and the total number of clipped actions is logged when the run shuts down.
  Non-finite values still raise, because there is no meaningful value to clip them to.

**Always list `ActionLimitsCallback` last in `callbacks`.** Callbacks run in list order, so any callback after
it can change the action again without being checked. The runtime logs a warning when a callback with
`on_action_ready` is listed after it.

`max_step_delta` is measured from the last action that was actually delivered to the robot; a send that fails
does not move the baseline. The baseline is cleared at the start of every `run()`, so the first action of a run
is only checked against the joint limits.

This callback is a software guardrail, not a functional safety mechanism. See
[Security Model](../../getting-started/security.md#action-validation-currently-varies-by-robot-driver).

## Console and JSONL output

Use the built-in callbacks to print runtime events and record them locally:

```python
from physicalai.runtime import ConsoleCallback, JsonlCallback

runtime = RobotRuntime(
    robot=robot,
    action_source=PolicySource(model=model, execution=execution),
    fps=30,
    callbacks=[ConsoleCallback(), JsonlCallback("runtime.jsonl")],
)
```

These replace the removed `physicalai.runtime.observer` module and its standalone CLI. Console and JSONL callbacks consume events in the runtime process without opening a Zenoh session. JSONL output uses the callback format (`type` rather than the old observer's `topic` field); set `record_chunks=True` on `JsonlCallback` to include inference chunks.

## Monitor the Runtime in Rerun

Install the optional visualization dependencies:

```bash
uv sync --extra observer-rerun
```

Add `RerunCallback(mode="spawn")` to your runtime's `callbacks` list. The **Monitoring** sidebar contains separate Inference Latency, System, and GPU sections, in that order. System and GPU collection are scheduled at most once per second; inference statistics update with each completed inference. CPU percentages use the total capacity of all host logical cores. The adjacent **CPU %** and **GPU %** tabs plot utilization history using the same samples: host/process CPU and one GPU series per vendor/device ID. Unsupported GPU counters do not produce numeric samples, so missing data is never logged as zero. The charts follow the recording's selected wall-clock or step timeline and do not issue additional GPU queries.

GPU monitoring uses read-only vendor commands found on `PATH`:

- **NVIDIA:** `nvidia-smi` (installed with the NVIDIA driver) reports utilization, used/total memory, and temperature.
- **Intel:** `xpu-smi` ([Intel XPU Manager](https://github.com/intel/xpumanager)) reports utilization, used memory, and temperature.

The sidebar includes all GPUs reported by each installed tool. Intel support depends on the GPU, driver, operating system, and tool version; not every integrated GPU exposes these counters. Intel memory can include shared system memory, so it is not labeled dedicated VRAM. Unsupported metrics show **N/A** rather than zero. Missing tools, drivers, or permissions produce an availability message and do not prevent runtime use. The callback never requests `sudo` or changes GPU settings.

GPU commands run on a single background worker, with a three-second timeout per command. A slow query cannot block the control thread, and new samples are not queued while a previous query is pending. Closing the runtime cancels queued queries without waiting for an in-flight command. Vendor tools still consume resources; measure monitoring overhead on the target hardware.

As a general rule, keep workflow-specific logic in callbacks unless the same behavior becomes a reusable runtime primitive.
