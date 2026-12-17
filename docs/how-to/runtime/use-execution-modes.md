# Use Execution Modes

The `Execution` component decides where inference runs and how requests are scheduled.

## Synchronous

This mode runs inference in the runtime thread.

```python
from physicalai.runtime import SyncExecution

execution = SyncExecution()
```

This mode is appropriate for simple deployments and debugging. With the default `request_threshold=0.0`, synchronous
execution consumes the full action chunk before running inference again. Set a higher threshold, such as
`SyncExecution(request_threshold=0.5)`, to replan while actions remain in the queue.

## Thread Worker

This mode runs inference in a background thread.

```python
from physicalai.runtime import AsyncExecution

execution = AsyncExecution(request_threshold=0.5)
```

Use this mode when model latency should not block robot timing. `request_threshold` is the fraction of the action chunk still queued when the next inference starts. The control-loop rate stays on `RobotRuntime` as `fps`. Since inference backends typically release the GIL, thread-based execution works well for most use cases.

`AsyncExecution` warns when the robot holds its last action because the next chunk arrived late. The warning suggests a `request_threshold` that avoids this, or says that inference is too slow for any threshold to help. It appears the first time this happens in a run and then every 50th time, and only when the threshold is above 0.

## Real-Time Chunking

This mode runs real-time chunking on a background thread. Pair it with an `RTCActionQueue`.

```python
from physicalai.runtime import RTCActionQueue, RTCExecution

execution = RTCExecution(fps=30)
action_queue = RTCActionQueue()
```

`fps` here is the robot control rate `RTCExecution` uses to measure delay in action ticks. By default it times each request from observation publication to queue merge, using warmup timings until steady-state samples are available. In YAML, both objects sit under `action_source.init_args`:

```yaml
action_source:
  class_path: physicalai.runtime.PolicySource
  init_args:
    execution:
      class_path: physicalai.runtime.RTCExecution
      init_args:
        fps: 30
    action_queue:
      class_path: physicalai.runtime.RTCActionQueue
```

Use this mode for exports that expect real-time chunking inputs (`prev_chunk_left_over`, `inference_delay`, `max_guidance_weight` and `execution_horizon`).

## Match the Mode to the Export

An export made with real-time chunking (RTC) runs only under `RTCExecution`. An export without RTC runs only under `SyncExecution` or `AsyncExecution`. To run a policy both ways, export it twice: once with RTC and once without.

The manifest decides which kind an export is: Physical AI Studio lists the RTC inputs in the manifest's `input_features` exactly when it exports the graph with them, so an export whose `InferenceModel.input_features` include them is an RTC export.

Each mode checks this in `start()`, before any worker thread starts or any inference runs, and raises `ExecutionModeError` (a `ValueError`) on a mismatch:

- An RTC export under `SyncExecution` or `AsyncExecution`: `This model was exported with real-time chunking (RTC), so SyncExecution cannot run it: its manifest lists the RTC inputs (prev_chunk_left_over, inference_delay, max_guidance_weight, execution_horizon). Run it with RTCExecution, or export it without RTC to use SyncExecution or AsyncExecution.`
- An export without RTC inputs under `RTCExecution`: `This model was exported without real-time chunking (RTC), so RTCExecution cannot run it: its manifest lists none of the RTC inputs (...). Export it with RTC enabled, or run it with SyncExecution or AsyncExecution.`

A refused `start()` raises before changing anything, so the execution stays exactly as it was: still running, or still stopped and bound to its previous model and queue. A refused `PolicySource.connect()` leaves the model open, so the same model can run with the mode it was exported for; `physicalai run` closes the model it built from the config.

A manifest that lists only some of the four RTC inputs is refused in every mode, with `ExecutionModeError`; export the model again. So is an export whose graph takes other RTC inputs than its manifest lists, when the backend reports the graph's input names (OpenVINO and ONNX do): the message names the RTC inputs on each side. When a model has no input features, as with an export made before Studio wrote them or `RemoteInferenceModel`, every mode logs a warning that it could not verify the export, and starts.

Calling an RTC export directly without the RTC inputs, for example `model(observation)`, raises `KeyError` for the missing input, with the same advice.

Leave `queue_threshold` unset to let RTC adapt when it requests the next chunk. If you set an explicit threshold below the estimated steady-state delay plus two ticks, RTC warns once per run that the queue may run dry and the robot may hold its last action. The warning does not change your threshold.

## Remote Inference

Remote inference is supported through `RemoteInferenceModel`; choose `SyncExecution`, `AsyncExecution`, or `RTCExecution` to control how requests are scheduled. There is no separate `RemoteExecution` class.

```yaml
action_source:
  class_path: physicalai.runtime.PolicySource
  init_args:
    model:
      class_path: physicalai.inference.RemoteInferenceModel
      init_args:
        name: cell1-act
    execution:
      class_path: physicalai.runtime.AsyncExecution
      init_args:
        request_threshold: 0.5
    task: "pick up the red cube and place it in the blue bowl"
```

See [Run Inference Remotely](run-inference-remotely.md) for server setup, networking, and configuration details.
