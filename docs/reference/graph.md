# Graph

A graph defines how components work together in a Physical AI Runtime application. Each component is a **node** that runs at a configured rate. **Edges** connect named, typed outputs to inputs so data can flow between nodes. For example, a camera node can send frames to a policy node, which produces actions for a robot controller.

The examples below build a counter and a printer so you can run them without a model or hardware. Run the snippets in order.

For how the graph compiles, runs, and moves values between threads, see the [Graph explanation](../explanation/graph.md).

## Define nodes and ports

Subclass `Node`, declare ports with the `inputs` and `outputs` mappings, and implement `__call__()`. The executor calls the node with its input values as keyword arguments. To publish values, return a mapping keyed by output port name. A node that has nothing to publish can return `None`. Omit either port mapping if the node has no ports in that direction; the inherited default is read-only.

Import the base class as `from physicalai.graph import Node`. Built-in classes such as `CameraNode`, `RobotObservationNode`, and `RobotActionNode` are available from `physicalai.graph.nodes`.

This counter resets in `setup()` and publishes one integer per step. The printer takes that integer as its `value` input.

```python
from physicalai.graph import Node


class Counter(Node):
    outputs = {"value": int}

    def setup(self) -> None:
        self.count = 0

    def __call__(self) -> dict[str, int]:
        self.count += 1
        return {"value": self.count}


class Printer(Node):
    inputs = {"value": int}

    def __call__(self, value: int) -> None:
        print(value)
```

Use `setup()` and `stop()` when a node needs to acquire and release resources. Both hooks are optional.
You can call a node directly, for example `Printer("printer")(value=3)`. A direct call does not run lifecycle hooks, schedule work, or route outputs.

## Connect nodes and set their rates

Register each node with a unique name and a target rate in hertz. Then connect an output to an input of the same declared type. One output can feed several inputs, but each input must have exactly one producer.

```python
from physicalai.graph import Graph

graph = Graph()
counter = graph.add_node(Counter("counter"), rate_hz=10)
printer = graph.add_node(Printer("printer"), rate_hz=2)

graph.connect(counter.output("value"), printer.input("value"))
```

Edges between independently scheduled nodes deliver the **latest value** rather than queuing every value produced. The counter targets 10 Hz and the printer targets 2 Hz, so intermediate counts can be overwritten before the printer sees them. Within a group, consumers use values published on the current tick. See [what happens when a node publishes nothing](../explanation/graph.md#when-a-node-publishes-nothing).

## Compile and run

`compile()` checks the graph and creates an execution plan without running any nodes. It rejects invalid rates, unwired inputs, incompatible node call signatures, and cycles.

```python
from physicalai.graph import GraphExecutor

plan = graph.compile()

with GraphExecutor(plan) as executor:
    executor.run(duration_s=2.0)

print(executor.stats["printer"].steps)
```

The context manager sets up the nodes on entry and stops them on exit. The run duration limits when new steps can start; it does not interrupt a step already in progress. The executor does not replay missed ticks.

## Choose where nodes run

By default, all nodes run on the calling thread. Use `OnThread` to put nodes on a named worker thread and `OnCaller` to keep nodes on the thread driving the executor. If you specify placement, assign every node exactly once.

This version runs the counter on a worker thread and keeps the printer on the calling thread. The edge still delivers the latest value.

```python
from physicalai.graph import OnCaller, OnThread

plan = graph.compile(
    placement=[
        OnThread("producer", nodes=("counter",)),
        OnCaller(nodes=("printer",)),
    ]
)

with GraphExecutor(plan) as executor:
    executor.run(duration_s=2.0)
```

## Inspect wiring and timing

Use `print(graph)` to check node and port connections.

```python
print(graph)
```

If the Python `graphviz` package and the Graphviz `dot` executable are installed, you can also export the wiring as an SVG.

```python
graph.export_svg("graph.svg")
```

To inspect execution timing, enable tracing and open the exported JSON in [Perfetto](https://ui.perfetto.dev/). The trace shows when steps ran, when a node skipped a step because it lacked an input, and when scheduled ticks were missed.

```python
with GraphExecutor(plan) as executor:
    executor.run(duration_s=2.0, trace=True)

executor.export_trace("graph-trace.json")
```

## Built-in robot control nodes

Import these classes from `physicalai.graph.nodes`.

| Class                  | Inputs                                | Outputs                         | Behavior                                                                                      |
| ---------------------- | ------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------- |
| `CameraNode`           | None                                  | `frame: Frame`                  | Connects a supplied camera, reads its latest frame on each tick, and disconnects at shutdown. |
| `RobotObservationNode` | None                                  | `observation: RobotObservation` | Reads the robot's current observation on each tick.                                           |
| `RobotActionNode`      | `action: numpy.ndarray`               | None                            | Sends the supplied action to the robot.                                                       |
| `SyncExecutionNode`    | `observation` and named `Frame` ports | `action: numpy.ndarray`         | Refills its action buffer inline.                                                             |
| `AsyncExecutionNode`   | Same as Sync                          | `action: numpy.ndarray`         | Refills on a worker and aligns new chunks with the actions already consumed.                  |
| `RTCExecutionNode`     | Same as Sync                          | `action: numpy.ndarray`         | Uses an RTC export and predicts on a worker with the unsent tail as guidance.                 |

Give the robot observation and action nodes the same `RobotResource(robot)` and place them on the same thread. The resource manages one driver connection for both nodes. Pass the camera names as `camera_names` to the execution node and connect each camera's `frame` to the matching port.

All three execution nodes record manifest-declared observation history on every policy tick. `set_task(task)` changes the instruction for the next prediction without clearing buffered actions. `reset()` starts a fresh episode on the next tick or setup: it discards buffered actions and pending results, clears history, and keeps the task. Pass `reset_model=False` to preserve model state. The caller owns the model and can close it after the graph context exits.

- **Sync and Async:** Pass `action_queue=ChunkedActionQueue(smoother=LerpSmoother(...))` to blend overlapping chunks. `request_threshold` defaults to `0.0` for Sync and `0.5` for Async. A refill is requested when fewer actions remain than the threshold fraction of the chunk length, rounded down with a minimum of one. Set an early refill threshold to leave an overlapping tail for the smoother to blend.
- **RTC:** Set `rate_hz` to the policy group's tick rate, and choose a `horizon` no greater than half the chunk length. RTC uses an `RTCActionQueue` to keep model guidance and robot actions aligned.

Async and RTC emit nothing before the first result and repeat the last action on an underrun. Put the execution and robot action nodes in the same group when [no output should mean no command for that tick](../explanation/graph.md#when-a-node-publishes-nothing).

### Interpolate between policy actions

To command the robot faster than the policy runs, connect the execution node's `action` output through an `ActionInterpolationNode`. Both ports carry plain NumPy arrays. Execution nodes publish a fresh array for every action, so the interpolator can distinguish a new publication from a retained value on the graph edge. Custom producers must follow the same convention.

For example, with policy execution at 30 Hz, give the interpolator and robot action node a 120 Hz command group. Keep robot observation and robot action on the same thread because they share the driver connection.

```python
from physicalai.graph.nodes import ActionInterpolationNode, RobotActionNode
from physicalai.runtime import LinearInterpolator

command = graph.add_group("command", rate_hz=120)
interpolate = graph.add_node(ActionInterpolationNode("interpolate", LinearInterpolator(multiplier=4)), group=command)
send = graph.add_node(RobotActionNode("send", resource), group=command)
graph.connect(policy.output("action"), interpolate.input("action"))
graph.connect(interpolate.output("action"), send.input("action"))
```

The first target of an episode is sent as-is. Subsequent targets are interpolated over four command ticks in this example. Once a target is reached, the node waits for a new publication before sending another command.

To reset a graph with interpolation, exit the executor context, call `policy.reset()` if you need to choose whether model state is preserved, then enter the context again. The new setup clears the interpolator's current segment; resetting only the policy while the graph keeps running does not clear it.
