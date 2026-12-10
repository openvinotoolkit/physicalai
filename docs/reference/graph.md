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

| Class                  | Inputs                                | Outputs                         | Behavior                                                                                                                                              |
| ---------------------- | ------------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CameraNode`           | None                                  | `frame: Frame`                  | Connects a supplied camera, reads its latest frame on each tick, and disconnects at shutdown.                                                         |
| `RobotObservationNode` | None                                  | `observation: RobotObservation` | Reads the robot's current observation on each tick.                                                                                                   |
| `RobotActionNode`      | `action: numpy.ndarray`               | None                            | Sends the supplied action to the robot.                                                                                                               |
| `SyncExecutionNode`    | `observation` and named `Frame` ports | `action: numpy.ndarray`         | Refills its action buffer inline.                                                                                                                     |
| `AsyncExecutionNode`   | Same as Sync                          | `action: numpy.ndarray`         | Refills its action buffer on a private inference worker.                                                                                              |
| `RTCExecutionNode`     | Same as Sync                          | `action: numpy.ndarray`         | Uses an RTC export and a private inference worker. Guides predictions with the remaining actions and schedules refills using measured delivery delay. |

Give the robot observation and action nodes the same `RobotResource(robot)` and place them on the same thread. The resource manages one driver connection for both nodes. Pass the camera names as `camera_names` to the execution node and connect each camera's `frame` to the matching port.

The three execution nodes share the `ExecutionNode` base. They record manifest-declared observation history on every tick. `set_task(task)` changes the instruction for the next prediction without clearing buffered actions. `reset()` requests a fresh episode on the next tick: it clears buffered actions and history, resets the model, and keeps the current task. The caller owns the model and can close it after the graph context exits.

Async and RTC emit nothing before the first result and repeat the last action if their buffer runs dry. Put the execution and robot action nodes in the same group so [no output means no command for that tick](../explanation/graph.md#when-a-node-publishes-nothing).

- **Sync and Async:** `request_threshold` defaults to `0.5`. A refill is requested when fewer actions remain than that fraction of the chunk length, rounded down with a minimum of one. Set it to `0` to wait until the buffer is empty. Sync predicts and replaces the tail inline; Async keeps emitting buffered actions while inference runs.
- **RTC:** Pass `rate_hz=control.rate_hz` so the strategy converts delivery delay into action steps at the control rate. Choose a `horizon` no greater than half the export's chunk length.
