# Graph

A graph separates **what runs and how it is connected** from **where it runs**. For example, a counter can publish values at 10 Hz while a printer reads them at 2 Hz. Moving the counter to a dedicated thread changes how its values reach the printer, but does not change either node or the connection between them. For the complete runnable example, see the [Graph reference](../reference/graph.md).

## What a graph is made of

```text
counter (10 Hz)                           printer (2 Hz)
    value (int output) ---------------------> value (int input)
```

The nodes, their target rates, and the edge between their ports make up this graph. Placement is a separate choice made at compilation.

| Type            | Role                                                                                                                            |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `Graph`         | The editable definition: registered nodes, target rates, and edges.                                                             |
| `Node`          | A callable unit of work. It receives named inputs and returns values keyed by output port name, or `None` to publish nothing.   |
| `Port`          | A named, typed input or output belonging to a node. Its address is the pair `(node_name, port_name)`.                           |
| `Edge`          | A directed connection from an output port to an input port. An output can feed several inputs, but each input has one producer. |
| `OnCaller`      | Places a group of nodes on the thread driving the executor.                                                                     |
| `OnThread`      | Places a group of nodes on one named, dedicated thread.                                                                         |
| `ExecutionPlan` | The compiled schedule for each thread and the list of edges that cross between threads.                                         |
| `GraphExecutor` | Sets up nodes, runs the schedules, and shuts down the nodes and dedicated threads.                                              |

## How compilation works

When you connect two ports, the graph checks that they belong to registered nodes, that the edge goes from output to input, that the declared types match, and that the input does not already have a producer. You can still build the graph incrementally before all inputs are wired.

When you call `compile()`, the graph:

1. Validates each rate and converts it to a target period. It checks that every input is connected and that the node can be called with the declared inputs as keyword arguments, including through `**kwargs`.
2. Orders producers before their consumers and rejects cycles. For the example above, the counter precedes the printer.
3. Assigns nodes to thread schedules, preserving that order within each thread, and identifies edges that cross thread boundaries. By default, every node runs on the caller. Explicit placement must assign every node exactly once.

Compilation does not start threads or call node hooks. Producer-before-consumer order applies within a thread; placement on separate threads does not impose a global execution order.

## How execution works

The executor starts any dedicated threads and calls each node's `setup()` on its assigned thread. No steps run until every node is ready. Each `run()` starts with empty inputs and fresh scheduling deadlines. The executor calls `stop()` on each node's assigned thread and joins dedicated threads when the context exits.

An edge does not trigger a consumer. A scheduling group runs its nodes in dependency order on one thread at a shared rate. Inputs from outside the group are sampled at the start of its tick. Within the group, a consumer needs values published on that tick. Across scheduling units, the executor retains the latest value on each edge; those values need not come from the same tick.

In the example, the 10 Hz counter can publish several values before the 2 Hz printer runs again. The printer sees the latest value available when it runs, not a queue of all the intervening counts. Rates are scheduling targets: the executor does not replay missed ticks, and the run cutoff prevents new steps from starting without interrupting a step already in progress.

### When a node publishes nothing

Returning `None` or `{}` publishes no values. Returning `{"action": None}` attempts to publish a value and fails validation because the action port requires a NumPy array.

Put the execution node and `RobotActionNode` in the same control group when no output should mean no command on that tick. The executor clears in-group inputs before each tick, so it skips `RobotActionNode` if execution has no action ready. Observation and camera nodes can keep supplying inputs while the first prediction or an episode reset is pending. If execution explicitly publishes the last action as a hold, the action node sends it again.

Across scheduling units, publishing nothing leaves the previous value available. A separately scheduled action node can therefore send an earlier action again, even when it runs on the same thread as the execution node.

## How values move between workers

The executor uses a handoff for each edge based on where its two nodes run. An edge between two nodes on the same thread uses the same direct handoff even if other nodes in the graph run elsewhere.

| Execution layout                                              | Handoff                                                                                                                                                                 |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One worker, or two nodes on the same worker                   | The executor stores the Python object reference directly in the destination input. This applies on the caller and on dedicated threads.                                 |
| Multiple workers in one process, with an edge between threads | A synchronized latest-value slot lets the producer replace the reference and the consumer read it without consuming it.                                                 |
| Workers in separate processes                                 | Not supported. Python object references cannot cross a process boundary directly; the graph would need an inter-process transport and a representation for the payload. |
| Selectable transport backends                                 | Not supported. The graph chooses between the two in-process handoffs automatically. It does not expose a backend selector for edges.                                    |

For example, compile the same `graph` from the [reference example](../reference/graph.md#connect-nodes-and-set-their-rates) both ways:

```python
from physicalai.graph import OnCaller, OnThread

same_thread = graph.compile()
across_threads = graph.compile(
    placement=[
        OnThread("producer", nodes=("counter",)),
        OnCaller(nodes=("printer",)),
    ]
)
```

With `same_thread`, the executor stores the counter's output directly in the printer's input. With `across_threads`, it uses a synchronized slot for that same edge. Both deliver the latest value and pass it by reference without copying or serializing it. The slot protects the handoff of the reference, not the contents of a mutable object, so avoid mutating a published value in place.
