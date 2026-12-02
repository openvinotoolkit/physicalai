---
name: pai-create-graph
description: Builds and debugs Python graphs with the installed Physical AI Runtime. Use when defining Node ports and rates, connecting producers and consumers, compiling a Graph, placing nodes on threads, or smoke-testing a GraphExecutor. DO NOT USE FOR changing Runtime graph internals, writing a Runtime YAML recipe, or running an existing policy with RobotRuntime.
license: Apache-2.0
---

# Create a Physical AI graph

Use the public `physicalai.graph` API in the user's project. Check that the installed Runtime exposes `Graph`, `Node`, `GraphExecutor`, `OnCaller`, and `OnThread` before generating code. If those imports fail, report the version mismatch instead of copying Runtime source, inventing an API, or installing a different version without approval.

## Workflow

1. **Sketch the data flow.** Name each node, its target rate in hertz, and each connection as `producer.output → consumer.input`. Choose one concrete Python type for both ends of each edge. Ask whether consumers need the latest state or every event: a graph edge keeps only the latest value and is not an event queue.
   - Done when: every declared input has exactly one producer, including each input of a node that combines streams.
2. **Implement each `Node`.** Declare class-level `inputs` and `outputs` mappings. Write `__call__()` with exactly the declared input names as keyword-capable parameters. Return a mapping keyed by declared output names, or `None` when there is nothing to publish. Put resource acquisition and cleanup in `setup()` and `stop()`; both run on the node's assigned thread. Calling a node directly does not run these hooks or route outputs.
   - Done when: representative fake inputs produce the intended output names and types. Publish a new value or snapshot if the underlying object is mutable and reused.
3. **Wire and compile on the caller first.** Use `Graph.add_node(node, rate_hz=...)`, look up ports with `node.output(name)` and `node.input(name)`, then call `Graph.connect()`. Call `graph.compile()` before opening hardware. Fix incompatible port types when connecting, and fix invalid rates, unwired inputs, invalid signatures, and cycles before running.
   - Done when: compilation returns a plan without calling a node hook.
4. **Smoke-test with fakes.** Run the plan using `with GraphExecutor(plan) as executor:` and a finite `executor.run(duration_s=...)`. Assert that the sink received correctly typed values or the intended transformation, not an exact number or sequence of steps. Inspect `executor.stats` by node name. Obtain approval before installing dependencies or opening, configuring, or commanding a real device.
   - Done when: the hardware-free graph runs and its resources are released on context exit.
5. **Choose placement and inspect timing.** Keep the default caller-thread layout unless work needs to run independently or a component has a thread-affinity requirement. With explicit placement, assign every registered node exactly once. Use `OnThread` for named dedicated threads and `OnCaller` for nodes that must remain on the driving thread. If skips or overruns matter, run with `trace=True` and export the latest run's JSON for Perfetto.
   - Done when: the selected placement passes the same fake-data checks, and any timing or delivery limitations are reported.

## Know the limits

- **An edge does not trigger a step.** The consumer runs on its own schedule. It skips until all inputs have received a value, then can reuse unchanged values. Inputs from different producers need not be from the same tick.
- **Placement changes the handoff, not the wiring.** Same-thread edges assign the reference directly. Cross-thread edges use a synchronized latest-value slot; neither path copies the payload. Keep published values stable because the handoff does not synchronize their contents.
- **Threads are in one process.** There is no graph process placement, selectable edge transport backend, or graph YAML API. Robot, camera, or inference transports are not graph edge backends. If the task requires reliable event delivery or cross-process edges, explain the gap instead of presenting it as supported.
- **Rates are targets.** The executor does not replay missed ticks or preempt a step at the run cutoff. A new run starts with empty inputs but does not reset node state within the same executor context.

## Examples to load

Open [Graph examples](references/examples.md) for a complete source-to-sink graph and variants for transforms and fan-out, multiple inputs, single and multiple worker threads, publication gaps, fake component lifecycle, validation errors, and timing traces. Use the smallest relevant example as the starting point.

See the [Graph reference](https://github.com/openvinotoolkit/physicalai/blob/main/docs/reference/graph.md) for public API examples and the [Graph explanation](https://github.com/openvinotoolkit/physicalai/blob/main/docs/explanation/graph.md) for compilation, scheduling, and handoff behavior.
