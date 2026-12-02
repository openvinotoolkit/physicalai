# Graph examples

These examples use the public `physicalai.graph` API and do not need a model or hardware. Run example 1 first. Each later example is an independent variant that reuses its imports and helper nodes; only the timing example also reuses its `graph`.

## 1. Minimal source → sink smoke test

The fast producer emits integers. The slower sink retains the samples it actually saw. Do not expect it to see every count.

```python
from physicalai.graph import Graph, GraphExecutor, Node, OnCaller, OnThread


class Counter(Node):
    outputs = {"value": int}

    def setup(self) -> None:
        self.count = 0

    def __call__(self) -> dict[str, int]:
        self.count += 1
        return {"value": self.count}


class Recorder(Node):
    inputs = {"value": int}

    def setup(self) -> None:
        self.samples: list[int] = []

    def __call__(self, value: int) -> None:
        self.samples.append(value)


graph = Graph()
source = graph.add_node(Counter("counter"), rate_hz=20)
sink = graph.add_node(Recorder("sink"), rate_hz=5)
graph.connect(source.output("value"), sink.input("value"))

with GraphExecutor(graph.compile()) as executor:
    executor.run(duration_s=0.5)

assert sink.samples and all(sample > 0 for sample in sink.samples)
assert sink.samples == sorted(sink.samples)
assert executor.stats["sink"].steps == len(sink.samples)
```

## 2. Add a transform and fan out its output

Give transformation, recording, and any other consumer their own nodes if they need separate rates. Connecting an output to multiple inputs does not create per-consumer queues.

```python
class Double(Node):
    inputs = {"value": int}
    outputs = {"result": int}

    def __call__(self, value: int) -> dict[str, int]:
        return {"result": 2 * value}


pipeline = Graph()
source = pipeline.add_node(Counter("source"), rate_hz=20)
transform = pipeline.add_node(Double("double"), rate_hz=10)
primary = pipeline.add_node(Recorder("primary"), rate_hz=10)
secondary = pipeline.add_node(Recorder("secondary"), rate_hz=5)
pipeline.connect(source.output("value"), transform.input("value"))
pipeline.connect(transform.output("result"), primary.input("value"))
pipeline.connect(transform.output("result"), secondary.input("value"))

with GraphExecutor(pipeline.compile()) as executor:
    executor.run(duration_s=0.5)

for recorder in (primary, secondary):
    assert recorder.samples and all(value % 2 == 0 for value in recorder.samples)
```

## 3. Combine two inputs without assuming synchronized sampling

Each input needs a separate connection. When called, the node receives the latest values available for both inputs, not necessarily values produced at the same time. If the values must be paired at the source, publish them together as one payload instead.

```python
class Offset(Node):
    outputs = {"offset": int}

    def __call__(self) -> dict[str, int]:
        return {"offset": 100}


class AddOffset(Node):
    inputs = {"value": int, "offset": int}
    outputs = {"value": int}

    def __call__(self, *, value: int, offset: int) -> dict[str, int]:
        return {"value": value + offset}


pipeline = Graph()
source = pipeline.add_node(Counter("source"), rate_hz=20)
offset = pipeline.add_node(Offset("offset"), rate_hz=2)
add = pipeline.add_node(AddOffset("add"), rate_hz=10)
sink = pipeline.add_node(Recorder("sink"), rate_hz=10)
pipeline.connect(source.output("value"), add.input("value"))
pipeline.connect(offset.output("offset"), add.input("offset"))
pipeline.connect(add.output("value"), sink.input("value"))

with GraphExecutor(pipeline.compile()) as executor:
    executor.run(duration_s=0.5)

assert sink.samples and all(value > 100 for value in sink.samples)
```

## 4. Run unchanged wiring on one or multiple workers

Start with `compile()` for the default caller-only layout. Putting both nodes on a single named worker still keeps the edge on one thread. Moving only the source to a worker introduces a cross-thread handoff; putting both nodes on separate named workers also works. In all cases the consumer reads the latest value and retains its own rate.

```python
pipeline = Graph()
source = pipeline.add_node(Counter("capture"), rate_hz=20)
sink = pipeline.add_node(Recorder("display"), rate_hz=5)
pipeline.connect(source.output("value"), sink.input("value"))

placements = (
    None,
    [OnThread("pipeline", nodes=("capture", "display"))],
    [OnThread("capture-worker", nodes=("capture",)), OnCaller(nodes=("display",))],
    [OnThread("capture-worker", nodes=("capture",)), OnThread("display-worker", nodes=("display",))],
)

for placement in placements:
    with GraphExecutor(pipeline.compile(placement=placement)) as executor:
        executor.run(duration_s=0.5)
    assert sink.samples and all(value > 0 for value in sink.samples)
```

When using `OnCaller`, drive setup, execution, and shutdown from the same thread. Do not assume the capture thread executes before the display thread's first due tick.

## 5. Skip publishing without clearing a consumer's last value

`None` as the return value means no outputs were emitted. It does not clear a previous publication. Before the first publication the sink skips; after publication it can keep seeing `7`.

```python
class OneSample(Node):
    outputs = {"value": int}

    def setup(self) -> None:
        self.ticks = 0

    def __call__(self) -> dict[str, int] | None:
        self.ticks += 1
        return {"value": 7} if self.ticks == 2 else None


pipeline = Graph()
source = pipeline.add_node(OneSample("source"), rate_hz=10)
sink = pipeline.add_node(Recorder("sink"), rate_hz=10)
pipeline.connect(source.output("value"), sink.input("value"))

with GraphExecutor(pipeline.compile()) as executor:
    executor.run(duration_s=0.5)

assert sink.samples and set(sink.samples) == {7}
assert executor.stats["sink"].missing_input_skips > 0
```

## 6. Wrap an application component and test its lifecycle with a fake

Inject the component; do not make a node constructor open hardware. This fake checks thread affinity and verifies that the node releases its resource. Keep the port type independent of the component's internal buffer and publish a fresh snapshot if that buffer is reused.

```python
from threading import get_ident


class FakeReader:
    owner: int | None = None

    def open(self) -> None:
        assert self.owner is None
        self.owner = get_ident()

    def read(self) -> int:
        assert self.owner == get_ident()
        return 42

    def close(self) -> None:
        assert self.owner == get_ident()
        self.owner = None


class ReaderNode(Node):
    outputs = {"value": int}

    def __init__(self, name: str, reader: FakeReader) -> None:
        super().__init__(name)
        self.reader = reader

    def setup(self) -> None:
        self.reader.open()

    def __call__(self) -> dict[str, int]:
        return {"value": self.reader.read()}

    def stop(self) -> None:
        self.reader.close()


reader = FakeReader()
pipeline = Graph()
source = pipeline.add_node(ReaderNode("reader", reader), rate_hz=20)
sink = pipeline.add_node(Recorder("sink"), rate_hz=10)
pipeline.connect(source.output("value"), sink.input("value"))
plan = pipeline.compile(placement=[OnThread("io", nodes=("reader",)), OnCaller(nodes=("sink",))])
assert reader.owner is None

with GraphExecutor(plan) as executor:
    assert reader.owner is not None and reader.owner != get_ident()
    executor.run(duration_s=0.5)

assert reader.owner is None
assert sink.samples and set(sink.samples) == {42}
```

## 7. Diagnose invalid wiring or timing

First verify names and types with `print(graph)`. An invalid connection fails when you add it; a missing input fails at compilation. This example catches the latter without starting the executor:

```python
broken = Graph()
broken.add_node(Recorder("unwired"), rate_hz=10)
try:
    broken.compile()
except ValueError as exc:
    assert "unwired inputs" in str(exc)
else:
    raise AssertionError("Expected compilation to reject an unconnected input")
```

If the graph compiles but runs at an unexpected cadence, export a trace from a short run of the graph from example 1:

```python
print(graph)
with GraphExecutor(graph.compile()) as executor:
    executor.run(duration_s=0.5, trace=True)

stats = executor.stats["sink"]
print(stats.steps, stats.missing_input_skips, stats.missed_periods, stats.overruns)
executor.export_trace("graph-trace.json")
```

Open the JSON in [Perfetto](https://ui.perfetto.dev/) to see step durations, missing-input skips, and missed ticks. Missing-input skips point to a producer that has not published yet; missed periods and overruns point to scheduling or step-duration issues. Export after the traced run and before making another run, which replaces the previous trace.
