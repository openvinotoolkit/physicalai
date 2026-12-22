# PR Description Examples

Use these to calibrate length, diagram density, and what belongs in `## Verification & Regressions`. Adapt headings and depth to the PR; delete any section that adds no signal.

## Example 1: Small fix (CI is sufficient)

Notice: no architecture diagram, no `## Verification & Regressions` (covered by unit tests in CI), no file list.

````markdown
## Goal

Reject malformed serial port strings before opening the SO-101 arm connection so invalid device paths fail fast with a `ValueError` instead of reaching the serial driver. Fixes #412.

## Concept

```python
# Before: raw string passed directly into bus.connect(port)
robot = SO101Robot(port=user_port)
robot.connect()

# After: validated at construction before any device I/O
validate_serial_port(user_port)  # raises ValueError on invalid path
```
````

## Example 2: Feature or architecture change (with non-CI hardware evidence)

Notice: ASCII flow diagram, concise pseudocode/API contract, non-CI latency and parity deltas plus explicit untested gaps, and zero CI pass/fail table.

````markdown
## Goal

Add automatic Intel GPU selection (`device="auto"`) to `OpenVINOAdapter` with safe fallback to CPU when model compilation fails on GPU. NPU auto-selection is intentionally excluded because dynamic shapes remain unsupported on current NPU drivers.

## Concept

### Device selection flow

```text
InferenceModel.from_pretrained(..., device="auto")
                   │
                   ▼
     OpenVINOAdapter.resolve_device()
       ├── discrete Intel GPU present ──► compile(GPU.1) ──[fail]──┐
       ├── integrated GPU present     ──► compile(GPU.0) ──[fail]──┤
       └── fallback                   ─────────────────────────────┴──► compile(CPU)
                                                                        (log warning)
```

### Contract

```python
# Default behavior stays explicit; "auto" opts into GPU-first fallback
model = InferenceModel.from_pretrained("./exports/act", device="auto")
action = model.select_action(observation)
```

- Selection order is strictly `dGPU -> iGPU -> CPU`; `NPU` requires explicit `device="NPU"`.
- Compilation fallback logs the selected device and underlying OpenVINO error once at load time, never on the per-step hot path.

## Verification & Regressions

Measured on Intel Arc A770 + Core Ultra 7 155H (`openvino==2025.3`, opt-in `-m ov_smoke` not run in default PR CI):

- **ACT inference latency (batch=1, 200 warmup + 500 steps)**: CPU `11.4 ms` p50 -> Arc dGPU `3.8 ms` p50 (`-67%`); steady-state RSS delta `+185 MB`.
- **Numerical parity (dGPU vs. CPU, 10 episodes PushT export)**: max action abs diff `2.1e-4` (within `1e-3` tolerance).

**Not verified in this PR:**

- Physical SO-101 closed-loop arm run on iGPU (verified only in MuJoCo simulation).
- Linux headless container without OpenCL ICD loader installed.

## Follow-ups

- Expose resolved device telemetry in `RobotRuntime` startup diagnostics.
- Coordinate Studio's `pai-load-policy` docs update once `0.6.0` ships.
````
