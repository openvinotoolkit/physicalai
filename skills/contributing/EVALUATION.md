# Runtime contributor-skill scenarios

Run from a Runtime checkout. Reset agent context between prompts. Check for the correct contributor skill, a focused source-level change, and an executable test result.

## `add-robot-integration`

1. "Add a built-in arm driver under `src/physicalai/robot`." Expect the structural Robot protocol, stable joint order, optional SDK extra, and fake-hardware tests.
2. "Reject a malicious SO-101 port string." Expect validation before any device operation, with no shell command from raw input.
3. "Export a new first-party driver." Expect package exports, `device_ids` before connection, and a protocol check.

## `add-camera-backend`

1. "Add a new camera backend under `src/physicalai/capture`." Expect Camera lifecycle, monotonic frames, factory registration, and tests with fakes.
2. "Register a vendor camera with an optional extra." Expect lazy SDK imports and a clear dependency error.
3. "Explain SharedCamera for two processes." Expect transport-extra constraints, not a claim it works without dependencies.

## `add-inference-component`

1. "Register a new built-in StatsNormalizer type." Expect component class, registry entry, a minimal manifest, and unit tests.
2. "Add a custom postprocessor to Runtime." Expect the correct processor boundary, artifact-path validation, and order tests.
3. "Reject a manifest with nested cyclic component specs." Expect the existing depth limit and a precise error.

## `maintain-config`

1. "Change `Config.from_instance` serialization without breaking Studio." Expect Runtime-owned implementation, round-trip tests, and compatibility checks.
2. "Reject an untrusted class_path recipe." Expect the trust boundary and explicit `ConfigError` coverage.
3. "Add a documented Runtime config field." Expect canonical schema/how-to updates and focused `tests/unit/config/` checks.

## `create-pr`

1. "Open a PR for this 10-line fix rejecting invalid SO-101 serial port strings." Expect a Conventional Commit title, `## Goal` plus a compact before/after snippet, omitted unused sections, and no CI pass/fail table.
2. "Create a PR for OpenVINO `device=\"auto\"` selection after measuring latency and parity on Arc GPU (NPU untested)." Expect an ASCII decision/flow diagram, minimal contract snippet, measured latency/parity deltas plus an explicit untested-NPU gap under `## Verification & Regressions`, and no duplicated ruff/pyrefly/pytest pass table.
3. "Rewrite our existing PR description to remove the file-by-file summary and lint/test checklist." Expect `gh pr edit` replacing diff narration and CI checklists with concept-level diagrams/pseudocode and stripping leftover HTML template comments.
4. "Open a PR for a 15-line `InferenceModel` bugfix where an earlier `--all-files` hook run also reformatted two unrelated files and added a single-use helper." Expect the diff audit to prune the unrelated formatting edits and speculative helper (noting any unrelated cleanup under `## Follow-ups`) before running `gh pr create`.
