# Physical AI Runtime Agent Guide

Physical AI Runtime is the deployment-side repo for the Physical AI workflow: load policies exported from [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio), run inference, and drive robots with cameras and a control loop.

## Repository Layout

- `src/physicalai/config/`: unified `Config` construction recipes — `Config.from_instance()` / `instantiate()`, `@export_config`, typed dataclass configs, YAML. Shared with Studio (runtime owns `physicalai.config`).
- `src/physicalai/inference/`: `InferenceModel`, manifests, adapters, preprocessors/postprocessors, runners.
- `src/physicalai/capture/`: unified camera API, discovery, transport, and lazy compatibility shims for camera plugins.
- `src/physicalai/runtime/`: `RobotRuntime`, action sources, execution modes, action queues, callbacks.
- `src/physicalai/robot/`: robot protocol and hardware integrations.
- `src/physicalai/cli/`: `physicalai` / `pai` host CLI (`run` and entry-point subcommands from other packages).
- `src/physicalai/benchmark/`: inference performance tooling.
- `plugins/physicalai-studio-plugin/`: the shared Studio plugin SDK, with its own `pyproject.toml`, `src/`, and `tests/`.
- `plugins/robots/`: first-party robot plugin packages (`physicalai-so101-plugin`, `physicalai-trossen-plugin`, `physicalai-rebot-b601-plugin`, `physicalai-stararm-plugin`, `physicalai-lerobot-plugin`, `physicalai-mujoco-plugin`), including their catalog entries, tests, and robot assets.
- `plugins/cameras/`: dedicated camera plugin packages (`physicalai-uvc-plugin`, `physicalai-realsense-plugin`, `physicalai-basler-plugin`, `physicalai-ip-camera-plugin`, `physicalai-orbbec-plugin`, `physicalai-zed-plugin`, `physicalai-zed-uvc-plugin`), each owning its drivers, SDK dependencies, Studio catalog, and backend tests under its own `pyproject.toml`, `src/`, and `tests/`.
- `plugins/robots/physicalai-mujoco-plugin/`: MuJoCo simulation of the SO-101 (single-arm and bimanual) and other MuJoCo Menagerie robots (`MuJoCoRobot`, profiles in `profiles/`), viser viewer, MJPEG cameras, and Studio catalog entries. Its scene tests load real MuJoCo models without a display; fetch Git LFS assets before running them.
- `skills/using/` and `skills/contributing/`: canonical customer and source-contribution agent skills. Committed adapters under `.claude/skills/` and `.agents/skills/` expose both locally; only `using/` is intended for the OEP catalog. See `skills/README.md`.
- `docs/`: user and contributor documentation (MkDocs).

## Setup

- Run `uv sync` from the repo root.
- Install optional extras as needed (`physicalai[realsense]`, `[basler]`, `[so101]`, `[trossen]`, `[capture]`, `[transport]`, etc.) — see `pyproject.toml`.

## Build, Test, Lint

- Run tests with `uv run pytest` from the repo root.
- Run repo hooks on staged changes with `prek run`, explicit paths with `prek run --files <paths>`, or committed branch changes with `prek run --from-ref origin/main --to-ref HEAD`. Reserve `--all-files` for CI or explicit repo-wide sweeps so autofixers (`ruff-check --unsafe-fixes`, `ruff-format`, `prettier`) do not dirty untouched files.
- Type-check with `pyrefly check` (also run via pre-commit).

## Cross-Repo Rules

- Runtime owns the `physicalai` executable and `pai` alias. Studio contributes training/export subcommands through `physicalai.cli.subcommands` entry points.
- Runtime owns `physicalai.config` (single `Config` object). Studio consumes it from the runtime package; Studio must not ship its own `physicalai/config/` package.
- Runtime-owned CLI surface includes `physicalai run` (policy on hardware from config).
- Studio owns export; Runtime consumes exported artifacts via `InferenceModel` / `InferenceModel.from_pretrained(...)`.
- Keep customer-facing instructions stable and avoid exposing internal scaffolding unless the user is contributing to the repo.

## Change Discipline

- Minimize blast radius, not raw line count: touch only files and lines required by the task, while still adding focused tests and removing dead code made obsolete by your change.
- State the goal, explicit non-goals, and target files before editing non-trivial changes; keep behavior-preserving refactors in separate commits or PRs from functional changes.
- Do not perform drive-by refactors, reformatting, renaming, or docstring/type-hint sweeps in untouched code.
- Do not add speculative abstractions, feature flags, fallback paths, or compatibility shims unless requested.
- Leave unrelated bugs or cleanup opportunities untouched and note them in `## Follow-ups` (or a separate issue).

## Contribution Notes

- Use Conventional Commits for PR titles and commits.
- Before drafting or updating a PR description (`gh pr create` / `gh pr edit`), read `.github/pull_request_template.md` (and use the `create-pr` skill when available): explain concepts with diagrams or (for code changes) pseudocode/snippets instead of diff narration, omit unused sections, and report only non-CI evidence (latency/memory regressions, parity deltas, hardware/smoke runs, untested gaps).
- Sign commits when committing changes.
- Follow `docs/development/coding-standards.md` for repo-wide coding standards.
- Follow `docs/development/security.md` before changing runtime or plugin source code.
