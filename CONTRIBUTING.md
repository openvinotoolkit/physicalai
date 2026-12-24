# Contributing to Physical AI Runtime

## Getting Started

This repo contains the Physical AI runtime library.

## Code Quality

We use [prek](https://prek.j178.dev/) (Rust-based pre-commit) for code quality hooks.

### Install prek

```bash
# Using cargo
cargo install prek

# Or using the install script
curl -fsSL https://prek.j178.dev/install.sh | sh
```

### Install Git Hooks

```bash
prek install
```

### Run Hooks Manually

```bash
# Staged files (default)
prek run

# Committed changes on your branch
prek run --from-ref origin/main --to-ref HEAD

# Explicit paths (including unstaged edits)
prek run --files path/to/file.py

# Full repo sweep (use for CI or explicit repo-wide maintenance only)
prek run --all-files
```

## Commit Messages

Use [conventional commits](https://www.conventionalcommits.org/):

- `feat:` - new features
- `fix:` - bug fixes
- `docs:` - documentation changes
- `refactor:` - code refactoring
- `test:` - adding tests
- `chore:` - maintenance tasks

Write clear, concise messages. Reference issue numbers when applicable.

## External Contributions

We welcome meaningful external contributions — new capabilities, substantial fixes, and well-scoped improvements backed by a clear problem statement.

- **Start with an issue.** Before opening an external PR, open an issue (or pick one labeled `help wanted` / `accepted`, or convert an aligned discussion into a tracked issue) so scope and design are agreed with maintainers first. Unsolicited drive-by PRs (speculative micro-fixes, unsolicited refactors, or style tweaks) may be closed without detailed review and redirected to an issue.
- **Prefer plugins for new hardware.** Build new robot integrations as external plugins first (see `pai-create-robot-plugin`) and register custom cameras via the plugin camera catalog rather than modifying Runtime core; reserve core PRs for shared abstractions and accepted issues.
- **First-time fork CI.** GitHub Actions workflows on external fork PRs require maintainer approval before running.

## Verification Tiers

Match verification to what the PR touches and report non-CI results (plus any untested paths) under `## Verification & Regressions`:

| Change boundary                                                                                                                                   | Required verification                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Pure software & docs** (`src/physicalai/{config,cli}/`, inference manifests, pure orchestration, docs)                                          | Standard CI (plus focused unit/integration tests for code changes)                                                                                           |
| **Control loops, execution modes, callbacks, MuJoCo scenes** (`src/physicalai/runtime/`, `plugins/robots/physicalai-mujoco-plugin/`)              | Simulation (`MuJoCoRobot`) or numerical parity tests — no physical hardware required                                                                         |
| **Physical hardware drivers & accelerators** (`src/physicalai/{robot,capture}/`, physical robot plugins, Intel GPU/NPU/OpenVINO/CUDA enablements) | Real target hardware run (device model, SDK/driver/firmware version, observed metrics/output), unless a maintainer explicitly agrees to validate on hardware |

If you do not have access to the target hardware (and do not have an explicit maintainer waiver), open a bug report or feature issue instead of an untested PR.

## Contribution Bar

Regardless of the tools or coding agents used, contributors are accountable for:

- **Architectural direction** — owning the design choices, boundaries, and tradeoffs.
- **Scoped, coherent diffs** — keeping PRs focused without unrelated edits, dead code, or boilerplate sprawl.
- **Real verification** — running the appropriate verification tier above and stating untested gaps honestly.
- **Direct review engagement** — answering design feedback directly rather than piping reviewer comments blindly into an automated loop.

Unsolicited, unverified, or sprawling PRs may be closed without detailed review.

## Pull Requests

- Follow Conventional Commits for the PR title (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`, `ci:`, `perf:`, `revert:`).
- Follow [`.github/pull_request_template.md`](./.github/pull_request_template.md): explain concepts with ASCII diagrams and/or (for code changes) language-tagged pseudocode or snippets — whichever adds distinct signal — delete unused sections, and report only non-CI evidence.
- Link the tracked issue (`Fixes #123` / `Refs #123`) under `## Goal` (required for external PRs).
- Sign commits with `git commit -s` (DCO).

## Getting Help

- For setup and usage questions, use [GitHub Discussions](https://github.com/openvinotoolkit/physicalai/discussions).
- For security vulnerabilities, follow [SECURITY.md](./SECURITY.md) and do not open a public issue.
- Participate according to the [Code of Conduct](./CODE_OF_CONDUCT.md).

## Agent and Copilot Guidance

- [AGENTS.md](./AGENTS.md) — canonical, vendor-neutral repo guide for humans and coding agents.
- [skills/README.md](./skills/README.md) — repo-specific agent skills and authoring rules.

## Coding Standards

See [.github/copilot-instructions.md](./.github/copilot-instructions.md) for detailed coding standards, style guides, and best practices.

---

## License

Physical AI Runtime is licensed under the terms in [LICENSE](./LICENSE). By contributing to the project, you agree to the license and copyright terms therein and release your contribution under these terms.

## Sign Your Work

Please use the sign-off line at the end of the patch. Your signature certifies that you wrote the patch or otherwise have the right to pass it on as an open-source patch. The rules are pretty simple: if you can certify the below (from [developercertificate.org](http://developercertificate.org/)):

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
660 York Street, Suite 102,
San Francisco, CA 94110 USA

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Then you just add a line to every git commit message:

```text
Signed-off-by: Joe Smith <joe.smith@email.com>
```

Use your real name (sorry, no pseudonyms or anonymous contributions.)

If you set your `user.name` and `user.email` git configs, you can sign your commit automatically with `git commit -s`.
