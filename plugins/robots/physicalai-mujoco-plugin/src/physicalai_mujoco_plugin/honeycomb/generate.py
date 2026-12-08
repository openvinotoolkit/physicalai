# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Headless, parallel, resumable generation of honeycomb_two_blocks demonstrations.

:class:`EpisodeRunner` plays one episode: it lays the scene out for a configuration, applies the
episode's randomisation, lets the scripted expert drive the arm at the real recording rate
(30 fps) while the physics runs at 500 Hz, renders both cameras offscreen, and judges the result
with :class:`~.evaluate.EpisodeMonitor`. Each attempt is stored on its own under
``attempts/<configuration>/<index>/``:

- ``meta.json``: configuration, seed, the sampled variation, the outcome and its failure
  categories, phase timeline, timings, versions (privileged: never a policy input);
- ``data.npz``: per frame ``state`` and ``action`` (the real robot's 7 channels, driver degrees),
  ``timestamp``, the expert's ``phase`` and, privileged, ``block_pose`` and ``tcp``;
- ``overview.mp4`` and ``wrist.mp4`` (640x480, 30 fps), for successful attempts (and failed ones
  on request).

:func:`generate` runs attempts in worker processes until every configuration has its number of
successes. Attempt ``j`` of a configuration always gets the same seed, and the accepted episodes
are the first successes by index, so a run can be interrupted and resumed, and gives the same
dataset whatever the number of workers. ``scripts/export_honeycomb_lerobot.py`` turns the accepted
episodes into a LeRobot dataset shaped like the real one.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import atexit
import json
import math
import operator
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from importlib import metadata
from multiprocessing import get_context
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from physicalai_mujoco_plugin.honeycomb import (
    BLOCKS,
    CONFIGURATIONS,
    DEFAULT_HELD_OUT,
    INSTRUCTION,
    parse_configuration,
    place_blocks,
    training_configurations,
)
from physicalai_mujoco_plugin.honeycomb.calibration import DEFAULT_CALIBRATION, Calibration
from physicalai_mujoco_plugin.honeycomb.evaluate import EpisodeMonitor
from physicalai_mujoco_plugin.honeycomb.expert import PHASES, HoneycombExpert
from physicalai_mujoco_plugin.honeycomb.kinematics import ARM_JOINTS, FINGER_JOINTS, TCP_BODY, TCP_LOCAL
from physicalai_mujoco_plugin.honeycomb.randomise import (
    Nominal,
    Postprocess,
    Randomisation,
    apply_variation,
    expert_config,
)
from physicalai_mujoco_plugin.sim import load_sim, place_home

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

GENERATOR_VERSION = "1.0"
"""Bump when a change alters the episodes generated for the same seed."""
FPS = 30
CAMERAS = ("overview", "wrist")
CHANNEL_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
"""The real dataset's state and action names, in order."""
ROBOT_TYPE = "ReBot_B601_RS_Follower"
DATASET_SIZES = {"debug": 10, "small": 40, "medium": 100, "large": 200, "xl": 500, "xxl": 1000}
"""Episodes per training configuration of each dataset size (five training configurations)."""
SETTLE_S = 0.5
"""Physics time for the blocks to come to rest before an episode, and after it before it is judged."""


@dataclass
class RunnerSettings:
    """How episodes are recorded."""

    fps: int = FPS
    width: int = 640
    height: int = 480
    render: bool = True
    max_episode_s: float = 60.0
    crf: int = 16
    """x264 quality of the stored videos; the exporter re-encodes them."""
    keep_failed_video: bool = False
    debug_video: bool = False
    """Also write ``debug.mp4``: both cameras side by side, the expert's phase written on it."""


class EpisodeRunner:
    """One simulation, reused for every episode a worker plays."""

    def __init__(self, calibration: Calibration, settings: RunnerSettings) -> None:
        """Load the scene with the reBot, apply *calibration* and open the offscreen renderer."""
        import mujoco  # noqa: PLC0415

        from physicalai_mujoco_plugin.cameras import camera_scene_option  # noqa: PLC0415
        from physicalai_mujoco_plugin.profiles import get_profile  # noqa: PLC0415
        from physicalai_mujoco_plugin.scene_registry import get_scene  # noqa: PLC0415

        self._mujoco = mujoco
        self.settings = settings
        self.calibration = calibration
        scene = get_scene("honeycomb_two_blocks")
        profile = get_profile("rebot_b601")
        self.sim = load_sim(
            scene.scene_xml_path,
            scene,
            profile,
            unit="degrees",
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=1,
        )
        self.model, self.data = self.sim.model, self.sim.data
        self.channels = self.sim.channels[0]
        if tuple(name + ".pos" for name in self.channels.names) != CHANNEL_NAMES:
            msg = f"The reBot channels {self.channels.names} no longer match the real dataset's {CHANNEL_NAMES}"
            raise RuntimeError(msg)
        calibration.apply(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.nominal = Nominal(self.model)
        self._offsets = np.asarray(calibration.joint_offsets_deg)
        self._renderer = mujoco.Renderer(self.model, settings.height, settings.width) if settings.render else None
        self._option = camera_scene_option()
        self._arm_adr = np.array([int(self.model.joint(n).qposadr[0]) for n in ARM_JOINTS])
        self._block_adr = [int(self.model.joint(f"{b}:joint").qposadr[0]) for b in BLOCKS]

    def close(self) -> None:
        """Release the renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def run(  # noqa: C901, PLR0912, PLR0914, PLR0915 - one episode loop, kept in one place
        self, configuration: str, seed: int, randomisation: Randomisation, out_dir: Path | None = None
    ) -> dict[str, Any]:
        """Play one episode of *configuration* with *seed*, storing it in *out_dir* if given.

        Returns:
            The episode's metadata (what ``meta.json`` holds).
        """
        mujoco, model, data, settings = self._mujoco, self.model, self.data, self.settings
        wall_start = time.perf_counter()
        rng = np.random.default_rng(seed)
        slots = parse_configuration(configuration)
        variation = randomisation.sample(rng)
        apply_variation(model, self.nominal, variation)
        mujoco.mj_resetData(model, data)
        for binding in self.sim.bindings:
            place_home(model, data, binding)
        start = np.radians(variation["robot"]["initial_offsets_deg"])
        self.channels.place({name: float(value) for name, value in zip(ARM_JOINTS, start, strict=True)})
        mujoco.mj_forward(model, data)
        place_blocks(
            model,
            data,
            rng,
            slots,
            max_offset=variation["objects"]["max_offset"],
            yaw_jitter_deg=variation["objects"]["yaw_jitter_deg"],
        )
        self._step_for(SETTLE_S)
        dt = 1.0 / settings.fps
        expert = HoneycombExpert(model, data, dt, expert_config(variation), expected=slots)
        monitor = EpisodeMonitor(model, data, slots)
        robot = variation["robot"]
        latency = float(robot["latency_s"])
        action_noise = np.radians(float(robot["action_noise_deg"]))
        state_noise = float(robot["state_noise_deg"])
        frame_rng = np.random.default_rng(rng.integers(2**63))
        writers = self._open_writers(out_dir) if out_dir is not None and self._renderer is not None else {}
        post = Postprocess(variation, (settings.height, settings.width, 3), frame_rng) if writers else None
        states, actions, phases, block_poses, tcps = [], [], [], [], []
        timeline: list[tuple[str, float]] = []
        hold = self.channels.model_targets()
        target = hold
        delay = round(variation["trajectory"]["start_delay_s"] * settings.fps)
        end_hold = round(variation["trajectory"]["end_hold_s"] * settings.fps)
        done_since: int | None = None
        step: np.ndarray | None = None
        pending: list[tuple[float, np.ndarray]] = []
        timed_out = False
        t0 = float(data.time)
        k = 0
        while True:
            if k >= delay:
                step = expert.step()
                if step is not None:
                    target = step
                elif expert.failure is not None:
                    break
                else:
                    done_since = k if done_since is None else done_since
                    if k - done_since >= end_hold:
                        break
            phase = "start" if k < delay else expert.phase if step is not None else "done"
            label = phase if phase in {"start", "done", "return_to_terminal"} else f"{phase}_{expert.pick}"
            if not timeline or timeline[-1][0] != label:
                timeline.append((label, round(k * dt, 3)))
            state = self.channels.read_positions() + self._offsets
            if state_noise > 0:
                state[:-1] += frame_rng.normal(0.0, state_noise, len(state) - 1)
            states.append(state)
            actions.append(self.channels.targets_to_public(target) + self._offsets)
            phases.append(PHASES.index(phase) if phase in PHASES else -1)
            block_poses.append([data.qpos[adr : adr + 7].copy() for adr in self._block_adr])
            body = data.body(TCP_BODY)
            tcps.append(body.xpos + body.xmat.reshape(3, 3) @ TCP_LOCAL)
            if post is not None:
                self._record_frames(writers, post, label)
            applied = target.copy()
            if action_noise > 0:
                applied[:-1] += frame_rng.normal(0.0, action_noise, len(applied) - 1)
            pending.append((t0 + k * dt + latency, applied))
            k += 1
            while data.time < t0 + k * dt - 1e-9:
                while pending and pending[0][0] <= data.time + 1e-9:
                    self._command(pending.pop(0)[1])
                mujoco.mj_step(model, data)
                monitor.update(data)
            if k * dt > settings.max_episode_s:
                timed_out = True
                break
        for _, applied in pending:
            self._command(applied)
        self._step_for(SETTLE_S, monitor)
        failure = None
        if timed_out:
            failure = ("timeout", f"the episode ran past {settings.max_episode_s:.0f} s")
        elif expert.failure is not None:
            failure = (expert.failure.category, expert.failure.detail)
        terminal = expert.config.terminal_pose_deg
        outcome = monitor.finish(data, terminal, failure)
        for writer in writers.values():
            writer.close()
        meta = {
            "configuration": "+".join(slots),
            "first_pick": slots[0],
            "second_pick": slots[1],
            "seed": int(seed),
            "success": outcome.success,
            "outcome": outcome.as_dict(),
            "expert_failure": None if failure is None else {"category": failure[0], "detail": failure[1]},
            "frames": len(states),
            "duration_s": round(len(states) / settings.fps, 3),
            "phases": timeline,
            "variation": variation,
            "task": INSTRUCTION,
            "calibration": {"version": self.calibration.version, "digest": self.calibration.digest()},
            "wall_time_s": round(time.perf_counter() - wall_start, 3),
            "versions": versions(),
        }
        if out_dir is not None:
            self._store(out_dir, meta, states, actions, phases, block_poses, tcps, writers)
        return meta

    # ------------------------------------------------------------------

    def _command(self, target: np.ndarray) -> None:
        self.channels.write_model_targets({
            name: float(value) for name, value in zip((*ARM_JOINTS, FINGER_JOINTS[0]), target, strict=True)
        })

    def _step_for(self, seconds: float, monitor: EpisodeMonitor | None = None) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            self._mujoco.mj_step(self.model, self.data)
            if monitor is not None:
                monitor.update(self.data)

    def _open_writers(self, out_dir: Path) -> dict[str, _VideoWriter]:
        out_dir.mkdir(parents=True, exist_ok=True)
        s = self.settings
        writers = {name: _VideoWriter(out_dir / f"{name}.mp4", s.fps, s.width, s.height, s.crf) for name in CAMERAS}
        if s.debug_video:
            writers["debug"] = _VideoWriter(out_dir / "debug.mp4", s.fps, s.width * 2, s.height, 23)
        return writers

    def _record_frames(self, writers: dict[str, _VideoWriter], post: Postprocess, label: str) -> None:
        renderer = self._renderer
        assert renderer is not None  # noqa: S101 - writers exist only with a renderer
        frames = {}
        for name in CAMERAS:
            renderer.update_scene(self.data, camera=name, scene_option=self._option)
            frames[name] = post(renderer.render())
            writers[name].write(frames[name])
        if "debug" in writers:
            import cv2  # noqa: PLC0415

            both = np.ascontiguousarray(np.hstack([frames[name] for name in CAMERAS]))
            cv2.putText(both, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            writers["debug"].write(both)

    def _store(
        self,
        out_dir: Path,
        meta: dict[str, Any],
        states: list[np.ndarray],
        actions: list[np.ndarray],
        phases: list[int],
        block_poses: list[list[np.ndarray]],
        tcps: list[np.ndarray],
        writers: dict[str, _VideoWriter],
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not meta["success"] and not self.settings.keep_failed_video:
            for writer in writers.values():
                writer.path.unlink(missing_ok=True)
        np.savez_compressed(
            out_dir / "data.npz",
            state=np.asarray(states, dtype=np.float32),
            action=np.asarray(actions, dtype=np.float32),
            timestamp=(np.arange(len(states)) / self.settings.fps).astype(np.float32),
            phase=np.asarray(phases, dtype=np.int8),
            block_pose=np.asarray(block_poses, dtype=np.float32),
            tcp=np.asarray(tcps, dtype=np.float32),
        )
        # Last: its presence marks the attempt complete, for resuming.
        _write_json(out_dir / "meta.json", meta)


class _VideoWriter:
    """H.264 MP4 writer for RGB frames."""

    def __init__(self, path: Path, fps: int, width: int, height: int, crf: int) -> None:
        import av  # noqa: PLC0415

        self.path = path
        self._container = av.open(str(path), mode="w")
        self._stream = self._container.add_stream("libx264", rate=fps)
        self._stream.width, self._stream.height = width, height
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": str(crf), "preset": "superfast"}
        self._av = av

    def write(self, frame: np.ndarray) -> None:
        for packet in self._stream.encode(self._av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self._container.mux(packet)

    def close(self) -> None:
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()


# ----------------------------------------------------------------------
# Parallel generation
# ----------------------------------------------------------------------


@dataclass
class GenerationPlan:
    """Everything that decides a generated dataset; stored as ``generation.json``."""

    episodes_per_configuration: int
    configurations: tuple[str, ...]
    held_out: tuple[str, ...] = DEFAULT_HELD_OUT
    randomisation: str = "default"
    calibration: str = str(DEFAULT_CALIBRATION)
    seed: int = 0
    dataset_version: str = "v0"
    max_attempts_factor: float = 3.0
    """Give a configuration up after this many attempts per wanted episode."""


def attempt_seed(seed: int, configuration: str, index: int) -> int:
    """Return the seed of attempt *index* of *configuration*, independent of scheduling.

    Returns:
        A 32-bit seed.
    """
    sequence = np.random.SeedSequence([seed, CONFIGURATIONS.index(configuration), index])
    return int(sequence.generate_state(1)[0])


def generate(
    out: Path,
    plan: GenerationPlan,
    settings: RunnerSettings,
    *,
    workers: int = 1,
    allow_held_out: bool = False,
) -> dict[str, Any]:
    """Generate until every configuration of *plan* has its successes, resuming what *out* holds.

    Returns:
        The final statistics (also written to ``stats.json``).

    Raises:
        ValueError: If a configuration is held out and *allow_held_out* is not set, or *out* holds a
            different plan.
    """
    configs = tuple("+".join(parse_configuration(c)) for c in plan.configurations)
    held = {"+".join(parse_configuration(c)) for c in plan.held_out}
    if held & set(configs) and not allow_held_out:
        msg = f"{sorted(held & set(configs))} are held out of training; pass allow_held_out for an evaluation set"
        raise ValueError(msg)
    plan = GenerationPlan(**{**asdict(plan), "configurations": configs})
    _check_plan(out, plan, settings)
    Randomisation.preset(plan.randomisation)  # fail early on a bad name or file
    Calibration.load(plan.calibration)
    started = time.perf_counter()
    attempts_cap = max(1, math.ceil(plan.episodes_per_configuration * plan.max_attempts_factor))
    stats = _scan(out, configs)
    context = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_init_worker, initargs=(plan, settings)
    ) as pool:
        while True:
            jobs = _next_jobs(stats, plan, attempts_cap)
            if not jobs:
                break
            futures = {pool.submit(_play, out, plan.seed, config, index): (config, index) for config, index in jobs}
            for future in as_completed(futures):
                config, index = futures[future]
                try:
                    meta = future.result()
                except Exception:  # a crashed attempt is retried on resume, not counted
                    logger.exception("Attempt {} {} crashed", config, index)
                    continue
                _count(stats[config], index, meta)
                _log_progress(stats, plan, started)
            _write_json(out / "stats.json", _summary(stats, plan, started))
    summary = _summary(stats, plan, started)
    _write_json(out / "stats.json", summary)
    _write_json(out / "accepted.json", {c: s["accepted"] for c, s in summary["configurations"].items()})
    return summary


_RUNNER: EpisodeRunner | None = None
_RANDOMISATION: Randomisation | None = None


def _init_worker(plan: GenerationPlan, settings: RunnerSettings) -> None:
    global _RUNNER, _RANDOMISATION  # noqa: PLW0603 - one simulation per worker process
    os.environ.setdefault("MUJOCO_GL", "egl")
    _RUNNER = EpisodeRunner(Calibration.load(plan.calibration), settings)
    atexit.register(_RUNNER.close)
    _RANDOMISATION = Randomisation.preset(plan.randomisation)


def _play(out: Path, seed: int, configuration: str, index: int) -> dict[str, Any]:
    assert _RUNNER is not None
    assert _RANDOMISATION is not None
    directory = attempt_dir(out, configuration, index)
    if directory.exists():
        shutil.rmtree(directory)  # an attempt interrupted before its meta.json
    meta = _RUNNER.run(configuration, attempt_seed(seed, configuration, index), _RANDOMISATION, directory)
    meta["attempt"] = index
    _write_json(directory / "meta.json", meta)
    return meta


def attempt_dir(out: Path, configuration: str, index: int) -> Path:
    """Return where attempt *index* of *configuration* is stored."""
    return out / "attempts" / configuration.replace("+", "") / f"{index:05d}"


def _check_plan(out: Path, plan: GenerationPlan, settings: RunnerSettings) -> None:
    out.mkdir(parents=True, exist_ok=True)
    calibration = Calibration.load(plan.calibration)
    record = {
        "plan": asdict(plan),
        "settings": asdict(settings),
        "generator_version": GENERATOR_VERSION,
        "fps": settings.fps,
        "cameras": list(CAMERAS),
        "channel_names": list(CHANNEL_NAMES),
        "robot_type": ROBOT_TYPE,
        "task": INSTRUCTION,
        "calibration": {"path": plan.calibration, "version": calibration.version, "digest": calibration.digest()},
        "randomisation": Randomisation.preset(plan.randomisation).as_dict(),
        "versions": versions(),
    }
    path = out / "generation.json"
    record = json.loads(json.dumps(record, default=_json_default))  # tuples as JSON gives them back
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        keys = ("generator_version", "calibration", "randomisation")
        same_plan = {k: v for k, v in old["plan"].items() if k != "episodes_per_configuration"} == {
            k: v for k, v in record["plan"].items() if k != "episodes_per_configuration"
        }
        same_settings = {k: v for k, v in old["settings"].items() if k not in {"keep_failed_video", "debug_video"}} == {
            k: v for k, v in record["settings"].items() if k not in {"keep_failed_video", "debug_video"}
        }
        if not same_plan or not same_settings or any(old[k] != record[k] for k in keys):
            msg = f"{out} holds a different generation; resume it with the same settings or use a new folder"
            raise ValueError(msg)
        record["created"] = old.get("created")
    record.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    _write_json(path, record)


def _scan(out: Path, configs: Sequence[str]) -> dict[str, dict[str, Any]]:
    stats = {c: {"results": {}, "failures": Counter(), "wall": 0.0, "sim": 0.0} for c in configs}
    for config in configs:
        root = out / "attempts" / config.replace("+", "")
        for meta_path in sorted(root.glob("*/meta.json")) if root.exists() else []:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            _count(stats[config], int(meta_path.parent.name), meta)
    return stats


def _count(entry: dict[str, Any], index: int, meta: dict[str, Any]) -> None:
    entry["results"][index] = bool(meta["success"])
    entry["failures"].update(meta["outcome"]["failures"])
    entry["wall"] += float(meta.get("wall_time_s", 0.0))
    entry["sim"] += float(meta.get("duration_s", 0.0))


def _next_jobs(stats: dict[str, dict[str, Any]], plan: GenerationPlan, cap: int) -> list[tuple[str, int]]:
    jobs = []
    for config, entry in stats.items():
        results = entry["results"]
        needed = plan.episodes_per_configuration - sum(results.values())
        if needed <= 0 or len(results) >= cap:
            continue
        rate = max(sum(results.values()) / len(results), 0.5) if results else 1.0
        count = min(math.ceil(needed / rate), cap - len(results))
        start = max(results, default=-1) + 1
        jobs += [(config, start + i) for i in range(count)]
    # Interleave configurations so each makes progress.
    return sorted(jobs, key=operator.itemgetter(1, 0))


def _summary(stats: dict[str, dict[str, Any]], plan: GenerationPlan, started: float) -> dict[str, Any]:
    configs = {}
    for config, entry in stats.items():
        ordered = sorted(entry["results"].items())
        accepted = [index for index, ok in ordered if ok][: plan.episodes_per_configuration]
        configs[config] = {
            "attempts": len(ordered),
            "successes": sum(ok for _, ok in ordered),
            "success_rate": round(sum(ok for _, ok in ordered) / len(ordered), 4) if ordered else None,
            "accepted": accepted,
            "complete": len(accepted) >= plan.episodes_per_configuration,
            "failures": dict(entry["failures"]),
        }
    attempts = sum(c["attempts"] for c in configs.values())
    successes = sum(c["successes"] for c in configs.values())
    wall = sum(entry["wall"] for entry in stats.values())
    sim = sum(entry["sim"] for entry in stats.values())
    return {
        "attempts": attempts,
        "successes": successes,
        "expert_success_rate": round(successes / attempts, 4) if attempts else None,
        "accepted": sum(len(c["accepted"]) for c in configs.values()),
        "episode_wall_s": round(wall, 1),
        "simulated_s": round(sim, 1),
        "realtime_factor": round(sim / wall, 2) if wall else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "configurations": configs,
    }


def _log_progress(stats: dict[str, dict[str, Any]], plan: GenerationPlan, started: float) -> None:
    done = sum(len(entry["results"]) for entry in stats.values())
    ok = sum(sum(entry["results"].values()) for entry in stats.values())
    elapsed = time.perf_counter() - started
    wanted = plan.episodes_per_configuration * len(stats)
    accepted = sum(min(sum(e["results"].values()), plan.episodes_per_configuration) for e in stats.values())
    logger.info(
        "{}/{} accepted, {} attempts ({:.0%} success), {:.1f} attempts/min",
        accepted,
        wanted,
        done,
        ok / done if done else 0.0,
        60.0 * done / elapsed if elapsed > 0 else 0.0,
    )


def versions() -> dict[str, str]:
    """Return the versions that shape generated episodes."""
    import mujoco  # noqa: PLC0415

    found = {"generator": GENERATOR_VERSION, "mujoco": mujoco.__version__}
    try:
        found["physicalai-mujoco-plugin"] = metadata.version("physicalai-mujoco-plugin")
    except metadata.PackageNotFoundError:
        found["physicalai-mujoco-plugin"] = "unknown"
    return found


def _write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=1, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    msg = f"{type(value).__name__} is not JSON serialisable"
    raise TypeError(msg)


__all__ = [
    "CAMERAS",
    "CHANNEL_NAMES",
    "DATASET_SIZES",
    "FPS",
    "GENERATOR_VERSION",
    "ROBOT_TYPE",
    "EpisodeRunner",
    "GenerationPlan",
    "RunnerSettings",
    "attempt_dir",
    "attempt_seed",
    "generate",
    "training_configurations",
]
