# Changelog

All notable changes to this package are documented in this file.

## Unreleased

- **Upgrade:** Studio now exposes `dynamics_factor` for single and bimanual
  FR3 followers. The driver and Studio default to `0.7` instead of `0.3` to
  reduce leader-follower lag. This also raises velocity, acceleration and jerk
  limits for saved configurations without the field. Set `0.3` explicitly to
  retain the previous limits. The standalone GELLO example still uses `0.3`.

- The FR3's control loop can be pinned to a CPU core from Studio: the single-arm form
  gains an advanced **Control CPU** setting and the bimanual form one per arm. It takes
  one core, a list such as `5,6,7,8` or a range such as `5-8`, and `FrankaFR3(cpu=...)`
  takes a list of cores as well as one. A core Studio may not run on is refused when the
  driver is built. `FrankaFR3.set_cpu` moves a running control loop to other cores, and
  `apply_settings` lets an application apply newly saved settings to a connected driver:
  non-overlapping CPU changes at once, cyclic core swaps and other settings
  after a reconnect. The driver verifies effective affinity and attempts to
  roll back failed updates. Explicit pinning requires Linux affinity support.
- Fix the Franka Hand not following the GELLO trigger in Studio: the leader sent the
  trigger as a fraction where `FrankaFR3` takes a width in meters, so the hand stayed
  open until the trigger was pressed past 92 %. `GelloLeader` and
  `BimanualGelloLeader` gain `gripper_open_width_m`, which Studio's GELLO builders set
  to 0.08: the last value of each arm is then a width command, the trigger fraction
  times that width. Without it the value is still the fraction.
- The Franka Hand follows a commanded width above 0.04 m and grasps with force at or
  below it, holding until the command opens past 0.048 m (the thresholds of Franka's
  GELLO gripper client). Before, every closing command was a grasp, so the hand had no
  positions between open and closed.
- The Franka Hand skips a command for the width it already reports, so holding the
  measured state (as Studio does when teleoperation stops or the arm goes home) no
  longer replaces a grasp with a move.
- `FrankaFR3` runs its 1 kHz FCI loop in a separate process and the Franka Hand in
  another: `pylibfranka` holds the GIL while waiting for robot packets, so a loop in
  a thread starved, and was starved by, the rest of the interpreter.
- `FrankaFR3` defaults to `control_mode="impedance"`: torques with the joint
  impedance gains of Franka's GELLO controller, which avoids the
  `joint_motion_generator_*_discontinuity` reflexes of joint position control.
  `control_mode="position"` keeps the joint position interface.
- Targets follow a jerk-limited tracker (`dynamics_factor`, default 0.7 of the FR3
  limits) instead of `goal_time` interpolation; `goal_time` is still accepted.
- New `FrankaFR3` options: `dynamics_factor`, `gripper_force_n`, `joint_limits`,
  `limit_margin_deg`, `cpu`, `rt_priority`; `prepare()`, `last_error` and
  `loop_overruns`. Closing the hand grasps with `gripper_force_n`.
- Joint targets and GELLO readings are clipped to the FR3 hardware limits minus 5°
  instead of the URDF limits, which clipped real poses such as the GELLO rest pose.
- `BimanualFrankaFR3` prepares both arms before either control loop starts.
- `physicalai-gello-calibrate --robot HOST` matches a robot's current pose and
  `--mirror-port`/`--mirror-calibration` mirrors the other Duo arm; both give exact
  offsets instead of 90° steps.
- The last 500 control cycles are saved to `franka-<host>-abort.npz` (after a clean
  stop: `-last.npz`) in the system temp directory, `/tmp` on Linux, for post-mortems.
- Examples: `gello_teleop.py` (teleoperation workflow on the plugin drivers) and
  `joint_inspector.py` (read-only robot/GELLO values in a browser).

## 0.1.0

- Add single-arm and bimanual Franka Research 3 follower drivers.
- Add Physical AI Studio catalog entries and bundled FR3 visualization assets.
