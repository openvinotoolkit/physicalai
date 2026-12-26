# Changelog

## Unreleased

### Added

* **mujoco:** Single-arm SO-101 `bucket_sort`, with half-size buckets and resistor, 70%-size battery and CPU, a reachable randomized layout and task-focused cameras. Its contact-driven autopilot accounts for the five-joint arm and hinged gripper, validates trajectories before running them, and supports Studio automatic recording through the existing virtual leader and `/autopilot/v1` episodes. Other robots keep their full-size props.
* **mujoco:** The autopilot protocol for Physical AI Studio (`/autopilot/v1`, protocol 1 of `physicalai-studio-plugin` 0.6): Studio starts an episode with `POST /autopilot/v1/episodes`, the simulation lays the scene out and reports it `ready` with its instruction, Studio begins it, the demonstrator leads Studio's follower as a virtual leader, and the simulation ends the episode once with its outcome (`success`, `failure`, `stalled` or `aborted`) and gives the scene settings back. One episode at a time, with ids chosen by the simulation; a new `POST` replaces the episode in progress. The conveyor and bucket_sort scenes support it; others say why not. Simulated follower entries carry an `AutopilotSpec` whose leader reads the simulation Studio started.
* **mujoco:** An episode in progress ends as `aborted` after 1 s without a `GET /leader` read or a request under `/autopilot/v1`, and before any other change to the scene applies: a control request, a viewer control, the native viewer's reset, a scene switch or shutdown. Nothing answers `409` for these.
* **mujoco:** `GET /leader` samples carry the autopilot episode's `episode_id` and `phase`, which `MuJoCoVirtualLeader` exposes on each observation and as attributes.
* **mujoco:** Teleoperate the arms from the viewer: **Drag the grippers** in the **Teleop** folder (`POST /teleop`) shows a handle at each gripper, which inverse kinematics follows. Actions are ignored while it drives the arms.
* **mujoco:** Teleoperate from a VR headset (Meta Quest): `start --xr-port` serves a WebXR page over HTTPS (a self-signed certificate made with `openssl`) that draws the simulation in 3D, life-size, over passthrough (meshes sent once, then the bodies' poses at 60 Hz), with the camera streams above it. Holding a controller's grip moves its arm's gripper with the controller, the trigger closes it. The page pairs with a six-digit code, and one page drives the arms at a time.
* **mujoco:** Teleoperation that takes the arms, from the viewer's gripper handles or a headset, ends an autopilot episode in progress as `aborted`, and `/autopilot/v1` reports the scene unsupported while it drives.
* **mujoco:** OpenArm v2 twin (`openarm`, provisional): Enactic's bimanual MJCF under LeRobot's `BiOpenArmFollower` names and units, in the new `openarm_cell` scene with the cell's overhead camera. OpenArm is not in MuJoCo Menagerie, so the model downloads on first use from the pinned `openarm-mujoco` 2.3.0 source archive on PyPI into the Menagerie cache (`OPENARM_MUJOCO_ROOT` overrides it); `prefetch` fetches it too.
* **mujoco:** Camera streams also render geom group 5 (`CAMERA_ONLY_GEOM_GROUP`), which viewers hide: the OpenArm Cell's opaque wall panels, whose glass stand-ins the viewer leaves out.

### Changed

* **mujoco:** The `bucket_sort` and `multiple_pick_place` autopilots return to their scene home before reporting success, and an automatic recording ends as soon as the arm is home. Standalone episodes use the configured success dwell before the next episode. Studio automatic recordings now include the return-home motion instead of ending while the arm is still over the placed object.
* **mujoco:** The SO-101 arm is now MuJoCo Menagerie's `robotstudio_so101` loaded through the pinned `mujoco-menagerie` package (2026.9.4), which downloads it on first use (about 4 MB) into a per-user cache. Scenes hold no robot: `SceneConfig.load_model()` attaches the arm at each scene's `robot_mount` frame. Joint and camera names, normalized units, camera views and physics are unchanged. `urdf/so101/so101.xml`, `so101_robot_bodies.xml`, `so101_robot_config.xml` and `urdf/so101_dual/` are removed; `mujoco.MjModel.from_xml_path` on a scene file now gives a model without the arm.
* **mujoco:** `physicalai-mujoco-so101 start` downloads the robot model before it starts the simulation owner, with a progress bar, so a slow first download no longer fails as an owner startup timeout. The new `physicalai-mujoco-so101 prefetch` command downloads every robot model ahead of time for offline machines.
* **mujoco:** Every MuJoCo follower in Studio has a 3D model. The SO-101s keep their URDFs; the others, the WidowX AI's included, get a URDF built from the robot's MuJoCo model on first use and cached per user, so the robot page and dataset playback no longer wait forever on "Loading robot model...".
* **mujoco:** Studio's MuJoCo follower probes report an owner as online only when it drives that entry's joints, so the single-arm entry no longer attaches to a bimanual simulation or the other way round.
* **mujoco:** The viewer's autopilot option for the hand-added MuJoCo Virtual Leader is labelled **Virtual leader (manual teleop)**. The overview camera is no longer locked while Studio records; a switch during an autopilot episode ends the episode.

### Removed

* **mujoco:** `POST /studio/recording` (now `404`), the viewer's **Record in Studio** controls, the `start --studio-url` option and `MuJoCoRobot(studio_url=...)`: the simulation no longer connects to Studio, whose websocket session it used has not worked since Studio's runtime sessions changed. Studio records the autopilot from its recording page instead.

## [0.6.1](https://github.com/openvinotoolkit/physicalai/compare/physicalai-mujoco-plugin-v0.6.0...physicalai-mujoco-plugin-v0.6.1) (2026-12-01)


### 🔧 Chores

* move robot plugins into `./plugins/robots` ([#484](https://github.com/openvinotoolkit/physicalai/issues/484)) ([c2535de](https://github.com/openvinotoolkit/physicalai/commit/c2535de38a38950f4ad0f4b73178ba53429efa16))

## [0.6.0](https://github.com/openvinotoolkit/physicalai/compare/physicalai-mujoco-plugin-v0.5.0...physicalai-mujoco-plugin-v0.6.0) (2026-11-20)


### ✨ Features

* **mujoco:** add the OpenArm v2 twin and the OpenArm Cell scene ([#435](https://github.com/openvinotoolkit/physicalai/issues/435)) ([761e832](https://github.com/openvinotoolkit/physicalai/commit/761e8324f5a4937b55dc603bdfce0bcd6b68f8da))
* **mujoco:** serve the autopilot contract and drop the Studio recorder ([#473](https://github.com/openvinotoolkit/physicalai/issues/473)) ([bbb24c7](https://github.com/openvinotoolkit/physicalai/commit/bbb24c7e07e4cdf6d8f7011e73316fa8c7802462))
* **mujoco:** show a target ghost of every robot in the viewer ([#438](https://github.com/openvinotoolkit/physicalai/issues/438)) ([6d3c5fb](https://github.com/openvinotoolkit/physicalai/commit/6d3c5fb75b9db4cd5f51fb67de610f531bc667f1))
* **rebot-b601:** add feedforward, speed limits, safe start-up and park ([#433](https://github.com/openvinotoolkit/physicalai/issues/433)) ([75f24e4](https://github.com/openvinotoolkit/physicalai/commit/75f24e4adc4215b74354959ce9f41483bfc2135a))


### ✅ Tests

* **mujoco:** retry shared-owner port collisions ([#431](https://github.com/openvinotoolkit/physicalai/issues/431)) ([ee381b7](https://github.com/openvinotoolkit/physicalai/commit/ee381b7b7643d173e9b6b74e8702fa6e800b2943))


### 🔧 Chores

* **deps:** lock file maintenance ([#428](https://github.com/openvinotoolkit/physicalai/issues/428)) ([c45cf71](https://github.com/openvinotoolkit/physicalai/commit/c45cf71f0ff5ac0d7762c2a5b9e198fedc896355))

## [0.5.0](https://github.com/openvinotoolkit/physicalai/compare/physicalai-mujoco-plugin-v0.4.0...physicalai-mujoco-plugin-v0.5.0) (2026-10-30)


### ✨ Features

* **mujoco:** add a scripted demonstrator for bucket_sort ([#400](https://github.com/openvinotoolkit/physicalai/issues/400)) ([3f0869f](https://github.com/openvinotoolkit/physicalai/commit/3f0869f3f4a3bcd189390cd16491fcb2bf445929))
* **mujoco:** add the bucket_sort scene for the Franka FR3 ([#398](https://github.com/openvinotoolkit/physicalai/issues/398)) ([06df4b0](https://github.com/openvinotoolkit/physicalai/commit/06df4b07e15205848f8b8345c7a6b707038bf416))
* **mujoco:** Franka FR3 with hand and FR3 Duo twins, ease streamed actions ([#393](https://github.com/openvinotoolkit/physicalai/issues/393)) ([ab545d8](https://github.com/openvinotoolkit/physicalai/commit/ab545d868754fbb5bb4d61449da7239c1f944f11))
* **mujoco:** record bucket_sort in Studio, run it on more arms, and give every robot a 3D model ([#404](https://github.com/openvinotoolkit/physicalai/issues/404)) ([70a360b](https://github.com/openvinotoolkit/physicalai/commit/70a360b15c749a64b8460cdbd3157a2b8726f925))
* **mujoco:** start Studio's viewer dark and close on the bucket_sort table ([#415](https://github.com/openvinotoolkit/physicalai/issues/415)) ([3c92c1f](https://github.com/openvinotoolkit/physicalai/commit/3c92c1f18527afc7feb019bdd255cc64d27c729b))


### 🐛 Bug Fixes

* **mujoco-plugin:** write the README for a PyPI install ([#389](https://github.com/openvinotoolkit/physicalai/issues/389)) ([a3b1359](https://github.com/openvinotoolkit/physicalai/commit/a3b1359be93a180d2b3e5696afe93069339a9034))
* **mujoco:** require physicalai-studio-plugin 0.5.0 ([#423](https://github.com/openvinotoolkit/physicalai/issues/423)) ([ca89a35](https://github.com/openvinotoolkit/physicalai/commit/ca89a35bcf4a2da824749d9e24f6e8bd190c06e1))
* **mujoco:** show camera previews in the viewer on first start ([#399](https://github.com/openvinotoolkit/physicalai/issues/399)) ([e93eb9c](https://github.com/openvinotoolkit/physicalai/commit/e93eb9c575c01672873540098c4fa3320e092577))


### 📚 Documentation

* add a tutorial that runs a policy in the MuJoCo simulation ([#380](https://github.com/openvinotoolkit/physicalai/issues/380)) ([7308fcc](https://github.com/openvinotoolkit/physicalai/commit/7308fcc45ebd624110d0c3a50fce4a06cf87dae8))


### 🔧 Chores

* deprecate `RobotAdapterOptions` ([#374](https://github.com/openvinotoolkit/physicalai/issues/374)) ([0ca5b8e](https://github.com/openvinotoolkit/physicalai/commit/0ca5b8e06c132aa2c83aa7a92bc6dfb79a7b231f))

## [0.4.0](https://github.com/openvinotoolkit/physicalai/compare/physicalai-mujoco-plugin-v0.3.1...physicalai-mujoco-plugin-v0.4.0) (2026-10-20)


### ✨ Features

* **mujoco:** add a compact viewer theme and require physicalai-studio-plugin 0.4.0 ([#381](https://github.com/openvinotoolkit/physicalai/issues/381)) ([9ca3c5f](https://github.com/openvinotoolkit/physicalai/commit/9ca3c5fe25162d541735030330135bb12b457b6f))
* **mujoco:** simulate any MuJoCo Menagerie robot with MuJoCoRobot ([#337](https://github.com/openvinotoolkit/physicalai/issues/337)) ([53af2a0](https://github.com/openvinotoolkit/physicalai/commit/53af2a0d5ab81c9a816311c70d0cee4f3ad5c84d))
* **mujoco:** simulate legged robots, twins/bimanual and dataset arms with cameras and replay ([#353](https://github.com/openvinotoolkit/physicalai/issues/353)) ([7961daa](https://github.com/openvinotoolkit/physicalai/commit/7961daa1f04533c13c949e18b301c09b46ba0d0f))


### ♻️ Code Refactoring

* **mujoco:** rename the plugin to physicalai-mujoco-plugin ([#336](https://github.com/openvinotoolkit/physicalai/issues/336)) ([efb9f11](https://github.com/openvinotoolkit/physicalai/commit/efb9f11c6afbf10da4e2f77da29b7917f94d1c35))

## [0.3.1](https://github.com/MarkRedeman/physicalai-plugins/compare/physicalai-mujoco-so101-plugin-v0.3.0...physicalai-mujoco-so101-plugin-v0.3.1) (2026-09-09)


### Bug Fixes

* **mujoco:** Migrate deprecated API ([8cecff7](https://github.com/MarkRedeman/physicalai-plugins/commit/8cecff7eaceeaaac785eb6325bc9178e6c2f3c2b))
* Update deprecated apis ([3f66db8](https://github.com/MarkRedeman/physicalai-plugins/commit/3f66db862c741de0217951e4ff8bfa44eb2b0f09))

## [0.3.0](https://github.com/MarkRedeman/physicalai-plugins/compare/physicalai-mujoco-so101-plugin-v0.2.3...physicalai-mujoco-so101-plugin-v0.3.0) (2026-09-04)


### Features

* Mark advanced fields as advanced configuration ([817999b](https://github.com/MarkRedeman/physicalai-plugins/commit/817999bc0133f92755bca5fd22e043d4b4faf136))
* Mark advanced fields as advanced configuration ([55e8b0b](https://github.com/MarkRedeman/physicalai-plugins/commit/55e8b0be1fcadc88274d1db4df73e437cd33710d))


### Bug Fixes

* **mujoco:** Type shared robot catalog config ([dba79f1](https://github.com/MarkRedeman/physicalai-plugins/commit/dba79f1cc028a8c11a9ab3d5728461968277ca0e))
* **mujoco:** Type shared robot catalog config ([affe78f](https://github.com/MarkRedeman/physicalai-plugins/commit/affe78fa7e9dd61bc1496a88abeb45dd034def66))

## [0.2.3](https://github.com/MarkRedeman/physicalai-plugins/compare/physicalai-mujoco-so101-plugin-v0.2.2...physicalai-mujoco-so101-plugin-v0.2.3) (2026-08-29)


### Bug Fixes

* **release:** Run smoke checks in installed environment ([af81d4a](https://github.com/MarkRedeman/physicalai-plugins/commit/af81d4a51f45794fe3c8e9dd94e092475b66aec6))
* **release:** Run smoke checks in installed environment ([ff9834a](https://github.com/MarkRedeman/physicalai-plugins/commit/ff9834ac0237413f3fe2c4efdeae1cb8272ade0c))

## [0.2.2](https://github.com/MarkRedeman/physicalai-plugins/compare/physicalai-mujoco-so101-plugin-v0.2.1...physicalai-mujoco-so101-plugin-v0.2.2) (2026-08-29)


### Documentation

* Add integration information ([5635312](https://github.com/MarkRedeman/physicalai-plugins/commit/563531217cdbc5224a4d935c5c87d7a9d98d8c34))

## [0.2.1](https://github.com/MarkRedeman/physicalai-plugins/compare/physicalai-mujoco-so101-plugin-v0.2.0...physicalai-mujoco-so101-plugin-v0.2.1) (2026-08-29)


### Bug Fixes

* **release:** Build component-tagged distributions ([b78cc7b](https://github.com/MarkRedeman/physicalai-plugins/commit/b78cc7b0b9eaf837fedec8c3e60180b9920d73ad))
* **release:** Build component-tagged distributions ([d9e0af6](https://github.com/MarkRedeman/physicalai-plugins/commit/d9e0af6185b8df04be5e3cca4209a770024c4909))

## [0.2.0](https://github.com/MarkRedeman/physicalai-plugins/compare/physicalai-mujoco-so101-plugin-v0.1.0...physicalai-mujoco-so101-plugin-v0.2.0) (2026-08-28)


### Features

* **mujoco:** Add rest rtsp server for cameras, bimanual scene and update API ([947c1dd](https://github.com/MarkRedeman/physicalai-plugins/commit/947c1dd4fa799542f8386471610f4f3bdde77ea6))
* Run examples via the physicalai CLI with teleop action sources ([f8cf0b6](https://github.com/MarkRedeman/physicalai-plugins/commit/f8cf0b69e48f4b970786e8ff8a0143aa1ff2a1cb))
* So101 mujoco plugin ([60ca885](https://github.com/MarkRedeman/physicalai-plugins/commit/60ca88507e02374d7eab104d7b759ee30759ce49))
* So101 mujoco plugin ([f6d148e](https://github.com/MarkRedeman/physicalai-plugins/commit/f6d148e9afc2ef9d26261512493501c3ac3a1d4c))


### Bug Fixes

* Fix lint and tests ([6d0bc4d](https://github.com/MarkRedeman/physicalai-plugins/commit/6d0bc4d7234568ff1773b1e314002e9a42f5dd13))
* Ignore nosec b310 ([bf96635](https://github.com/MarkRedeman/physicalai-plugins/commit/bf96635b1618e06f6ceb438d3e70a74d07e1ee7c))
* **pkg:** Cap hatchling &lt;1.30 to emit Metadata 2.4 ([37b7008](https://github.com/MarkRedeman/physicalai-plugins/commit/37b7008fec6e8999a6acc8eea319742af9cf2bb4))
* **pkg:** Cap hatchling &lt;1.30 to emit Metadata 2.4 ([bbeaa3c](https://github.com/MarkRedeman/physicalai-plugins/commit/bbeaa3c10103df1ebe6ad7165e2280d4ed9654ec))
* Remove source and category ([bff7453](https://github.com/MarkRedeman/physicalai-plugins/commit/bff74537ad3222e2ed35521f6cd98e9ff498dfb9))


### Documentation

* Improve the individual package READMEs ([de27f83](https://github.com/MarkRedeman/physicalai-plugins/commit/de27f831cacea926454364f7712392733e803da9))
* Update readme and use physicalai runtime for examples ([6876999](https://github.com/MarkRedeman/physicalai-plugins/commit/687699943906f5d0e68e0c9d9464fff86862fd3e))


### Chores

* Add mujoco plugin to release-please config ([14f6046](https://github.com/MarkRedeman/physicalai-plugins/commit/14f604677376c8193343e728d88643cd7f57451e))
* Add mujoco plugin to release-please config ([21ca544](https://github.com/MarkRedeman/physicalai-plugins/commit/21ca5443f69861a1d14e5e6eb4c449da341b1094))
* Apply code review suggestions ([ae7729a](https://github.com/MarkRedeman/physicalai-plugins/commit/ae7729ae59a9f31bb3339532407f7e1603f6ebdb))
* Apply review suggestions ([b70dbfb](https://github.com/MarkRedeman/physicalai-plugins/commit/b70dbfbf203941e8863ef5a6ff4a0c64dc3a9d16))
* Exclude example files from the PyPI bundle for all packages ([ba9d80b](https://github.com/MarkRedeman/physicalai-plugins/commit/ba9d80b8d980aedd86c89bd3be79958bad756c71))
* Update repo URLs for rename to physicalai-plugins ([15a2d1e](https://github.com/MarkRedeman/physicalai-plugins/commit/15a2d1ec048f5d06b7ae47c8f8b305e1aa27b98f))
* Update repo URLs for rename to physicalai-plugins ([064f603](https://github.com/MarkRedeman/physicalai-plugins/commit/064f603125d73c0fb292788d470d14ac290c077e))
