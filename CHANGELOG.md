# Changelog

## Unreleased

### Breaking Changes

- Remove deprecated config compatibility shims. Use jsonargparse for typed
  construction and `Config.from_instance()` / `Config.load()` for portable
  configuration recipes.

### Features

- Add `Config.to_yaml()` for in-memory YAML serialization.
- Add the `vla_jepa` preprocessor so VLA-JEPA OpenVINO exports run without the
  training library or PyTorch.
- Add the `noise` preprocessor, which draws fresh flow-matching start noise on
  every call for exports that take the noise as a graph input.
- Add the `task_index` preprocessor, which maps a `task` prompt to the index a
  multi-task export without a language model (such as a multi-task ACT) takes.

## [0.6.1](https://github.com/openvinotoolkit/physicalai/compare/v0.6.0...v0.6.1) (2027-01-01)


### 🔧 Chores

* **deps:** update github actions ([#597](https://github.com/openvinotoolkit/physicalai/issues/597)) ([a5b06e0](https://github.com/openvinotoolkit/physicalai/commit/a5b06e079edd99fe5e1c3111e24c0d91e8e01311))

## [0.6.0](https://github.com/openvinotoolkit/physicalai/compare/v0.5.0...v0.6.0) (2026-12-30)


### ✨ Features

* **cameras:** physicalai camera plugins ([#554](https://github.com/openvinotoolkit/physicalai/issues/554)) ([7375578](https://github.com/openvinotoolkit/physicalai/commit/7375578dbdab4d0562a4ce5192cf4da4d547e2f0))


### 📚 Documentation

* **agents:** add change discipline, scoped hooks, and PR diff audit ([#579](https://github.com/openvinotoolkit/physicalai/issues/579)) ([96bd01a](https://github.com/openvinotoolkit/physicalai/commit/96bd01a57feb38d4d050e6af6ec72e98a2abfdb1))
* **contributing:** add external contribution guidelines and verification tiers ([#578](https://github.com/openvinotoolkit/physicalai/issues/578)) ([5902b1d](https://github.com/openvinotoolkit/physicalai/commit/5902b1da201ce723c216adb1f1f8a6f298e43a34))


### 🔧 Chores

* **main:** release physicalai-mujoco-plugin 0.7.0 ([#571](https://github.com/openvinotoolkit/physicalai/issues/571)) ([4cf6cfb](https://github.com/openvinotoolkit/physicalai/commit/4cf6cfb16f942c8a19cd5541d11c70cc45240a7e))
* **main:** release physicalai-studio-plugin 0.8.0 ([#593](https://github.com/openvinotoolkit/physicalai/issues/593)) ([14ad6bc](https://github.com/openvinotoolkit/physicalai/commit/14ad6bc46cf1672e719ee44b7787088476b64e25))
* **pr:** add structured PR template and create-pr skill ([#576](https://github.com/openvinotoolkit/physicalai/issues/576)) ([a649877](https://github.com/openvinotoolkit/physicalai/commit/a649877e851e03e83ade823fdc238a46d0d8e9e4))

## [0.5.0](https://github.com/openvinotoolkit/physicalai/compare/v0.4.0...v0.5.0) (2026-12-21)

### ✨ Features

* Add `physicalai doctor` command ([#467](https://github.com/openvinotoolkit/physicalai/issues/467)) ([7eefefa](https://github.com/openvinotoolkit/physicalai/commit/7eefefac17ae90a86d8c0a70ab8d3dfa597b42de))
* **benchmark:** report p95/p99 latency and RSS memory in InferenceLatencyBenchmark ([#526](https://github.com/openvinotoolkit/physicalai/issues/526)) ([e14e831](https://github.com/openvinotoolkit/physicalai/commit/e14e8319c5b4a7f38fbb2482b17426c23bf9d98d))
* **capture:** support configurable maximum timestamp skew in read_cameras ([#481](https://github.com/openvinotoolkit/physicalai/issues/481)) ([097084b](https://github.com/openvinotoolkit/physicalai/commit/097084b50a752f853d409545022891dc03a7b0e9))
* **inference,runtime,cli:** derive effective chunk_size, dynamic serve backend, and task flush ([#547](https://github.com/openvinotoolkit/physicalai/issues/547)) ([462d24e](https://github.com/openvinotoolkit/physicalai/commit/462d24ef84a82279faa13c8994646d8cb37609a9))
* **inference:** add a noise preprocessor for flow-matching exports ([#455](https://github.com/openvinotoolkit/physicalai/issues/455)) ([8381d43](https://github.com/openvinotoolkit/physicalai/commit/8381d439c2660d357b4b9d633f28ea7e7ed42c81))
* **inference:** add a task_index preprocessor for multi-task exports without a language model ([#477](https://github.com/openvinotoolkit/physicalai/issues/477)) ([e089a02](https://github.com/openvinotoolkit/physicalai/commit/e089a021ab527da1f119bbf3fe888dd14705b1fc))
* **inference:** add contained_path, BinaryGripperPostprocessor, and observation utils ([#540](https://github.com/openvinotoolkit/physicalai/issues/540)) ([9a1420d](https://github.com/openvinotoolkit/physicalai/commit/9a1420d7e36d55ee5262c542860fd617e558e8b1))
* **inference:** add RuntimeAdapter.reset() and uint8 support in InferenceFeature & RandomInputSource ([#507](https://github.com/openvinotoolkit/physicalai/issues/507)) ([9cc1c87](https://github.com/openvinotoolkit/physicalai/commit/9cc1c8754ee9fa53db0f3851f6ebf74ac4cd8449))
* **inference:** add VLA-JEPA preprocessor ([#441](https://github.com/openvinotoolkit/physicalai/issues/441)) ([b6b846a](https://github.com/openvinotoolkit/physicalai/commit/b6b846ae9ea37d77b55dc032eba16a3a2427cc37))
* **inference:** check the observation state width against the trained policy ([#544](https://github.com/openvinotoolkit/physicalai/issues/544)) ([3a70595](https://github.com/openvinotoolkit/physicalai/commit/3a705956a96c22a1a7536ac2cfc1f2be0e864384))
* **isolate:** add PAI1 Worker RPC, multi-profile Environment, and terminal hand-over ([#541](https://github.com/openvinotoolkit/physicalai/issues/541)) ([2b7e70d](https://github.com/openvinotoolkit/physicalai/commit/2b7e70d0632f45dac4036f7af8d0f40853b1691a))
* **isolate:** manage the environment cache and run external interpreters ([#490](https://github.com/openvinotoolkit/physicalai/issues/490)) ([d08efb7](https://github.com/openvinotoolkit/physicalai/commit/d08efb735c76fcd8ec954c9a54a44897484ff766))
* **isolate:** prepare and run locked Python environments for workers ([#479](https://github.com/openvinotoolkit/physicalai/issues/479)) ([30dd715](https://github.com/openvinotoolkit/physicalai/commit/30dd715582477605b7a32563f886e636cbae8e51))
* **mujoco:** add bucket sort and multi pick and place scenes for SO101 ([#513](https://github.com/openvinotoolkit/physicalai/issues/513)) ([9948ed1](https://github.com/openvinotoolkit/physicalai/commit/9948ed1109b25525bcbad2ea2a259f0ba45c86b1))
* **mujoco:** add the OpenArm v2 twin and the OpenArm Cell scene ([#435](https://github.com/openvinotoolkit/physicalai/issues/435)) ([761e832](https://github.com/openvinotoolkit/physicalai/commit/761e8324f5a4937b55dc603bdfce0bcd6b68f8da))
* **mujoco:** serve the autopilot contract and drop the Studio recorder ([#473](https://github.com/openvinotoolkit/physicalai/issues/473)) ([bbb24c7](https://github.com/openvinotoolkit/physicalai/commit/bbb24c7e07e4cdf6d8f7011e73316fa8c7802462))
* observation history policy source ([#453](https://github.com/openvinotoolkit/physicalai/issues/453)) ([a23c9a0](https://github.com/openvinotoolkit/physicalai/commit/a23c9a024f6f6541f685dd84f6a9cd420f5269be))
* **openarm:** add the OpenArm plugin with a 3D model for Studio ([#539](https://github.com/openvinotoolkit/physicalai/issues/539)) ([417b060](https://github.com/openvinotoolkit/physicalai/commit/417b0600aa210931a145bad13b5d1797fd2778a1))
* **openarm:** make the gripper's widest opening a Studio setting ([#555](https://github.com/openvinotoolkit/physicalai/issues/555)) ([79d1fbc](https://github.com/openvinotoolkit/physicalai/commit/79d1fbce1063ff21ae32e3ec8fa225ec4eaa93dd))
* Patch Policy Processors ([#538](https://github.com/openvinotoolkit/physicalai/issues/538)) ([40400a1](https://github.com/openvinotoolkit/physicalai/commit/40400a19386c142d12ad8c255babfb5f2345084c))
* **runtime:** add ActionLimitsCallback for action limit guardrails ([#542](https://github.com/openvinotoolkit/physicalai/issues/542)) ([ad15c4b](https://github.com/openvinotoolkit/physicalai/commit/ad15c4b50bf2ce193d460cd3d607f46d7af67933))
* **studio-plugin:** add camera catalog and UI contracts ([#553](https://github.com/openvinotoolkit/physicalai/issues/553)) ([9ba3f08](https://github.com/openvinotoolkit/physicalai/commit/9ba3f08c60c15f42c0e5500f14d74687f34f15a5))
* **studio-plugin:** add the autopilot contract ([#472](https://github.com/openvinotoolkit/physicalai/issues/472)) ([cd997b5](https://github.com/openvinotoolkit/physicalai/commit/cd997b5379a47ad9f1c4859d17814c33e02a5608))


### 🐛 Bug Fixes

* Camera recapture bug ending in infinite failure of camera capturing ([#534](https://github.com/openvinotoolkit/physicalai/issues/534)) ([ed97f39](https://github.com/openvinotoolkit/physicalai/commit/ed97f395d43d9d7bc52efc8cddfb126be4e8f43f))
* **capture:** handle timeouts properly in read_cameras and support empty cameras ([#458](https://github.com/openvinotoolkit/physicalai/issues/458)) ([493edb8](https://github.com/openvinotoolkit/physicalai/commit/493edb87223e8dd505d0fa1f58065b3aaa52e82d))
* **capture:** RealSense depth streaming is now off by default. Set `enable_depth=True` on `RealSenseCamera` (`enable_depth: true` in YAML `init_args`) if you use `read_depth()` or `read_rgbd()` ([#488](https://github.com/openvinotoolkit/physicalai/issues/488)) ([92ebb85](https://github.com/openvinotoolkit/physicalai/commit/92ebb85ab135baca95e80ddfbdda460c200fff16))
* **capture:** open a USB camera that moved to another port (SPS 2026) ([#549](https://github.com/openvinotoolkit/physicalai/issues/549)) ([004d7c4](https://github.com/openvinotoolkit/physicalai/commit/004d7c437a0c8e8a76d7db82f239ae6c108e2c5e))
* **capture:** set _layout_ = "ms" on packed FrameHeader for Python 3.14 ([#503](https://github.com/openvinotoolkit/physicalai/issues/503)) ([cfb01d2](https://github.com/openvinotoolkit/physicalai/commit/cfb01d2edb9ec504c53e51b09de56b05fa17dd81))
* **inference:** accept a single camera in MolmoAct2 and reject a missing one ([#450](https://github.com/openvinotoolkit/physicalai/issues/450)) ([c116787](https://github.com/openvinotoolkit/physicalai/commit/c116787bc79c1a1214c03539c217ffe726419663))
* **inference:** load the model artifact the manifest declares ([#396](https://github.com/openvinotoolkit/physicalai/issues/396)) ([bcbb924](https://github.com/openvinotoolkit/physicalai/commit/bcbb92458803ef6bd0492301577178a071c65c92))
* **inference:** prefer an Intel GPU for OpenVINO device "auto" (SPS 2026) ([#548](https://github.com/openvinotoolkit/physicalai/issues/548)) ([87aa37e](https://github.com/openvinotoolkit/physicalai/commit/87aa37e38d822755281f2041b17833dce8e290ae))
* **mujoco:** cap mjviser to avoid conflicting MuJoCo packages ([#489](https://github.com/openvinotoolkit/physicalai/issues/489)) ([6fe5d0f](https://github.com/openvinotoolkit/physicalai/commit/6fe5d0f0a81c62c90055d3bc93ea83f584874052))
* **mujoco:** match the reBot twin's gravity, damping and friction to the real arm (SPS 2026) ([#574](https://github.com/openvinotoolkit/physicalai/issues/574)) ([b66ab0d](https://github.com/openvinotoolkit/physicalai/commit/b66ab0dd21cf39920caf51d4d2cba5edf529601c))
* **rebot-b601:** time the RS gripper's stall checks instead of counting commands ([#454](https://github.com/openvinotoolkit/physicalai/issues/454)) ([dceb16b](https://github.com/openvinotoolkit/physicalai/commit/dceb16bbcc88ad5b494b0727e69e3b4ec1fd5bf8))
* **rldx1:** don't scale the caller's float images in place ([#528](https://github.com/openvinotoolkit/physicalai/issues/528)) ([1d18c15](https://github.com/openvinotoolkit/physicalai/commit/1d18c151387fbbc5b5a017687993105f43292c07))
* **runtime:** `SyncExecution` now defaults to `request_threshold=0.0` and consumes the full action chunk before replanning. Set `request_threshold: 0.5` in existing recipes to retain the old default ([#546](https://github.com/openvinotoolkit/physicalai/issues/546)) ([5377375](https://github.com/openvinotoolkit/physicalai/commit/5377375d4a4813e2f1d0fd560a252c13726e26f0))
* **runtime:** don't stall the control loop when no Rerun viewer is running (SPS 2026) ([#501](https://github.com/openvinotoolkit/physicalai/issues/501)) ([e094e4b](https://github.com/openvinotoolkit/physicalai/commit/e094e4b80c5ab163e38debe7b3cf5ce3ed27a763))
* **runtime:** keep Async running at threshold 0 and warn on a dry queue ([#465](https://github.com/openvinotoolkit/physicalai/issues/465)) ([6a720a3](https://github.com/openvinotoolkit/physicalai/commit/6a720a3f12dd4765dd00fa900cb5e48747711788))
* **runtime:** keep the control loop on a fixed 30 Hz schedule on macOS (SPS 2026) ([#498](https://github.com/openvinotoolkit/physicalai/issues/498)) ([41da49c](https://github.com/openvinotoolkit/physicalai/commit/41da49c0f2348bc3a8eed3c9b6b0bec54528f0e8))
* **runtime:** reject mismatches between an export's declared real-time chunking (RTC) inputs and the execution mode at startup (`ExecutionModeError`). Use `RTCExecution` for exports with RTC and `SyncExecution` or `AsyncExecution` for exports without it, or re-export the policy for the desired mode ([#497](https://github.com/openvinotoolkit/physicalai/issues/497)) ([341fae1](https://github.com/openvinotoolkit/physicalai/commit/341fae10e32e951a79d6145a9eb05813ed91ff51))
* **runtime:** remove RTC jumps at chunk switches ([#524](https://github.com/openvinotoolkit/physicalai/issues/524)) ([b399fb7](https://github.com/openvinotoolkit/physicalai/commit/b399fb72f67b2fa74fe7dba459d01bb05b938f07))
* **runtime:** report every RTC worker error as WorkerDiedError ([#448](https://github.com/openvinotoolkit/physicalai/issues/448)) ([6461af1](https://github.com/openvinotoolkit/physicalai/commit/6461af18b131541459351fd9433e3883838e2d41))
* **transport:** accept NumPy bool scalars in msgpack payloads and predict requests ([#537](https://github.com/openvinotoolkit/physicalai/issues/537)) ([17625bb](https://github.com/openvinotoolkit/physicalai/commit/17625bb0eb3001dcd70c2b80d92c6b02536fe9e8))
* **transport:** disable TCP listeners on non-owner robot sessions ([#456](https://github.com/openvinotoolkit/physicalai/issues/456)) ([b4461cc](https://github.com/openvinotoolkit/physicalai/commit/b4461cc03adacad5a9d37bb1b2cbae31f4e7e0b3))


### 🚀 Performance Improvements

* **so101:** reduce bus traffic for so101 writes ([#474](https://github.com/openvinotoolkit/physicalai/issues/474)) ([6c4952d](https://github.com/openvinotoolkit/physicalai/commit/6c4952d798d00f0594057339da55b1bc9461a45f))


### ♻️ Code Refactoring

* move observations history back to model level ([#535](https://github.com/openvinotoolkit/physicalai/issues/535)) ([975c5ff](https://github.com/openvinotoolkit/physicalai/commit/975c5ff47445a48680391dfa22cd4f9d386f58df))
* **runtime (breaking):** remove `physicalai.runtime.observer` and its `python -m physicalai.runtime.observer` command. Use `ConsoleCallback` or `JsonlCallback`; update JSONL consumers to read `type` instead of `topic` ([#463](https://github.com/openvinotoolkit/physicalai/issues/463)) ([37a940c](https://github.com/openvinotoolkit/physicalai/commit/37a940c3b0c43ca9746f260e6e47a83651558db5))


### 📚 Documentation

* add robot plugin information ([#499](https://github.com/openvinotoolkit/physicalai/issues/499)) ([5440c3f](https://github.com/openvinotoolkit/physicalai/commit/5440c3f1b6d8bc6b1a0e2538616171f20ece80cb))
* correct remote inference execution guidance ([#485](https://github.com/openvinotoolkit/physicalai/issues/485)) ([c4942c6](https://github.com/openvinotoolkit/physicalai/commit/c4942c6712b89132a3a94cce7b86efcf0d01d47e))


### 👷 CI/CD

* auto-add pai-board issues to Physical AI project ([#462](https://github.com/openvinotoolkit/physicalai/issues/462)) ([2b5e232](https://github.com/openvinotoolkit/physicalai/commit/2b5e23212940c160a2e9f0498888d77b441a26fd))
* Automerge configuration for renovate bot PRs ([#452](https://github.com/openvinotoolkit/physicalai/issues/452)) ([ed33556](https://github.com/openvinotoolkit/physicalai/commit/ed33556c73c02a7ec8fddfa2eea4778a68223ee8))
* fix PAI board archive for cross-org issues ([#471](https://github.com/openvinotoolkit/physicalai/issues/471)) ([ac438c0](https://github.com/openvinotoolkit/physicalai/commit/ac438c08058a8a0a72c5f74140aabbccfe06a265))


### 🔧 Chores

* bump OV to 2026.5 ([#508](https://github.com/openvinotoolkit/physicalai/issues/508)) ([7df76ac](https://github.com/openvinotoolkit/physicalai/commit/7df76ace6867a1df5a4569b0b99ad786d8fe85f3))
* **deps:** bump transformers to 5.22.0 ([#444](https://github.com/openvinotoolkit/physicalai/issues/444)) ([ad2b0be](https://github.com/openvinotoolkit/physicalai/commit/ad2b0be09010d0295a7e91e183f6e73dbb823fbf))
* **deps:** lock file maintenance ([#449](https://github.com/openvinotoolkit/physicalai/issues/449)) ([fba2633](https://github.com/openvinotoolkit/physicalai/commit/fba2633a8a8b64ac28805f01ec2e6f66ee6fbfb0))
* **deps:** lock file maintenance ([#457](https://github.com/openvinotoolkit/physicalai/issues/457)) ([0ec06e9](https://github.com/openvinotoolkit/physicalai/commit/0ec06e9f38ac69170f391cf8343d83f7c6081668))
* **deps:** lock file maintenance ([#460](https://github.com/openvinotoolkit/physicalai/issues/460)) ([e3dd944](https://github.com/openvinotoolkit/physicalai/commit/e3dd9445a188f99c30afd92077b22a927c16b2bb))
* **deps:** lock file maintenance ([#483](https://github.com/openvinotoolkit/physicalai/issues/483)) ([8877973](https://github.com/openvinotoolkit/physicalai/commit/8877973b9045dcc10d5657c4a954da09dc8039c4))
* **deps:** lock file maintenance ([#504](https://github.com/openvinotoolkit/physicalai/issues/504)) ([4580232](https://github.com/openvinotoolkit/physicalai/commit/4580232b5023a82d56f47cf63e68df7809f50ffd))
* **deps:** lock file maintenance ([#532](https://github.com/openvinotoolkit/physicalai/issues/532)) ([bf5f138](https://github.com/openvinotoolkit/physicalai/commit/bf5f1389ba88be1ae8db53f5de9f931249bd483d))
* **deps:** lock file maintenance ([#552](https://github.com/openvinotoolkit/physicalai/issues/552)) ([0cf9e8c](https://github.com/openvinotoolkit/physicalai/commit/0cf9e8c3c878f6cee80ca89f372ac1efd86f4f85))
* **deps:** update github actions ([#459](https://github.com/openvinotoolkit/physicalai/issues/459)) ([c4c9454](https://github.com/openvinotoolkit/physicalai/commit/c4c94545c98e66c955eec013395732206987289a))
* **deps:** update github actions ([#505](https://github.com/openvinotoolkit/physicalai/issues/505)) ([2616ffc](https://github.com/openvinotoolkit/physicalai/commit/2616ffc53d3fe7705894d2454386e9071d08c3b5))
* **deps:** update github actions ([#559](https://github.com/openvinotoolkit/physicalai/issues/559)) ([12f8449](https://github.com/openvinotoolkit/physicalai/commit/12f844988d71f9e7b8db407cfc99f11841278bd2))
* **main:** release physicalai-lerobot-plugin 0.4.1 ([#386](https://github.com/openvinotoolkit/physicalai/issues/386)) ([c354d75](https://github.com/openvinotoolkit/physicalai/commit/c354d751b17951b1c7f4922b67f5abb8c388cedf))
* **main:** release physicalai-mujoco-plugin 0.6.0 ([#432](https://github.com/openvinotoolkit/physicalai/issues/432)) ([e149595](https://github.com/openvinotoolkit/physicalai/commit/e1495954644a6aede43eb3ec3ed04c5545221389))
* **main:** release physicalai-mujoco-plugin 0.6.1 ([#491](https://github.com/openvinotoolkit/physicalai/issues/491)) ([b100891](https://github.com/openvinotoolkit/physicalai/commit/b10089112306bb5189247b30a5348517145923ba))
* **main:** release physicalai-openarm-plugin 0.2.0 ([#550](https://github.com/openvinotoolkit/physicalai/issues/550)) ([fdc8716](https://github.com/openvinotoolkit/physicalai/commit/fdc871689f792453de04488fd19ff5d8c789012c))
* **main:** release physicalai-rebot-b601-plugin 0.9.1 ([#464](https://github.com/openvinotoolkit/physicalai/issues/464)) ([13dae12](https://github.com/openvinotoolkit/physicalai/commit/13dae122eb89d5c83c5e8f019581078f078a356f))
* **main:** release physicalai-studio-plugin 0.6.0 ([#476](https://github.com/openvinotoolkit/physicalai/issues/476)) ([c1e112d](https://github.com/openvinotoolkit/physicalai/commit/c1e112dbd19bd4b4cb62a7bca56ce2dbbcf2bba9))
* **main:** release physicalai-studio-plugin 0.7.0 ([#496](https://github.com/openvinotoolkit/physicalai/issues/496)) ([72589eb](https://github.com/openvinotoolkit/physicalai/commit/72589ebd90e582d00a3636a6f6f11f4f1fe2e3f8))
* **main:** release physicalai-trossen-plugin 0.3.0 ([#383](https://github.com/openvinotoolkit/physicalai/issues/383)) ([605304d](https://github.com/openvinotoolkit/physicalai/commit/605304d1859c598ab397fd6cc7560a0105da7a1e))
* more explicit pathlib enforcement ([#466](https://github.com/openvinotoolkit/physicalai/issues/466)) ([f492294](https://github.com/openvinotoolkit/physicalai/commit/f49229439d2c20f6ba07c58d3c15ec44f9ff13af))
* move robot plugins into `./plugins/robots` ([#484](https://github.com/openvinotoolkit/physicalai/issues/484)) ([c2535de](https://github.com/openvinotoolkit/physicalai/commit/c2535de38a38950f4ad0f4b73178ba53429efa16))

## [0.4.0](https://github.com/openvinotoolkit/physicalai/compare/v0.3.0...v0.4.0) (2026-11-06)


### ✨ Features

* add BimanualRobot and CompositeRobot ([#373](https://github.com/openvinotoolkit/physicalai/issues/373)) ([c4e2c3f](https://github.com/openvinotoolkit/physicalai/commit/c4e2c3f0e8df3c27d9237b2fba4da2943371fb90))
* add physcialai-trossen-plugin ([#365](https://github.com/openvinotoolkit/physicalai/issues/365)) ([bb7cfaf](https://github.com/openvinotoolkit/physicalai/commit/bb7cfaf946c8fccbd90d193ac0edfe3d848a858a))
* add physicalai-so101-plugin ([#367](https://github.com/openvinotoolkit/physicalai/issues/367)) ([1cc910b](https://github.com/openvinotoolkit/physicalai/commit/1cc910b451508ce40cd7319ece2a29283fadfcfb))
* control rate inflation by intermediate actions interpolation ([#311](https://github.com/openvinotoolkit/physicalai/issues/311)) ([78669a0](https://github.com/openvinotoolkit/physicalai/commit/78669a0d80b462718cd67fa3d7a6765080ed2226))
* **inference:** add deterministic adapter close lifecycle ([#372](https://github.com/openvinotoolkit/physicalai/issues/372)) ([d0f379d](https://github.com/openvinotoolkit/physicalai/commit/d0f379d7a067b0f8e1ca27d1bdcd00e896d4c6df))
* **inference:** add remote inference API ([#358](https://github.com/openvinotoolkit/physicalai/issues/358)) ([f5bc82b](https://github.com/openvinotoolkit/physicalai/commit/f5bc82b4cfc5bf7a7f8262e71876f1215231f37f))
* **mujoco:** add a compact viewer theme and require physicalai-studio-plugin 0.4.0 ([#381](https://github.com/openvinotoolkit/physicalai/issues/381)) ([9ca3c5f](https://github.com/openvinotoolkit/physicalai/commit/9ca3c5fe25162d541735030330135bb12b457b6f))
* **mujoco:** add a scripted demonstrator for bucket_sort ([#400](https://github.com/openvinotoolkit/physicalai/issues/400)) ([3f0869f](https://github.com/openvinotoolkit/physicalai/commit/3f0869f3f4a3bcd189390cd16491fcb2bf445929))
* **mujoco:** add the bucket_sort scene for the Franka FR3 ([#398](https://github.com/openvinotoolkit/physicalai/issues/398)) ([06df4b0](https://github.com/openvinotoolkit/physicalai/commit/06df4b07e15205848f8b8345c7a6b707038bf416))
* **mujoco:** Franka FR3 with hand and FR3 Duo twins, ease streamed actions ([#393](https://github.com/openvinotoolkit/physicalai/issues/393)) ([ab545d8](https://github.com/openvinotoolkit/physicalai/commit/ab545d868754fbb5bb4d61449da7239c1f944f11))
* **mujoco:** record bucket_sort in Studio, run it on more arms, and give every robot a 3D model ([#404](https://github.com/openvinotoolkit/physicalai/issues/404)) ([70a360b](https://github.com/openvinotoolkit/physicalai/commit/70a360b15c749a64b8460cdbd3157a2b8726f925))
* **mujoco:** show a target ghost of every robot in the viewer ([#438](https://github.com/openvinotoolkit/physicalai/issues/438)) ([6d3c5fb](https://github.com/openvinotoolkit/physicalai/commit/6d3c5fb75b9db4cd5f51fb67de610f531bc667f1))
* **mujoco:** simulate any MuJoCo Menagerie robot with MuJoCoRobot ([#337](https://github.com/openvinotoolkit/physicalai/issues/337)) ([53af2a0](https://github.com/openvinotoolkit/physicalai/commit/53af2a0d5ab81c9a816311c70d0cee4f3ad5c84d))
* **mujoco:** simulate legged robots, twins/bimanual and dataset arms with cameras and replay ([#353](https://github.com/openvinotoolkit/physicalai/issues/353)) ([7961daa](https://github.com/openvinotoolkit/physicalai/commit/7961daa1f04533c13c949e18b301c09b46ba0d0f))
* **mujoco:** start Studio's viewer dark and close on the bucket_sort table ([#415](https://github.com/openvinotoolkit/physicalai/issues/415)) ([3c92c1f](https://github.com/openvinotoolkit/physicalai/commit/3c92c1f18527afc7feb019bdd255cc64d27c729b))
* **rebot-b601:** add feedforward, speed limits, safe start-up and park ([#433](https://github.com/openvinotoolkit/physicalai/issues/433)) ([75f24e4](https://github.com/openvinotoolkit/physicalai/commit/75f24e4adc4215b74354959ce9f41483bfc2135a))
* **runtime:** add system stats to the Rerun dashboard ([#402](https://github.com/openvinotoolkit/physicalai/issues/402)) ([ec92b29](https://github.com/openvinotoolkit/physicalai/commit/ec92b291ccd7038c96f971a1698f274b032866f2))
* skip the return procedure if robot is already at home ([#429](https://github.com/openvinotoolkit/physicalai/issues/429)) ([448b109](https://github.com/openvinotoolkit/physicalai/commit/448b109868c4937fc48d1d55a4fa46e5142e52dc))
* **so101:** allow setting units for so101 arm ([#425](https://github.com/openvinotoolkit/physicalai/issues/425)) ([e66b4b3](https://github.com/openvinotoolkit/physicalai/commit/e66b4b3c6ff0f2e17793c594e83bd46376acb26b))
* **XR0:** Pre-Post Processing Upstream Aligment ([#387](https://github.com/openvinotoolkit/physicalai/issues/387)) ([b4cc2cf](https://github.com/openvinotoolkit/physicalai/commit/b4cc2cf569c24f92424001dde7aca4081096ebd1))


### 🐛 Bug Fixes

* **capture:** keep IP camera streams fresh under load ([#409](https://github.com/openvinotoolkit/physicalai/issues/409)) ([b89955f](https://github.com/openvinotoolkit/physicalai/commit/b89955fa8feb31c8a56f6fe354524312ec80fd82))
* **deps:** update dependency msgpack to v1.2.3 [security] ([#414](https://github.com/openvinotoolkit/physicalai/issues/414)) ([7efb9ef](https://github.com/openvinotoolkit/physicalai/commit/7efb9ef4281e3158dceb57c1bdf5dac7a3544c8e))
* **inference:** feed cameras to the policy in training order ([#411](https://github.com/openvinotoolkit/physicalai/issues/411)) ([3d81990](https://github.com/openvinotoolkit/physicalai/commit/3d81990c153e06cd363e9933700730330f4063e5))
* **lerobot:** improve lerobot calibration error handling ([#426](https://github.com/openvinotoolkit/physicalai/issues/426)) ([eaa2452](https://github.com/openvinotoolkit/physicalai/commit/eaa245231cc1308bd44be3552f12335716cc072c))
* **lerobot:** restore typed configs in robot workers ([#434](https://github.com/openvinotoolkit/physicalai/issues/434)) ([1996cf7](https://github.com/openvinotoolkit/physicalai/commit/1996cf76a85346ffe4c00a3b29a556066e64014f))
* **lerobot:** support lerobot 0.7 and pin it in CI ([#445](https://github.com/openvinotoolkit/physicalai/issues/445)) ([fb320bb](https://github.com/openvinotoolkit/physicalai/commit/fb320bb9f4b8b88214d9bf281be1f769058b7c56))
* **mujoco-plugin:** write the README for a PyPI install ([#389](https://github.com/openvinotoolkit/physicalai/issues/389)) ([a3b1359](https://github.com/openvinotoolkit/physicalai/commit/a3b1359be93a180d2b3e5696afe93069339a9034))
* **mujoco:** require physicalai-studio-plugin 0.5.0 ([#423](https://github.com/openvinotoolkit/physicalai/issues/423)) ([ca89a35](https://github.com/openvinotoolkit/physicalai/commit/ca89a35bcf4a2da824749d9e24f6e8bd190c06e1))
* **mujoco:** show camera previews in the viewer on first start ([#399](https://github.com/openvinotoolkit/physicalai/issues/399)) ([e93eb9c](https://github.com/openvinotoolkit/physicalai/commit/e93eb9c575c01672873540098c4fa3320e092577))
* **pi05:** draw the flow-matching start noise in the preprocessor ([#442](https://github.com/openvinotoolkit/physicalai/issues/442)) ([390bab8](https://github.com/openvinotoolkit/physicalai/commit/390bab88a2def4d15d9e4ecb37f4af7de99ce725))
* **rerun:** allow setting rerun spawn port ([#408](https://github.com/openvinotoolkit/physicalai/issues/408)) ([71b8e13](https://github.com/openvinotoolkit/physicalai/commit/71b8e13f0ad3b35791a6d7167413f825a4863408))
* RTC peroidic replay ([#410](https://github.com/openvinotoolkit/physicalai/issues/410)) ([9e14f58](https://github.com/openvinotoolkit/physicalai/commit/9e14f58218fb1adadd0ff25fdfe6b00726ba59a1))
* **runtime:** give robot reads, sends and each camera their own failure limit ([#366](https://github.com/openvinotoolkit/physicalai/issues/366)) ([7c0aab6](https://github.com/openvinotoolkit/physicalai/commit/7c0aab661c912d2a91fdfc0b2c2624fb2650c627))
* **runtime:** reset low pass filter state at the start of each run ([#363](https://github.com/openvinotoolkit/physicalai/issues/363)) ([49d5fd5](https://github.com/openvinotoolkit/physicalai/commit/49d5fd5d6594ee54787bee600a75725d43d62bc9))
* **so101:** retry a failed sync read before raising ([#446](https://github.com/openvinotoolkit/physicalai/issues/446)) ([42f641f](https://github.com/openvinotoolkit/physicalai/commit/42f641f24fa1ca5588957f7c36a73a4baec9fbc7))
* **transport:** retry a subscriber's owner connection every 100-500 ms ([#357](https://github.com/openvinotoolkit/physicalai/issues/357)) ([51f28b1](https://github.com/openvinotoolkit/physicalai/commit/51f28b1ce476199c13f8b8a41da94daf5e0ad297))


### ♻️ Code Refactoring

* **config:** remove deprecated configuration shims ([#244](https://github.com/openvinotoolkit/physicalai/issues/244)) ([9133822](https://github.com/openvinotoolkit/physicalai/commit/91338224c67f0d17f166eb062e3ac9a6762db784))
* **skills:** separate Runtime using and contributing skills ([#356](https://github.com/openvinotoolkit/physicalai/issues/356)) ([c9f117a](https://github.com/openvinotoolkit/physicalai/commit/c9f117a9ba9b63712bb0692d7fa41867ac5f478e))


### 📚 Documentation

* add a tutorial that runs a policy in the MuJoCo simulation ([#380](https://github.com/openvinotoolkit/physicalai/issues/380)) ([7308fcc](https://github.com/openvinotoolkit/physicalai/commit/7308fcc45ebd624110d0c3a50fce4a06cf87dae8))
* clarify remote inference usage ([#406](https://github.com/openvinotoolkit/physicalai/issues/406)) ([ba558eb](https://github.com/openvinotoolkit/physicalai/commit/ba558ebbe1f8cf9b108a7ee1cf237c3e0d92b5cc))
* **tutorials:** install the simulation notebook's packages from PyPI ([#407](https://github.com/openvinotoolkit/physicalai/issues/407)) ([5ff1ae7](https://github.com/openvinotoolkit/physicalai/commit/5ff1ae75c746646512baa0da08131bf29885dcbc))


### ✅ Tests

* **fuzz:** add harnesses for remote inference protocol and shared codec ([#413](https://github.com/openvinotoolkit/physicalai/issues/413)) ([3c34e37](https://github.com/openvinotoolkit/physicalai/commit/3c34e3769f51b265d9d476cae57baa4f69431f20))
* **mujoco:** retry shared-owner port collisions ([#431](https://github.com/openvinotoolkit/physicalai/issues/431)) ([ee381b7](https://github.com/openvinotoolkit/physicalai/commit/ee381b7b7643d173e9b6b74e8702fa6e800b2943))
* **notebooks:** Add inference check for run_policy_in_simulation notebook ([#412](https://github.com/openvinotoolkit/physicalai/issues/412)) ([2e7fa97](https://github.com/openvinotoolkit/physicalai/commit/2e7fa97062d8d8ad07d52a37cec99e5651a65721))
* **transport:** give the discovery tests a 2 s window ([#361](https://github.com/openvinotoolkit/physicalai/issues/361)) ([5c1ffdc](https://github.com/openvinotoolkit/physicalai/commit/5c1ffdcf3dac45d59ef79f5db965d58e84596f86))


### 🔧 Chores

* deprecate `RobotAdapterOptions` ([#374](https://github.com/openvinotoolkit/physicalai/issues/374)) ([0ca5b8e](https://github.com/openvinotoolkit/physicalai/commit/0ca5b8e06c132aa2c83aa7a92bc6dfb79a7b231f))
* **deps:** lock file maintenance ([#364](https://github.com/openvinotoolkit/physicalai/issues/364)) ([7af1d77](https://github.com/openvinotoolkit/physicalai/commit/7af1d77e5395d6fde7918cf80380d91bcf12335e))
* **deps:** lock file maintenance ([#375](https://github.com/openvinotoolkit/physicalai/issues/375)) ([906e3a6](https://github.com/openvinotoolkit/physicalai/commit/906e3a669bf207a74781ba297f9ef9399870f788))
* **deps:** lock file maintenance ([#428](https://github.com/openvinotoolkit/physicalai/issues/428)) ([c45cf71](https://github.com/openvinotoolkit/physicalai/commit/c45cf71f0ff5ac0d7762c2a5b9e198fedc896355))
* **deps:** update github actions ([#371](https://github.com/openvinotoolkit/physicalai/issues/371)) ([747aa97](https://github.com/openvinotoolkit/physicalai/commit/747aa977077998a020833d00f985ca153249cf69))
* **deps:** update github actions ([#424](https://github.com/openvinotoolkit/physicalai/issues/424)) ([ae50523](https://github.com/openvinotoolkit/physicalai/commit/ae505237515ae683a6607aae9c2a42f89d0481d1))
* **main:** release physicalai-mujoco-plugin 0.4.0 ([#342](https://github.com/openvinotoolkit/physicalai/issues/342)) ([493889f](https://github.com/openvinotoolkit/physicalai/commit/493889f21e1e24459896a3a8a5749f6684d19395))
* **main:** release physicalai-mujoco-plugin 0.5.0 ([#384](https://github.com/openvinotoolkit/physicalai/issues/384)) ([c97f859](https://github.com/openvinotoolkit/physicalai/commit/c97f859183d378eef9160167bf8239657cb825e1))
* **main:** release physicalai-rebot-b601-plugin 0.9.0 ([#354](https://github.com/openvinotoolkit/physicalai/issues/354)) ([bc28980](https://github.com/openvinotoolkit/physicalai/commit/bc289800603d5026b49129ec4932ca1fc9a8a8c3))
* **main:** release physicalai-so101-plugin 0.2.0 ([#377](https://github.com/openvinotoolkit/physicalai/issues/377)) ([02b0d72](https://github.com/openvinotoolkit/physicalai/commit/02b0d72e37e293fdd7f06254637f3f90e4598a45))
* **main:** release physicalai-so101-plugin 0.3.0 ([#382](https://github.com/openvinotoolkit/physicalai/issues/382)) ([4cfbafc](https://github.com/openvinotoolkit/physicalai/commit/4cfbafcc11b2ddd9ad19e1aefa960539ff91eddc))
* **main:** release physicalai-stararm-plugin 0.5.0 ([#355](https://github.com/openvinotoolkit/physicalai/issues/355)) ([78c400b](https://github.com/openvinotoolkit/physicalai/commit/78c400bec745b55e942ab7b4a1921d65d7f14c77))
* **main:** release physicalai-studio-plugin 0.4.0 ([#370](https://github.com/openvinotoolkit/physicalai/issues/370)) ([f69bdaa](https://github.com/openvinotoolkit/physicalai/commit/f69bdaa436a3fc11efb4fc42afb317f0a8e792fa))
* **main:** release physicalai-studio-plugin 0.5.0 ([#385](https://github.com/openvinotoolkit/physicalai/issues/385)) ([9d591e7](https://github.com/openvinotoolkit/physicalai/commit/9d591e719eb0db9aba93ddc141025a83169e8581))
* **main:** release physicalai-trossen-plugin 0.2.0 ([#376](https://github.com/openvinotoolkit/physicalai/issues/376)) ([6b185a6](https://github.com/openvinotoolkit/physicalai/commit/6b185a6eac38dde630358663e4a63cb0ad193c6f))

## [0.3.0](https://github.com/openvinotoolkit/physicalai/compare/v0.2.0...v0.3.0) (2026-10-07)


### ✨ Features

* add return to the initial robot position ([#297](https://github.com/openvinotoolkit/physicalai/issues/297)) ([10f7859](https://github.com/openvinotoolkit/physicalai/commit/10f7859ea5522341aa6c994464cfc99a51091c18))
* **inference:** support per-joint scales in joint frame processors ([#293](https://github.com/openvinotoolkit/physicalai/issues/293)) ([0ad4548](https://github.com/openvinotoolkit/physicalai/commit/0ad4548e1455a9b6a79aa870ae2529f411739433))
* **mujoco:** add conveyor_sort scene with IK autopilot and automatic Studio episodes ([#310](https://github.com/openvinotoolkit/physicalai/issues/310)) ([16b28e8](https://github.com/openvinotoolkit/physicalai/commit/16b28e82849c44e93343549e5adf8b6128b9a4ec))
* **mujoco:** add SO-101 MuJoCo simulation plugin ([#296](https://github.com/openvinotoolkit/physicalai/issues/296)) ([99ae66a](https://github.com/openvinotoolkit/physicalai/commit/99ae66a8d775fb93b794fcbed618775c65eded00))
* **rebot-b601,stararm:** add zero-pose calibration for B601-RS and Star Arm leaders ([#325](https://github.com/openvinotoolkit/physicalai/issues/325)) ([ab00dc7](https://github.com/openvinotoolkit/physicalai/commit/ab00dc71f64470940f67daadc0acd03ab0f8fd33))
* **rebot-b601:** add B601-RS follower to the Studio catalog ([#319](https://github.com/openvinotoolkit/physicalai/issues/319)) ([216c65f](https://github.com/openvinotoolkit/physicalai/commit/216c65ffd9f6cd53892dcfeb799d1fde629e7e7c))
* **rebot-b601:** expose B601-RS motion settings and 3D preview in Studio ([#324](https://github.com/openvinotoolkit/physicalai/issues/324)) ([818eaf4](https://github.com/openvinotoolkit/physicalai/commit/818eaf4224d43dda2d0c02b2af264a662f806d85))
* **studio-plugin:** add RobotZeroCalibration for guided zero-pose calibration ([#323](https://github.com/openvinotoolkit/physicalai/issues/323)) ([d58921b](https://github.com/openvinotoolkit/physicalai/commit/d58921b83a74172752b188449b2ab33e3f8cd603))


### 🐛 Bug Fixes

* **capture:** keep UVC identity dict values as strings ([#317](https://github.com/openvinotoolkit/physicalai/issues/317)) ([6a24c1a](https://github.com/openvinotoolkit/physicalai/commit/6a24c1af6855c660db01226d72639963c817f943))
* **capture:** reuse a single RealSense context in discover_realsense ([#334](https://github.com/openvinotoolkit/physicalai/issues/334)) ([13dc5dc](https://github.com/openvinotoolkit/physicalai/commit/13dc5dc923db69d35ab09c2f099b738dd63749fa))
* change hardware_id to device_id in Realsense capture example ([#341](https://github.com/openvinotoolkit/physicalai/issues/341)) ([e6a4579](https://github.com/openvinotoolkit/physicalai/commit/e6a4579f71980351ff1b18139c764dc71b5dd9e4))
* **inference:** avoid float32 overflow in StatsNormalizer ([#327](https://github.com/openvinotoolkit/physicalai/issues/327)) ([dbbc045](https://github.com/openvinotoolkit/physicalai/commit/dbbc0459a908b59e20b529920e80175e1ebeba24))
* **inference:** default OpenVINO to f32 precision on ARM CPU ([#308](https://github.com/openvinotoolkit/physicalai/issues/308)) ([a4d6503](https://github.com/openvinotoolkit/physicalai/commit/a4d650309db6393d1d3f1c1fdcccf1b3254f4248))
* **inference:** support explicit image layouts with backward compatibility ([#285](https://github.com/openvinotoolkit/physicalai/issues/285)) ([92f2462](https://github.com/openvinotoolkit/physicalai/commit/92f246255ee64004613ecb8471950f273819d2b7))
* **rebot-b601:** add max_relative_target and Seeed gripper torque limits to B601-RS ([#322](https://github.com/openvinotoolkit/physicalai/issues/322)) ([9b69d6f](https://github.com/openvinotoolkit/physicalai/commit/9b69d6f23bfce6e3f1cf687a2108389b0e33e471))
* **rebot-b601:** hold pose correctly and expose MIT gains on the RS driver ([#300](https://github.com/openvinotoolkit/physicalai/issues/300)) ([cba5932](https://github.com/openvinotoolkit/physicalai/commit/cba59327df509cf492e02dae11b049eaf5ded54c))
* **runtime:** discard stale inference after watchdog reset and warmup timeout ([#320](https://github.com/openvinotoolkit/physicalai/issues/320)) ([cc84bd7](https://github.com/openvinotoolkit/physicalai/commit/cc84bd7363bff0a8ee3c3e6e4b454878478fef1f))


### ♻️ Code Refactoring

* **mujoco:** rename the plugin to physicalai-mujoco-plugin ([#336](https://github.com/openvinotoolkit/physicalai/issues/336)) ([efb9f11](https://github.com/openvinotoolkit/physicalai/commit/efb9f11c6afbf10da4e2f77da29b7917f94d1c35))
* **mujoco:** use MuJoCo Menagerie's SO-101 and attach it to robot-free scenes ([#312](https://github.com/openvinotoolkit/physicalai/issues/312)) ([9b39d9d](https://github.com/openvinotoolkit/physicalai/commit/9b39d9dafba5f47c7a5bb7d43b2451916bb2109e))
* organize layout utils ([#291](https://github.com/openvinotoolkit/physicalai/issues/291)) ([9ada068](https://github.com/openvinotoolkit/physicalai/commit/9ada0689501b575f2de56016b7cd5c364a225ef6))
* read Star Arm 102 leader with one sync command ([#321](https://github.com/openvinotoolkit/physicalai/issues/321)) ([111e648](https://github.com/openvinotoolkit/physicalai/commit/111e648d98343bf399f35e969aa20c27edaa9fc8))
* revert fp64 in normalizer ([#344](https://github.com/openvinotoolkit/physicalai/issues/344)) ([b1d4f55](https://github.com/openvinotoolkit/physicalai/commit/b1d4f55511de01b81c1670bb63d44e36ca8b0616))


### 📚 Documentation

* list robot plugins in README Robot API section ([#309](https://github.com/openvinotoolkit/physicalai/issues/309)) ([af6f5bb](https://github.com/openvinotoolkit/physicalai/commit/af6f5bb8e0a41debe564c2269a1948efc3012e93))
* **security:** update security model and copilot instruction ([#316](https://github.com/openvinotoolkit/physicalai/issues/316)) ([8838044](https://github.com/openvinotoolkit/physicalai/commit/8838044c672ef23616c2a17d166f6a97561850c7))
* update stale references ([#289](https://github.com/openvinotoolkit/physicalai/issues/289)) ([fab1c2f](https://github.com/openvinotoolkit/physicalai/commit/fab1c2f20ab98f31feb47c992fe9ffdda87ade7a))


### ✅ Tests

* **fuzz:** improve corpus replay and deterministic harness coverage ([#314](https://github.com/openvinotoolkit/physicalai/issues/314)) ([fb8f81e](https://github.com/openvinotoolkit/physicalai/commit/fb8f81e5bf8bc1b6c265c43b3aad5c3ca2ed4a33))
* **plugins:** patch only the mocked sdk in rebot and stararm fixtures ([#345](https://github.com/openvinotoolkit/physicalai/issues/345)) ([01edbf4](https://github.com/openvinotoolkit/physicalai/commit/01edbf4eeb640634d96f0c11c1516677a4a9001b))
* **robot:** stop swapping sys.modules in SO101 config fixture ([#335](https://github.com/openvinotoolkit/physicalai/issues/335)) ([467ca55](https://github.com/openvinotoolkit/physicalai/commit/467ca55fe1891bb6babba55f0df6e536ddc602b3))


### 🔧 Chores

* add transport-codec fuzzing, fix some bugs it found ([#330](https://github.com/openvinotoolkit/physicalai/issues/330)) ([5749afb](https://github.com/openvinotoolkit/physicalai/commit/5749afb12df15c576d4fbaec4c5a5a133be446a7))
* **deps:** lock file maintenance ([#298](https://github.com/openvinotoolkit/physicalai/issues/298)) ([3b95a45](https://github.com/openvinotoolkit/physicalai/commit/3b95a4527b2d5b816a9dfa89c1319282dd26234d))
* **deps:** lock file maintenance ([#329](https://github.com/openvinotoolkit/physicalai/issues/329)) ([66e9aa1](https://github.com/openvinotoolkit/physicalai/commit/66e9aa17f50b249ee63e37be83c397790df55b43))
* **deps:** update github actions ([#315](https://github.com/openvinotoolkit/physicalai/issues/315)) ([843a800](https://github.com/openvinotoolkit/physicalai/commit/843a80069a1b97a12530f10e1e7fa9958c0ba22b))
* **main:** release physicalai-rebot-b601-plugin 0.8.0 ([#318](https://github.com/openvinotoolkit/physicalai/issues/318)) ([5edabca](https://github.com/openvinotoolkit/physicalai/commit/5edabca5cfd4e910caac5e28a1210e93cb888573))
* **main:** release physicalai-stararm-plugin 0.4.0 ([#326](https://github.com/openvinotoolkit/physicalai/issues/326)) ([e991e36](https://github.com/openvinotoolkit/physicalai/commit/e991e36da7ae97159e0beb083d9f004ab2b9ecb0))
* **main:** release physicalai-stararm-plugin 0.4.0 ([#340](https://github.com/openvinotoolkit/physicalai/issues/340)) ([1a95602](https://github.com/openvinotoolkit/physicalai/commit/1a95602b956e9d0da52b5168ba7bdd430a673523))
* **main:** release physicalai-studio-plugin 0.3.0 ([#333](https://github.com/openvinotoolkit/physicalai/issues/333)) ([3d91b4b](https://github.com/openvinotoolkit/physicalai/commit/3d91b4b0fe3c9c86bb88da5619c1ba6a8ab07300))


### ⏪ Reverts

* "chore(main): release physicalai-stararm-plugin 0.4.0" ([#339](https://github.com/openvinotoolkit/physicalai/issues/339)) ([abaebe8](https://github.com/openvinotoolkit/physicalai/commit/abaebe8e9a3c016fd5e9fdd40263c37a1259c859))

## [0.2.0](https://github.com/openvinotoolkit/physicalai/compare/v0.1.1...v0.2.0) (2026-09-21)


### ✨ Features

* add `physicalai-lerobot-plugin` ([#265](https://github.com/openvinotoolkit/physicalai/issues/265)) ([4ec496b](https://github.com/openvinotoolkit/physicalai/commit/4ec496b6067c101b8ac50beca65a25a89b6c4a9a))
* add agent skills foundation for runtime workflows ([#181](https://github.com/openvinotoolkit/physicalai/issues/181)) ([896c358](https://github.com/openvinotoolkit/physicalai/commit/896c358eda1e1b819e8ed36f1a4db4ec92868a36))
* add first party robot plugins ([#263](https://github.com/openvinotoolkit/physicalai/issues/263)) ([41e3ecf](https://github.com/openvinotoolkit/physicalai/commit/41e3ecf5e8d7a1c91d14234fceb0d040e2c7e07b))
* add from_config() and usage example ([#156](https://github.com/openvinotoolkit/physicalai/issues/156)) ([f479e9e](https://github.com/openvinotoolkit/physicalai/commit/f479e9eda6df39bdedd6c4606d8344de39c873f2))
* add IP camera support ([#230](https://github.com/openvinotoolkit/physicalai/issues/230)) ([9a56188](https://github.com/openvinotoolkit/physicalai/commit/9a56188c23cd51c0a24c756db3ac5de2e2538783))
* add policy source reset ([#237](https://github.com/openvinotoolkit/physicalai/issues/237)) ([64c48bb](https://github.com/openvinotoolkit/physicalai/commit/64c48bb3fb52ba367567c3889aa0516ecab5f857))
* add runtime.stop() ([#226](https://github.com/openvinotoolkit/physicalai/issues/226)) ([cb934cd](https://github.com/openvinotoolkit/physicalai/commit/cb934cd2e3b2c47236e8839444cdbb71cf7a7e83))
* **capture:** export config and cut over SharedCamera transport ([#205](https://github.com/openvinotoolkit/physicalai/issues/205)) ([04c41ef](https://github.com/openvinotoolkit/physicalai/commit/04c41ef46082dc008a456cf2025c35bf188e55ca))
* **ci:** add `release-please` ([#170](https://github.com/openvinotoolkit/physicalai/issues/170)) ([9937915](https://github.com/openvinotoolkit/physicalai/commit/993791553e4e5db999c5161daa12b4fd8e23b5fc))
* **ci:** add fuzzing ([#210](https://github.com/openvinotoolkit/physicalai/issues/210)) ([fde3e86](https://github.com/openvinotoolkit/physicalai/commit/fde3e86b4ea868d5e2659afb3cfc8d7b5dd989cf))
* **config:** add core component config engine ([#202](https://github.com/openvinotoolkit/physicalai/issues/202)) ([df559c2](https://github.com/openvinotoolkit/physicalai/commit/df559c2338b2bb108dec063a3ff720f88c9db824))
* **config:** unify Config API and absorb Studio config module ([#212](https://github.com/openvinotoolkit/physicalai/issues/212)) ([823f8bc](https://github.com/openvinotoolkit/physicalai/commit/823f8bcad0e402267d890e81316b71a8f61b689f))
* **config:** use jsonargparse as construction engine ([#227](https://github.com/openvinotoolkit/physicalai/issues/227)) ([6d8add9](https://github.com/openvinotoolkit/physicalai/commit/6d8add9a19a83a2159a65d2fe67363fabdd7be10))
* generic robot runtime ([#179](https://github.com/openvinotoolkit/physicalai/issues/179)) ([0a3e3ac](https://github.com/openvinotoolkit/physicalai/commit/0a3e3ac89b5831e81710f076624513d28ed83911))
* generic runtime - follow up ([#187](https://github.com/openvinotoolkit/physicalai/issues/187)) ([720adda](https://github.com/openvinotoolkit/physicalai/commit/720adda6c6ae5c2eb190060f5ad0e95c75d3852b))
* **inference:** add ov_smoke integration test suite ([#207](https://github.com/openvinotoolkit/physicalai/issues/207)) ([5b0b6ea](https://github.com/openvinotoolkit/physicalai/commit/5b0b6ea9d15eef7bc3765a9bbddbb76688156151))
* **inference:** add RLDX-1 OpenVINO preprocessing pipeline and VTC window callback ([#257](https://github.com/openvinotoolkit/physicalai/issues/257)) ([e68aa45](https://github.com/openvinotoolkit/physicalai/commit/e68aa45740ecc72ec880498dece98bbb9a455529))
* integrate studio plugin package ([#262](https://github.com/openvinotoolkit/physicalai/issues/262)) ([d31aa33](https://github.com/openvinotoolkit/physicalai/commit/d31aa33afc50bef3be0dbb53df834db01c1fc23b))
* load InferenceModel from hf hub ([#169](https://github.com/openvinotoolkit/physicalai/issues/169)) ([bcc6212](https://github.com/openvinotoolkit/physicalai/commit/bcc62120fffb009cf7ef5923d870c3e27a500df4))
* MolmoAct2 processors ([#234](https://github.com/openvinotoolkit/physicalai/issues/234)) ([15945cc](https://github.com/openvinotoolkit/physicalai/commit/15945cca350350e47c3a71868c02bb5e44a2e40a))
* Replace camera fingerprint string by dictionary with multiple identity ([#242](https://github.com/openvinotoolkit/physicalai/issues/242)) ([036edc2](https://github.com/openvinotoolkit/physicalai/commit/036edc2cd5ead102115a8fc4144ee8f04849fe90))
* robot serve CLI command ([#199](https://github.com/openvinotoolkit/physicalai/issues/199)) ([d4af359](https://github.com/openvinotoolkit/physicalai/commit/d4af359eb63cfac258f44564eb44aae6f5333fbd))
* robot transport via zenoh ([#189](https://github.com/openvinotoolkit/physicalai/issues/189)) ([d88ac1a](https://github.com/openvinotoolkit/physicalai/commit/d88ac1a2c371e547398a557a654f8f9e12628cc1))
* **robot:** export config and cut over SharedRobot transport ([#204](https://github.com/openvinotoolkit/physicalai/issues/204)) ([c8d38d7](https://github.com/openvinotoolkit/physicalai/commit/c8d38d7f6e9e71e97f9a1408fe101dd842908ebb))
* **runtime:** wire component config through RobotRuntime and CLI ([#206](https://github.com/openvinotoolkit/physicalai/issues/206)) ([f2fc7eb](https://github.com/openvinotoolkit/physicalai/commit/f2fc7eb23b00d4d389ce4e09cfe3e26491addd66))
* targeted code quality dirs ([#236](https://github.com/openvinotoolkit/physicalai/issues/236)) ([c488c52](https://github.com/openvinotoolkit/physicalai/commit/c488c524cbb400b4838dc53c0c422c5320f42ea0))
* Upgrade pyrealsense2 ([#246](https://github.com/openvinotoolkit/physicalai/issues/246)) ([9eaf436](https://github.com/openvinotoolkit/physicalai/commit/9eaf436c5fe2a62c154035cc67afdf689cf0ac2f))
* XR0 pre-post processing ([#256](https://github.com/openvinotoolkit/physicalai/issues/256)) ([f579176](https://github.com/openvinotoolkit/physicalai/commit/f5791761183b1f577e95bad49cd76d31d49d8154))


### 🐛 Bug Fixes

* add image_key_reorder_map and num_cameras to ResizeSmolVLA ([#231](https://github.com/openvinotoolkit/physicalai/issues/231)) ([4229fc0](https://github.com/openvinotoolkit/physicalai/commit/4229fc0d27546a53369979c2605aa131df4464ff))
* add reorder parameters to SmolVLA preprocessing ([#233](https://github.com/openvinotoolkit/physicalai/issues/233)) ([2528309](https://github.com/openvinotoolkit/physicalai/commit/2528309e55ab6a5f7f71c6dc23b8baae21f80108))
* align input type / layouts support across resize preprocessing nodes ([#162](https://github.com/openvinotoolkit/physicalai/issues/162)) ([f3ea7e6](https://github.com/openvinotoolkit/physicalai/commit/f3ea7e607587e65f1b4499c9827fc85f09e901b5))
* allow HuggingFace Hub snapshot symlinks ([#194](https://github.com/openvinotoolkit/physicalai/issues/194)) ([08fcd96](https://github.com/openvinotoolkit/physicalai/commit/08fcd96389fa9e326946df6affc5c19c4c731633))
* **ci:** exclude Lob detector from secret scan workflow ([#232](https://github.com/openvinotoolkit/physicalai/issues/232)) ([acfaf75](https://github.com/openvinotoolkit/physicalai/commit/acfaf75cc8b207bda1f5189c1660725e97bdb4f1))
* **config:** honor strict=False in Config.from_dict ([#253](https://github.com/openvinotoolkit/physicalai/issues/253)) ([8e40217](https://github.com/openvinotoolkit/physicalai/commit/8e4021703ef43387a835c6647b993cecc069ca85))
* **deps:** update dependency transformers to &gt;=5.5.0,&lt;5.6.0 [security] ([#192](https://github.com/openvinotoolkit/physicalai/issues/192)) ([6decbf5](https://github.com/openvinotoolkit/physicalai/commit/6decbf5058ea11ac8de40af5ac606e3002c56c66))
* **deps:** update transformers to &gt;=5.15.1,&lt;5.16.0 ([#267](https://github.com/openvinotoolkit/physicalai/issues/267)) ([8ae29a7](https://github.com/openvinotoolkit/physicalai/commit/8ae29a7477c9d31e97382a00971afcb639271373))
* dotted paths with an empty segment ([#223](https://github.com/openvinotoolkit/physicalai/issues/223)) ([e19a2e5](https://github.com/openvinotoolkit/physicalai/commit/e19a2e522dbe89e6319fa8de5a6896544badac18))
* enforce ValueError contract on invalid inputs; fix channels-last detection and pixel clamping in resize preprocessors ([#217](https://github.com/openvinotoolkit/physicalai/issues/217)) ([3683176](https://github.com/openvinotoolkit/physicalai/commit/3683176a049e00a3ed3874b1c6e8ed78dbabe1b1))
* harden artifact path containment and input key collision detection ([#215](https://github.com/openvinotoolkit/physicalai/issues/215)) ([d691348](https://github.com/openvinotoolkit/physicalai/commit/d6913485d9b576d231ed0b9ffb97bfac6b4d0c50))
* incorrect InferenceModel inputs with one camera setup ([#167](https://github.com/openvinotoolkit/physicalai/issues/167)) ([5848691](https://github.com/openvinotoolkit/physicalai/commit/58486917bddec243a79446d7332ca0ff7063afe1))
* **inference:** load callbacks from policy manifests ([#273](https://github.com/openvinotoolkit/physicalai/issues/273)) ([c5f6b71](https://github.com/openvinotoolkit/physicalai/commit/c5f6b71054d12776873de8ce7f8f0b309214b193))
* **inference:** support concrete InferenceFeature jsonargparse parsing ([#243](https://github.com/openvinotoolkit/physicalai/issues/243)) ([5215b84](https://github.com/openvinotoolkit/physicalai/commit/5215b843fa6440b129688d331f3386342a3847a4))
* physicalai studio plugin distribution ([#270](https://github.com/openvinotoolkit/physicalai/issues/270)) ([9455de6](https://github.com/openvinotoolkit/physicalai/commit/9455de69a3606af6038f65604bc8970778672a5b))
* reject non-finite stats in StatsNormalizer to prevent silent output corruption ([#216](https://github.com/openvinotoolkit/physicalai/issues/216)) ([61debd3](https://github.com/openvinotoolkit/physicalai/commit/61debd356aaffcbddc3c04e2848e9a2166c5c272))
* release workflow ([#271](https://github.com/openvinotoolkit/physicalai/issues/271)) ([c0750a3](https://github.com/openvinotoolkit/physicalai/commit/c0750a3b0f8edc5145ad9d95d6103fd444e315a3))
* restore canonical Apache 2.0 LICENSE text for GitHub recognition ([#219](https://github.com/openvinotoolkit/physicalai/issues/219)) ([ac537a7](https://github.com/openvinotoolkit/physicalai/commit/ac537a7930fbff7e259347c487ba94277418107f))
* **rldx1:** add runtime image resizing with stage-3 geometry controls ([#282](https://github.com/openvinotoolkit/physicalai/issues/282)) ([de49e1f](https://github.com/openvinotoolkit/physicalai/commit/de49e1fda4e38e0a5342b0a59a4cad11a1ee8de0))
* Small type fix ([#247](https://github.com/openvinotoolkit/physicalai/issues/247)) ([a7ee74d](https://github.com/openvinotoolkit/physicalai/commit/a7ee74d0a65bd8f27dc31d831210c7a905e92309))
* torch inference ([#185](https://github.com/openvinotoolkit/physicalai/issues/185)) ([9881601](https://github.com/openvinotoolkit/physicalai/commit/9881601325f724a0f00b1bf43f134d7f34fdef55))
* **trossen:** align WidowX state with recorded policies ([#259](https://github.com/openvinotoolkit/physicalai/issues/259)) ([a5e2750](https://github.com/openvinotoolkit/physicalai/commit/a5e275065f7a241a808b182bdcc31b62f6fc0a60))
* twin camera identity race ([#211](https://github.com/openvinotoolkit/physicalai/issues/211)) ([3e163cf](https://github.com/openvinotoolkit/physicalai/commit/3e163cfebc5f0fe6d97a6e792b4b0a55614d9a44))
* use correct Apache 2.0 license text ([#221](https://github.com/openvinotoolkit/physicalai/issues/221)) ([1be4325](https://github.com/openvinotoolkit/physicalai/commit/1be4325d6ccd8aeab7e6b80b1274b2e0e269747d))


### ♻️ Code Refactoring

* rename execution episode_id to incarnation ([#238](https://github.com/openvinotoolkit/physicalai/issues/238)) ([9be95d8](https://github.com/openvinotoolkit/physicalai/commit/9be95d88d5b9f8342f6952d8ec288fb108fa416e))
* rename skills to physicalai-runtime-* ([#183](https://github.com/openvinotoolkit/physicalai/issues/183)) ([90daa75](https://github.com/openvinotoolkit/physicalai/commit/90daa75b77045eea1b4bbd12c833aeccfd305d63))
* simplify RTC pipeline ([#255](https://github.com/openvinotoolkit/physicalai/issues/255)) ([89a6faf](https://github.com/openvinotoolkit/physicalai/commit/89a6faff37e2be91ae2f4c34746ec6dbeadb9f1d))
* speedup int8 resize ([#172](https://github.com/openvinotoolkit/physicalai/issues/172)) ([d3ccc7c](https://github.com/openvinotoolkit/physicalai/commit/d3ccc7cc7e7b65febb542b4e0f8417fdc9b41184))


### 📚 Documentation

* fix PyPI inference demo with hosted GIF ([#287](https://github.com/openvinotoolkit/physicalai/issues/287)) ([fafda32](https://github.com/openvinotoolkit/physicalai/commit/fafda32b3714560346293de2c338b57b189984c7))
* streamline issue templates ([#279](https://github.com/openvinotoolkit/physicalai/issues/279)) ([473d436](https://github.com/openvinotoolkit/physicalai/commit/473d4367bbac80ec816ea25806a7a6bf30f3ebf9))
* update banner image to include OpenVINO ([#154](https://github.com/openvinotoolkit/physicalai/issues/154)) ([b795346](https://github.com/openvinotoolkit/physicalai/commit/b795346a37f68539a6c8e130424589b2f20f0e7e))
* update RTC execution defaults and add update docstring ([#155](https://github.com/openvinotoolkit/physicalai/issues/155)) ([e3f2828](https://github.com/openvinotoolkit/physicalai/commit/e3f28285e9e2647c50baf17ee0b33614cbe29e7e))


### 🔧 Chores

* add security/trust model and suppress some SAST findings ([#254](https://github.com/openvinotoolkit/physicalai/issues/254)) ([5ada732](https://github.com/openvinotoolkit/physicalai/commit/5ada732cbc02e15345fb22b0e908165ae62932e7))
* bump lower bound for OpenVINO dependency ([#229](https://github.com/openvinotoolkit/physicalai/issues/229)) ([08c5596](https://github.com/openvinotoolkit/physicalai/commit/08c55968a16d4fb16a055f2f17bbebf397a15df8))
* bump OV version ([#283](https://github.com/openvinotoolkit/physicalai/issues/283)) ([cdb6a02](https://github.com/openvinotoolkit/physicalai/commit/cdb6a02c3f082c6dca8b453886a1c816f2828517))
* **ci:** add `dependency-review-action` config ([#163](https://github.com/openvinotoolkit/physicalai/issues/163)) ([d4a8655](https://github.com/openvinotoolkit/physicalai/commit/d4a8655f0446cf676d125bdf4d5f1c795e23f497))
* **ci:** add skills scanners in CI ([#190](https://github.com/openvinotoolkit/physicalai/issues/190)) ([a27d824](https://github.com/openvinotoolkit/physicalai/commit/a27d824ebc9cf6c267119d6d74b2b54ec927155d))
* **ci:** optimize check-paths patterns ([#252](https://github.com/openvinotoolkit/physicalai/issues/252)) ([d2085ce](https://github.com/openvinotoolkit/physicalai/commit/d2085ce98c3a41d4d60d59a0a8b2ec9a5482820c))
* clarify Copilot instructions apply to code review ([#225](https://github.com/openvinotoolkit/physicalai/issues/225)) ([f5017fb](https://github.com/openvinotoolkit/physicalai/commit/f5017fb47af7900e1303575b3a4bff64815c77c2))
* CLI runtime logging ([#209](https://github.com/openvinotoolkit/physicalai/issues/209)) ([da65bb9](https://github.com/openvinotoolkit/physicalai/commit/da65bb9ed894e44d8fe1309b547620aff6812e61))
* **deps:** bump tornado from 6.5.6 to 6.5.7 ([#165](https://github.com/openvinotoolkit/physicalai/issues/165)) ([ab028df](https://github.com/openvinotoolkit/physicalai/commit/ab028df86569204c9edcfac7bb56d6b8090f6434))
* **deps:** lock file maintenance ([#157](https://github.com/openvinotoolkit/physicalai/issues/157)) ([d59a4ba](https://github.com/openvinotoolkit/physicalai/commit/d59a4bad8176f24f685405a96514ed5de4c39230))
* **deps:** lock file maintenance ([#168](https://github.com/openvinotoolkit/physicalai/issues/168)) ([128036b](https://github.com/openvinotoolkit/physicalai/commit/128036b3bff10cde40daadf8c053caedaf087e10))
* **deps:** lock file maintenance ([#173](https://github.com/openvinotoolkit/physicalai/issues/173)) ([5383bcf](https://github.com/openvinotoolkit/physicalai/commit/5383bcf2c74fdce8c9749194534160fce0b9f978))
* **deps:** lock file maintenance ([#182](https://github.com/openvinotoolkit/physicalai/issues/182)) ([64ecaa5](https://github.com/openvinotoolkit/physicalai/commit/64ecaa58373d00c18672b79fc0ab14e56169544e))
* **deps:** lock file maintenance ([#188](https://github.com/openvinotoolkit/physicalai/issues/188)) ([045f8d9](https://github.com/openvinotoolkit/physicalai/commit/045f8d9b3a17439fb867ebf54dd4c9f85f7d342d))
* **deps:** lock file maintenance ([#198](https://github.com/openvinotoolkit/physicalai/issues/198)) ([ea863da](https://github.com/openvinotoolkit/physicalai/commit/ea863da72044cba20e7190cebe6c5a2096463435))
* **deps:** lock file maintenance ([#201](https://github.com/openvinotoolkit/physicalai/issues/201)) ([0db8782](https://github.com/openvinotoolkit/physicalai/commit/0db8782641edd7dfc53a6c26083f405d428a4c95))
* **deps:** lock file maintenance ([#214](https://github.com/openvinotoolkit/physicalai/issues/214)) ([41c6346](https://github.com/openvinotoolkit/physicalai/commit/41c6346b3774d7e656b6e6c9e054ec3a7d20c009))
* **deps:** lock file maintenance ([#228](https://github.com/openvinotoolkit/physicalai/issues/228)) ([30f103f](https://github.com/openvinotoolkit/physicalai/commit/30f103f44f8e2226656044b79185e89f4663b281))
* **deps:** lock file maintenance ([#240](https://github.com/openvinotoolkit/physicalai/issues/240)) ([43a8754](https://github.com/openvinotoolkit/physicalai/commit/43a8754a44c7a62c4135e9c1c1a0addf2552bfaa))
* **deps:** lock file maintenance ([#258](https://github.com/openvinotoolkit/physicalai/issues/258)) ([227f7ad](https://github.com/openvinotoolkit/physicalai/commit/227f7ad527b7008d8112981e26ecdf198bbe9d1f))
* **deps:** lock file maintenance ([#284](https://github.com/openvinotoolkit/physicalai/issues/284)) ([2fafa82](https://github.com/openvinotoolkit/physicalai/commit/2fafa820bb81798da92c9ed84f23d8542bc2f3c0))
* **deps:** update github actions ([#161](https://github.com/openvinotoolkit/physicalai/issues/161)) ([b671f52](https://github.com/openvinotoolkit/physicalai/commit/b671f52f4c39b612916008f1cc9f66ae66dae763))
* **deps:** update github actions ([#178](https://github.com/openvinotoolkit/physicalai/issues/178)) ([918fd14](https://github.com/openvinotoolkit/physicalai/commit/918fd14a7ebd15261810003f7b155e42f9efb11b))
* **deps:** update github actions ([#195](https://github.com/openvinotoolkit/physicalai/issues/195)) ([b6821f2](https://github.com/openvinotoolkit/physicalai/commit/b6821f2d4e9add5c380d757379339879b0b47f20))
* **deps:** update github actions ([#213](https://github.com/openvinotoolkit/physicalai/issues/213)) ([c71a581](https://github.com/openvinotoolkit/physicalai/commit/c71a581d91fa3332cbb564a3a8687bbd2c41c91e))
* **deps:** update github actions ([#239](https://github.com/openvinotoolkit/physicalai/issues/239)) ([c39fb50](https://github.com/openvinotoolkit/physicalai/commit/c39fb50b6c5dcb605228efd5e5957f4731fb9b3d))
* **deps:** update github actions ([#248](https://github.com/openvinotoolkit/physicalai/issues/248)) ([fe9f2fd](https://github.com/openvinotoolkit/physicalai/commit/fe9f2fd3b3f0125cf25918dca2ba3a078786aa4f))
* **deps:** update github actions ([#274](https://github.com/openvinotoolkit/physicalai/issues/274)) ([f3e68ba](https://github.com/openvinotoolkit/physicalai/commit/f3e68baf809f96e9f39ea21c0200d617e97e4fa1))
* **docs:** add badges into Readme ([#224](https://github.com/openvinotoolkit/physicalai/issues/224)) ([c23ce3c](https://github.com/openvinotoolkit/physicalai/commit/c23ce3cb909b0dcb4363f9760617d0e316006fad))
* **docs:** update copilot instructions ([#281](https://github.com/openvinotoolkit/physicalai/issues/281)) ([a3f522f](https://github.com/openvinotoolkit/physicalai/commit/a3f522f9554034d2d35e97bd2b0f72feae8b3067))
* **fuzzing:** increase fuzzing duration ([#222](https://github.com/openvinotoolkit/physicalai/issues/222)) ([615c2a0](https://github.com/openvinotoolkit/physicalai/commit/615c2a0c4de66d3127f89c10687d148bcc47f7e6))
* **main:** release physicalai-bimanual-so101-plugin 0.5.0 ([#278](https://github.com/openvinotoolkit/physicalai/issues/278)) ([3746e6b](https://github.com/openvinotoolkit/physicalai/commit/3746e6baeaede30bcfe38681dafebf562eb612df))
* **main:** release physicalai-lerobot-plugin 0.4.0 ([#280](https://github.com/openvinotoolkit/physicalai/issues/280)) ([04f067a](https://github.com/openvinotoolkit/physicalai/commit/04f067af8cc9e79723c486d86e2c73a0bf16fff4))
* **main:** release physicalai-rebot-b601-plugin 0.7.0 ([#277](https://github.com/openvinotoolkit/physicalai/issues/277)) ([3808fe3](https://github.com/openvinotoolkit/physicalai/commit/3808fe3dbd3dbe0870b0372d624980719ffc411b))
* **main:** release physicalai-stararm-plugin 0.3.0 ([#276](https://github.com/openvinotoolkit/physicalai/issues/276)) ([cc7d11c](https://github.com/openvinotoolkit/physicalai/commit/cc7d11cdf7f7557c3443aa77f34d9a9d6696cbc5))
* **main:** release physicalai-studio-plugin 0.2.0 ([#268](https://github.com/openvinotoolkit/physicalai/issues/268)) ([ec35b14](https://github.com/openvinotoolkit/physicalai/commit/ec35b140d8c63a257f5731847e1bd8f6569a5756))
* **main:** release physicalai-studio-plugin 0.2.0 ([#272](https://github.com/openvinotoolkit/physicalai/issues/272)) ([1d44a4c](https://github.com/openvinotoolkit/physicalai/commit/1d44a4cc1e07541abe6f6fd2bb75f304c98f9474))

## [0.1.1](https://github.com/openvinotoolkit/physicalai/compare/v0.1.0...v0.1.1) (2026-06-02)

**Full Changelog**: [v0.1.0...v0.1.1](https://github.com/openvinotoolkit/physicalai/compare/v0.1.0...v0.1.1)

## [0.1.0](https://github.com/openvinotoolkit/physicalai/releases/tag/v0.1.0) (2026-05-29)

Initial release.
