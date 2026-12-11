# OpenVINO adapter

- Registry key: `openvino`, extension `.xml` (`.bin` alongside).
- Implementation: `src/physicalai/inference/adapters/openvino.py` (`OpenVINOAdapter`).
- Dependency: `openvino` (core install pins a version in `pyproject.toml`).
- Default device string is OpenVINO-style (`CPU`, `GPU`, `NPU`, `AUTO`).
- `device="auto"` picks a discrete Intel GPU, then an integrated one, then `CPU` (never `NPU`), and logs the choice.
  If the model fails to compile on the chosen GPU it falls back to `CPU` with a warning.
  A graph with random ops (old pi05 exports that sample noise inside the model) loads on the device chosen like
  any other model and logs a warning to re-export it with a current Studio: that noise is skewed and sometimes NaN.
