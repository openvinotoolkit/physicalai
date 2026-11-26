# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OpenVINO adapter for inference."""

from __future__ import annotations

import platform
from typing import TYPE_CHECKING, Any
from xml.parsers import expat

from loguru import logger

from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import openvino

_ARM_MACHINES = frozenset({"arm64", "aarch64"})
_PRECISION_HINT = "INFERENCE_PRECISION_HINT"
_logged_arm_f32 = False


def _compile_config(device: str, config: dict[str, Any]) -> dict[str, Any]:
    """Return the compile config with platform-specific safe defaults applied.

    OpenVINO's f16 inference precision on CPU makes results depend on
    previous calls to the same compiled model (outputs drift from the second
    call on). f16 is the default on ARM CPUs, so default to f32 there. x86
    already defaults to f32 (bf16 with AMX). Only the exact ``"CPU"`` device
    is affected; an explicit ``INFERENCE_PRECISION_HINT`` from the caller
    always wins.

    TODO: remove once the OpenVINO f16 drift is fixed upstream.

    Args:
        device: OpenVINO device name.
        config: Caller-provided compile options.

    Returns:
        A new config dict; ``config`` is not modified.
    """
    global _logged_arm_f32  # noqa: PLW0603
    resolved = dict(config)
    if device.upper() == "CPU" and platform.machine().lower() in _ARM_MACHINES and _PRECISION_HINT not in resolved:
        resolved[_PRECISION_HINT] = "f32"
        if not _logged_arm_f32:
            logger.info("Using f32 inference precision on ARM CPU (set {} to override)", _PRECISION_HINT)
            _logged_arm_f32 = True
    return resolved


def _random_layer_types(xml_path: Path) -> set[str]:
    """Return the ``Random*`` layer types in an OpenVINO IR, at any nesting depth.

    Parses the XML rather than matching text, so quoting, attribute order and
    whitespace do not matter. ONNX ``RandomNormalLike`` (torch.normal traced
    into old pi05 exports) appears here as ``RandomUniform`` plus Box-Muller.
    The file is streamed through expat, and any DTD or entity declaration is
    refused (an IR has none), so entity expansion and external entities never
    happen.

    Returns:
        The random layer types found, e.g. ``{"RandomUniform"}``.

    Raises:
        ValueError: If the file declares a DTD or an entity.
    """  # noqa: DOC502 — expat.ExpatError and OSError propagate from ParseFile
    found: set[str] = set()

    def start(name: str, attrs: dict[str, str]) -> None:
        if name.rsplit(":", 1)[-1] == "layer":
            layer_type = attrs.get("type", "")
            if layer_type.lower().startswith("random"):
                found.add(layer_type)

    def refuse(*_: object) -> None:
        msg = "DTD or entity declarations are not allowed in an OpenVINO IR"
        raise ValueError(msg)

    parser = expat.ParserCreate()
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = refuse
    parser.EntityDeclHandler = refuse
    parser.StartElementHandler = start
    with xml_path.open("rb") as stream:
        parser.ParseFile(stream)
    return found


def _is_discrete_gpu(core: openvino.Core, device: str) -> bool:
    try:
        return str(core.get_property(device, "DEVICE_TYPE")).upper().endswith("DISCRETE")
    except Exception:  # noqa: BLE001 — a device that cannot say what it is counts as integrated
        return False


def _pick_device(core: openvino.Core, devices: list[str]) -> str:
    """Return the first discrete GPU, else the first GPU, else ``"CPU"``.

    Args:
        core: OpenVINO core used to query each GPU's ``DEVICE_TYPE``.
        devices: ``core.available_devices``, e.g. ``["CPU", "GPU.0", "GPU.1", "NPU"]``.

    Returns:
        The chosen device name.
    """
    gpus = [device for device in devices if device.split(".")[0] == "GPU"]
    if not gpus:
        return "CPU"
    discrete = [device for device in gpus if _is_discrete_gpu(core, device)]
    return (discrete or gpus)[0]


@adapter_registry.register("openvino", extensions=(".xml",))
class OpenVINOAdapter(RuntimeAdapter):
    """OpenVINO inference adapter.

    Provides inference through Intel OpenVINO Runtime, optimized
    for Intel hardware (CPU, GPU, NPU).

    Examples:
        >>> adapter = OpenVINOAdapter(device="CPU")
        >>> adapter.load(Path("model.xml"))
        >>> outputs = adapter.predict({"input": input_array})
    """

    def __init__(self, device: str = "CPU", **kwargs: Any) -> None:  # noqa: ANN401
        """Initialize OpenVINO adapter.

        Args:
            device: OpenVINO device ('CPU', 'GPU', 'NPU', 'AUTO')
            **kwargs: Additional OpenVINO compile options
        """
        super().__init__(device, **kwargs)
        self.compiled_model: openvino.CompiledModel | None = None
        self._input_names: list[str] = []
        self._output_names: list[str] = []

    def load(self, model_path: Path) -> None:
        """Load OpenVINO model from XML file.

        Args:
            model_path: Path to .xml model file (.bin file should be in same directory)

        Raises:
            ImportError: If OpenVINO is not installed
            FileNotFoundError: If model files don't exist
            RuntimeError: If model compilation fails (e.g. missing GPU drivers when ``device='GPU'``)
        """
        try:
            import openvino as ov  # noqa: PLC0415
        except ImportError as e:
            msg = "OpenVINO is not installed. Install with: uv pip install openvino"
            raise ImportError(msg) from e

        if not model_path.exists():
            msg = f"Model file not found: {model_path}"
            raise FileNotFoundError(msg)

        # Load and compile model
        core = ov.Core()
        model = core.read_model(model=str(model_path))
        try:
            self.compiled_model = core.compile_model(
                model=model,
                device_name=self.device,
                config=_compile_config(self.device, self.config),
            )
        except RuntimeError as e:
            err = str(e)
            is_gpu = "GPU" in self.device.upper()
            opencl_missing = "libOpenCL.so" in err
            no_gpu_devices = is_gpu and ("m_device_map.empty()" in err or "no supported devices found" in err)
            if is_gpu and (opencl_missing or no_gpu_devices):
                if opencl_missing:
                    cause = "the OpenCL loader (libOpenCL.so.1) is missing"
                else:
                    cause = "no Intel GPU devices were detected (compute runtime missing or device not accessible)"
                msg = (
                    f"OpenVINO GPU plugin failed to load: {e}\n"
                    f"Cause: {cause}.\n"
                    "On Debian/Ubuntu install the OpenCL loader and Intel compute runtime:\n"
                    "  sudo apt install ocl-icd-libopencl1 intel-opencl-icd\n"
                    "Ensure your user can access the GPU (add to the 'render' group, then re-login):\n"
                    "  sudo usermod -aG render $USER\n"
                    "Verify with: clinfo -l\n"
                    "Or set device='CPU' (or 'AUTO') to run inference on the CPU. "
                    "See https://github.com/openvinotoolkit/physicalai/tree/main/docs/getting-started/installation.md "
                    "for details."
                )
                raise RuntimeError(msg) from e
            raise

        # Cache input/output names
        # It's important to use the original model here, since compilation step adds extra auto-generated names
        self._input_names = [input_node.any_name for input_node in model.inputs]
        self._output_names = [output_node.any_name for output_node in self.compiled_model.outputs]

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run inference with OpenVINO.

        Args:
            inputs: Dictionary mapping input names to numpy arrays

        Returns:
            Dictionary mapping output names to numpy arrays

        Raises:
            RuntimeError: If model is not loaded
        """
        import numpy as np  # noqa: PLC0415

        if self.compiled_model is None:
            msg = "Model not loaded. Call load() first."
            raise RuntimeError(msg)

        # Run inference
        results = self.compiled_model(inputs)

        # Convert to dictionary with output names
        return {name: np.array(results[i]) for i, name in enumerate(self._output_names)}

    def default_device(self) -> str:  # noqa: PLR6301
        """Pick the device ``device="auto"`` runs on.

        Prefers an Intel GPU over the CPU, in the order OpenVINO's own AUTO
        plugin uses: a discrete GPU, then an integrated one, then the CPU. The
        NPU is never picked, as AUTO leaves it out of its default list too.
        The choice is made here rather than by compiling on ``"AUTO"`` because
        AUTO starts inference on the CPU while the GPU compiles, which for a
        large policy means seconds per chunk and a second copy of the model.

        Returns:
            An OpenVINO device name such as ``"GPU"``, ``"GPU.1"`` or ``"CPU"``.
        """
        try:
            import openvino as ov  # noqa: PLC0415

            core = ov.Core()
            devices = [str(device) for device in core.available_devices]
        except Exception as e:  # noqa: BLE001 — any failure to list devices means "use the CPU"
            logger.warning("OpenVINO device 'auto' chose CPU: could not list devices ({})", e)
            return "CPU"

        choice = _pick_device(core, devices)
        logger.info(
            "OpenVINO device 'auto' chose {} (available: {})",
            choice,
            ", ".join(devices) or "none",
        )
        return choice

    def unsafe_device_reason(self, model_path: Path, device: str) -> str | None:  # noqa: PLR6301
        """Flag models that draw random numbers in the graph when they would run on a GPU.

        OpenVINO's GPU plugin returns the same values from a random op on every
        call of a compiled model, so a policy that samples its start noise in
        the graph (pi05 exported before the noise became a model input) starts
        every chunk from the same noise. The CPU draws fresh values.

        Args:
            model_path: The ``.xml`` IR about to be loaded.
            device: OpenVINO device name.

        Returns:
            The reason, or None for non-GPU devices and graphs without random
            ops. A file that cannot be parsed returns a reason too.
        """
        if "GPU" not in device.upper():
            return None
        try:
            ops = sorted(_random_layer_types(model_path))
        except (expat.ExpatError, OSError, ValueError) as e:
            # Fail closed: a graph we cannot check is treated as one with random ops.
            return f"its graph could not be checked for random ops ({type(e).__name__}: {e})"
        if not ops:
            return None
        return (
            f"the model draws random numbers inside its graph ({', '.join(ops)}). OpenVINO's GPU plugin returns "
            "the same values on every call, and pi05 exports of this kind draw skewed noise that is sometimes NaN "
            "even on the CPU"
        )

    def load_warning(self, model_path: Path, device: str) -> str | None:  # noqa: PLR6301
        """Warn about in-graph noise on devices that do not repeat it, such as the CPU.

        On the CPU the noise is fresh per call, but an unseeded ``RandomNormalLike``
        becomes a skewed Box-Muller curve in OpenVINO's importer: never below
        about -1.21, not zero-mean, and NaN in 0.13-0.20 % of calls.

        Args:
            model_path: The ``.xml`` IR about to be loaded.
            device: OpenVINO device name.

        Returns:
            The note, or None for GPU devices (see :meth:`unsafe_device_reason`),
            graphs without random ops, or a file that cannot be parsed (the load
            reports that itself).
        """
        if "GPU" in device.upper():
            return None
        try:
            ops = sorted(_random_layer_types(model_path))
        except (expat.ExpatError, OSError, ValueError):
            return None
        if not ops:
            return None
        return (
            f"The model draws its start noise inside its graph ({', '.join(ops)}). For pi05 exports of this kind "
            f"that noise is skewed and sometimes NaN, also on {device}"
        )

    def fallback_device(self) -> str:  # noqa: PLR6301
        """Get the device to retry on when the ``"auto"`` choice fails to compile.

        Returns:
            'CPU'
        """
        return "CPU"

    @property
    def input_names(self) -> list[str]:
        """Get input tensor names.

        Returns:
            List of input names
        """
        return self._input_names

    @property
    def output_names(self) -> list[str]:
        """Get output tensor names.

        Returns:
            List of output names
        """
        return self._output_names
