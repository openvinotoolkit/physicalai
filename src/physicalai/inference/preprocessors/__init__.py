# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Inference preprocessors.

Preprocessors transform observation dicts before the adapter bridge
flattens and filters them for the runtime adapter.
"""

from physicalai.inference.preprocessors.base import Preprocessor
from physicalai.inference.preprocessors.enums import ImageLayout
from physicalai.inference.preprocessors.hf_tokenizer import HFTokenizer
from physicalai.inference.preprocessors.image_transform import ImageTransformPreprocessor
from physicalai.inference.preprocessors.joint_frame import JointFramePreprocessor
from physicalai.inference.preprocessors.lambda_processor import LambdaPreprocessor
from physicalai.inference.preprocessors.molmoact2 import MolmoAct2ModelInputs, MolmoAct2Preprocessor
from physicalai.inference.preprocessors.new_line import NewLinePreprocessor
from physicalai.inference.preprocessors.noise import NoisePreprocessor
from physicalai.inference.preprocessors.ov_tokenizer import OVTokenizer
from physicalai.inference.preprocessors.patch_policy import PatchPolicyPreprocessor
from physicalai.inference.preprocessors.pi05 import Pi05Preprocessor
from physicalai.inference.preprocessors.rename_keys import RenameKeysPreprocessor
from physicalai.inference.preprocessors.resize import ResizeMode, ResizePreprocessor
from physicalai.inference.preprocessors.rldx1 import Rldx1Preprocessor, Rldx1RopePreprocessor, Rldx1TokenComposer
from physicalai.inference.preprocessors.smolvla import ResizeSmolVLA
from physicalai.inference.preprocessors.stats_normalizer import StatsNormalizer
from physicalai.inference.preprocessors.task_index import TaskIndexPreprocessor
from physicalai.inference.preprocessors.to_tensor import ToFloatTensorPreprocessor
from physicalai.inference.preprocessors.vla_jepa import VLAJEPAPreprocessor
from physicalai.inference.preprocessors.xr0 import XR0Preprocessor

__all__ = [
    "HFTokenizer",
    "ImageLayout",
    "ImageTransformPreprocessor",
    "JointFramePreprocessor",
    "LambdaPreprocessor",
    "MolmoAct2ModelInputs",
    "MolmoAct2Preprocessor",
    "NewLinePreprocessor",
    "NoisePreprocessor",
    "OVTokenizer",
    "PatchPolicyPreprocessor",
    "Pi05Preprocessor",
    "Preprocessor",
    "RenameKeysPreprocessor",
    "ResizeMode",
    "ResizePreprocessor",
    "ResizeSmolVLA",
    "Rldx1Preprocessor",
    "Rldx1RopePreprocessor",
    "Rldx1TokenComposer",
    "StatsNormalizer",
    "TaskIndexPreprocessor",
    "ToFloatTensorPreprocessor",
    "VLAJEPAPreprocessor",
    "XR0Preprocessor",
]
