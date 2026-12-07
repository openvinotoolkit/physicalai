# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Inference output field name constants.

Canonical key names for inference pipeline inputs and outputs, enabling IDE
autocomplete and safe refactoring across the inference module.
"""

IMAGES = "images"
ACTION = "action"
TASK = "task"
TASK_INDEX = "task_index"
STATE = "state"
STATE_PASSTHROUGH = "state_passthrough"

TOKENIZED_PROMPT = "tokenized_prompt"
TOKENIZED_PROMPT_MASK = "tokenized_prompt_mask"
IMAGE_MASKS = "image_masks"
NOISE = "noise"

PREV_CHUNK_LEFT_OVER = "prev_chunk_left_over"
RTC_INFERENCE_DELAY = "inference_delay"
RTC_MAX_GUIDANCE_WEIGHT = "max_guidance_weight"
RTC_EXECUTION_HORIZON = "execution_horizon"
RTC_INPUTS = (PREV_CHUNK_LEFT_OVER, RTC_INFERENCE_DELAY, RTC_MAX_GUIDANCE_WEIGHT, RTC_EXECUTION_HORIZON)
"""Inputs an RTC (real-time chunking) export takes besides the observation."""


__all__ = [
    "ACTION",
    "IMAGES",
    "IMAGE_MASKS",
    "NOISE",
    "PREV_CHUNK_LEFT_OVER",
    "RTC_EXECUTION_HORIZON",
    "RTC_INFERENCE_DELAY",
    "RTC_INPUTS",
    "RTC_MAX_GUIDANCE_WEIGHT",
    "STATE",
    "STATE_PASSTHROUGH",
    "TASK",
    "TASK_INDEX",
    "TOKENIZED_PROMPT",
    "TOKENIZED_PROMPT_MASK",
]
