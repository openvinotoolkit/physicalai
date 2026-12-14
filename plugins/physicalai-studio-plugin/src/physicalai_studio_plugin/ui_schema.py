# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Typed JSON Schema extensions understood by Studio catalog forms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NotRequired, Required, TypedDict

from ._ui_schema_validation import CameraUiSchemaValidator, RobotUiSchemaValidator

if TYPE_CHECKING:
    from pydantic import BaseModel


class RobotUiInfoItem(TypedDict, total=False):
    """Read-only informational text shown in the Studio robot form."""

    kind: Required[Literal["info"]]
    title: NotRequired[str]
    text: Required[str]
    variant: NotRequired[Literal["info", "warning"]]


class RobotUiContextualHelpInfo(TypedDict, total=False):
    """Contextual help content rendered next to a field control."""

    title: NotRequired[str]
    description: Required[str]
    link_url: NotRequired[str]
    variant: NotRequired[Literal["info", "help"]]


class RobotFieldUiOptions(TypedDict, total=False):
    """Per-field UI overrides understood by the Studio robot form."""

    required: bool
    advanced_configuration: bool
    info: RobotUiContextualHelpInfo


class RobotUiConnectionBinding(TypedDict, total=False):
    """Payload field bindings for the connection control."""

    connection: Required[str]
    serial_number: NotRequired[str]


class RobotUiConnectionItem(TypedDict, total=False):
    """Options for the first-party connection control."""

    kind: Required[Literal["connection"]]
    label: NotRequired[str]
    description: NotRequired[str]
    info: NotRequired[RobotUiContextualHelpInfo]
    device_discovery: NotRequired[bool]
    identify: NotRequired[bool]
    manual_entry: NotRequired[bool]
    required: NotRequired[bool]
    bind: Required[RobotUiConnectionBinding]


class RobotUiIpAddressItem(TypedDict, total=False):
    """Options for a first-party IP address control."""

    kind: Required[Literal["ip_address"]]
    name: Required[str]
    label: NotRequired[str]
    description: NotRequired[str]
    info: NotRequired[RobotUiContextualHelpInfo]
    identify: NotRequired[bool]
    identify_robot_type: NotRequired[str]


class RobotUiCalibrationItem(TypedDict, total=False):
    """Options for a first-party calibration JSON upload control."""

    kind: Required[Literal["calibration"]]
    name: Required[str]
    label: NotRequired[str]
    description: NotRequired[str]
    info: NotRequired[RobotUiContextualHelpInfo]


class RobotUiFieldItem(TypedDict):
    """A standard payload field rendered in the form."""

    kind: Required[Literal["field"]]
    name: Required[str]
    info: NotRequired[RobotUiContextualHelpInfo]


class RobotUiSectionOptions(TypedDict, total=False):
    """A recursively rendered section of form items."""

    kind: Required[Literal["section"]]
    id: Required[str]
    title: NotRequired[str]
    description: NotRequired[str]
    items: Required[list[RobotUiItem]]


RobotUiItem = (
    RobotUiInfoItem
    | RobotUiConnectionItem
    | RobotUiIpAddressItem
    | RobotUiCalibrationItem
    | RobotUiFieldItem
    | RobotUiSectionOptions
)

RobotPayloadUiOptions = list[RobotUiItem]


FieldSchemaExtra = TypedDict("FieldSchemaExtra", {"x-physicalai-ui": RobotFieldUiOptions})
ModelSchemaExtra = TypedDict("ModelSchemaExtra", {"x-physicalai-ui": RobotPayloadUiOptions})


def robot_field_ui(options: RobotFieldUiOptions) -> FieldSchemaExtra:
    """Create typed ``Field(json_schema_extra=...)`` metadata.

    Returns:
        JSON Schema metadata for a payload field.
    """
    return {"x-physicalai-ui": options}


def robot_payload_ui(items: RobotPayloadUiOptions) -> ModelSchemaExtra:
    """Create typed ``ConfigDict(json_schema_extra=...)`` metadata.

    Returns:
        JSON Schema metadata for a payload model.
    """
    return {"x-physicalai-ui": items}


def validate_robot_payload_ui(payload_model: type[BaseModel]) -> None:
    """Validate Studio UI metadata emitted by a robot payload model."""
    RobotUiSchemaValidator(payload_model).validate()


class CameraUiInfoItem(TypedDict, total=False):
    """Read-only informational text shown in the Studio camera form."""

    kind: Required[Literal["info"]]
    title: NotRequired[str]
    text: Required[str]
    variant: NotRequired[Literal["info", "warning"]]


class CameraUiContextualHelpInfo(TypedDict, total=False):
    """Contextual help content rendered next to a camera field control."""

    title: NotRequired[str]
    description: Required[str]
    link_url: NotRequired[str]
    variant: NotRequired[Literal["info", "help"]]


class CameraFieldUiOptions(TypedDict, total=False):
    """Per-field UI overrides understood by the Studio camera form."""

    required: bool
    advanced_configuration: bool
    info: CameraUiContextualHelpInfo
    stream_profile_field: Literal["width", "height", "fps"]


class CameraUiFieldItem(TypedDict):
    """A standard camera payload field rendered in the form."""

    kind: Required[Literal["field"]]
    name: Required[str]
    info: NotRequired[CameraUiContextualHelpInfo]
    fingerprint_key: NotRequired[str]


class CameraUiDeviceItem(TypedDict, total=False):
    """A plugin-provided physical camera selector."""

    kind: Required[Literal["camera_device"]]
    label: NotRequired[str]
    device_discovery: NotRequired[bool]


class CameraUiStreamProfileBinding(TypedDict):
    """Payload fields populated by the stream-profile selector."""

    width: Required[str]
    height: Required[str]
    fps: Required[str]


class CameraUiStreamProfileItem(TypedDict, total=False):
    """A plugin-provided width, height, and FPS selector."""

    kind: Required[Literal["stream_profile"]]
    label: NotRequired[str]
    bind: Required[CameraUiStreamProfileBinding]
    fps_fallback: NotRequired[Literal["first", "last"]]
    resolution_optional: NotRequired[bool]


class CameraUiSectionOptions(TypedDict, total=False):
    """A recursively rendered section of camera form items."""

    kind: Required[Literal["section"]]
    id: Required[str]
    title: NotRequired[str]
    description: NotRequired[str]
    items: Required[list[CameraUiItem]]


CameraUiItem = (
    CameraUiInfoItem | CameraUiFieldItem | CameraUiDeviceItem | CameraUiStreamProfileItem | CameraUiSectionOptions
)
CameraPayloadUiOptions = list[CameraUiItem]

CameraFieldSchemaExtra = TypedDict("CameraFieldSchemaExtra", {"x-physicalai-ui": CameraFieldUiOptions})
CameraModelSchemaExtra = TypedDict(
    "CameraModelSchemaExtra",
    {"x-physicalai-ui": CameraPayloadUiOptions, "x-physicalai-form-defaults": NotRequired[dict[str, Any]]},
)


def camera_field_ui(options: CameraFieldUiOptions) -> CameraFieldSchemaExtra:
    """Create typed ``Field(json_schema_extra=...)`` camera metadata.

    Returns:
        JSON Schema metadata for a camera payload field.
    """
    return {"x-physicalai-ui": options}


def camera_payload_ui(
    items: CameraPayloadUiOptions, *, form_defaults: dict[str, Any] | None = None
) -> CameraModelSchemaExtra:
    """Create typed ``ConfigDict(json_schema_extra=...)`` camera metadata.

    ``form_defaults`` seeds new form values without changing driver defaults.

    Returns:
        JSON Schema metadata for a camera payload model.
    """
    metadata: CameraModelSchemaExtra = {"x-physicalai-ui": items}
    if form_defaults is not None:
        metadata["x-physicalai-form-defaults"] = form_defaults
    return metadata


def validate_camera_payload_ui(payload_model: type[BaseModel]) -> None:
    """Validate Studio UI metadata emitted by a camera payload model."""
    CameraUiSchemaValidator(payload_model).validate()
