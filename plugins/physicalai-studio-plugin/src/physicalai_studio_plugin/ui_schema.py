# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Typed JSON Schema extensions understood by Studio catalog forms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NotRequired, Required, TypedDict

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


def validate_robot_payload_ui(payload_model: type[BaseModel]) -> None:  # ruff: ignore[complex-structure, too-many-statements]
    """Validate Studio UI metadata emitted by a robot payload model."""
    schema = payload_model.model_json_schema()
    definitions = schema.get("$defs", {})

    def error(path: str, message: str) -> None:
        error_message = f"{payload_model.__name__} UI schema at {path}: {message}"
        raise ValueError(error_message)

    def resolve(field_schema: dict[str, Any]) -> dict[str, Any]:
        reference = field_schema.get("$ref")
        if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
            return field_schema
        name = reference.removeprefix("#/$defs/")
        resolved = definitions.get(name)
        return resolved if isinstance(resolved, dict) else field_schema

    def is_object_field(field_schema: dict[str, Any]) -> bool:
        resolved = resolve(field_schema)
        if resolved.get("type") == "object":
            return True
        variants = resolved.get("anyOf")
        if not isinstance(variants, list):
            return False
        return any(isinstance(variant, dict) and resolve(variant).get("type") == "object" for variant in variants)

    def validate_info(info: object, path: str) -> None:
        if not isinstance(info, dict):
            error(path, "info must be an object")
            return

        description = info.get("description")
        if not isinstance(description, str) or not description:
            error(path, "info.description must be a non-empty string")

        title = info.get("title")
        if title is not None and not isinstance(title, str):
            error(path, "info.title must be a string")

        link_url = info.get("link_url")
        if link_url is not None and not isinstance(link_url, str):
            error(path, "info.link_url must be a string")

        variant = info.get("variant")
        if variant is not None and variant not in {"info", "help"}:
            error(path, "info.variant must be one of: info, help")

    def validate_items(  # ruff: ignore[complex-structure, too-many-branches, too-many-statements]
        items: list[object],
        properties: dict[str, Any],
        path: str,
        owned_fields: set[str] | None = None,
    ) -> None:
        owned_fields = set() if owned_fields is None else owned_fields
        for index, item in enumerate(items):
            item_path = f"{path}[{index}]"
            if not isinstance(item, dict):
                error(item_path, "must be an object")
                continue
            kind = item.get("kind")

            if kind == "info":
                if not isinstance(item.get("text"), str):
                    error(item_path, "info items require a text string")
                if "variant" in item and item["variant"] not in {"info", "warning"}:
                    error(item_path, "info item variant must be 'info' or 'warning'")
                continue

            if kind == "section":
                if not isinstance(item.get("id"), str):
                    error(item_path, "section items require an id string")
                section_items = item.get("items")
                if not isinstance(section_items, list):
                    error(item_path, "section items require a list of items")
                    continue
                validate_items(section_items, properties, f"{item_path}.items", owned_fields)
                continue

            if kind == "field":
                name = item.get("name")
                if not isinstance(name, str) or name not in properties:
                    error(item_path, "field items must reference an existing payload field")
                    continue
                info = item.get("info")
                if info is not None:
                    validate_info(info, f"{item_path}.info")
                if name in owned_fields:
                    error(item_path, f"field '{name}' is owned more than once")
                owned_fields.add(name)
                continue

            if kind == "connection":
                bindings = item.get("bind")
                if not isinstance(bindings, dict) or not isinstance(bindings.get("connection"), str):
                    error(item_path, "connection items require bind.connection")
                    continue
                info = item.get("info")
                if info is not None:
                    validate_info(info, f"{item_path}.info")
                for binding_name in ("connection", "serial_number"):
                    field_name = bindings.get(binding_name)
                    if field_name is None:
                        continue
                    if not isinstance(field_name, str) or field_name not in properties:
                        error(item_path, f"bind.{binding_name} must reference an existing payload field")
                    if resolve(properties[field_name]).get("type") != "string":
                        error(item_path, f"bind.{binding_name} must reference a string payload field")
                    if field_name in owned_fields:
                        error(item_path, f"field '{field_name}' is owned more than once")
                    owned_fields.add(field_name)
                for option_name in ("device_discovery", "identify", "manual_entry", "required"):
                    if option_name in item and not isinstance(item[option_name], bool):
                        error(item_path, f"connection item {option_name} must be a boolean")
                continue

            if kind == "ip_address":
                name = item.get("name")
                if not isinstance(name, str) or name not in properties:
                    error(item_path, "ip_address items must reference an existing payload field")
                    continue
                info = item.get("info")
                if info is not None:
                    validate_info(info, f"{item_path}.info")
                if resolve(properties[name]).get("type") != "string":
                    error(item_path, "ip_address items must reference a string payload field")
                if name in owned_fields:
                    error(item_path, f"field '{name}' is owned more than once")
                owned_fields.add(name)
                continue

            if kind == "calibration":
                name = item.get("name")
                if not isinstance(name, str) or name not in properties:
                    error(item_path, "calibration items must reference an existing payload field")
                    continue
                info = item.get("info")
                if info is not None:
                    validate_info(info, f"{item_path}.info")
                if not is_object_field(properties[name]):
                    error(item_path, "calibration items must reference an object payload field")
                if name in owned_fields:
                    error(item_path, f"field '{name}' is owned more than once")
                owned_fields.add(name)
                continue

            error(item_path, "has an unsupported or missing kind")

    visited: set[int] = set()

    def validate_model_schema(model_schema: object, path: str) -> None:  # ruff: ignore[too-many-branches]
        if not isinstance(model_schema, dict) or id(model_schema) in visited:
            return
        visited.add(id(model_schema))
        properties = model_schema.get("properties")
        ui = model_schema.get("x-physicalai-ui")
        if ui is not None:
            if not isinstance(ui, list):
                error(f"{path}.x-physicalai-ui", "must be a list of items")
            else:
                validate_items(ui, properties if isinstance(properties, dict) else {}, f"{path}.x-physicalai-ui")
        if isinstance(properties, dict):  # ruff: ignore[too-many-nested-blocks]
            for field_name, field_schema in properties.items():
                if isinstance(field_schema, dict):
                    field_ui = field_schema.get("x-physicalai-ui")
                    if isinstance(field_ui, dict):
                        field_info = field_ui.get("info")
                        if field_info is not None:
                            validate_info(field_info, f"{path}.properties.{field_name}.x-physicalai-ui.info")
                resolved = resolve(field_schema) if isinstance(field_schema, dict) else field_schema
                if isinstance(resolved, dict):
                    field_ui = resolved.get("x-physicalai-ui")
                    if field_ui is not None and not isinstance(field_ui, (dict, list)):
                        error(f"{path}.properties.{field_name}.x-physicalai-ui", "must be an object or item list")
                    if isinstance(field_ui, dict):
                        for option_name in ("required", "advanced_configuration"):
                            if option_name in field_ui and not isinstance(field_ui[option_name], bool):
                                error(
                                    f"{path}.properties.{field_name}.x-physicalai-ui",
                                    f"{option_name} must be a boolean",
                                )
                if isinstance(resolved, dict) and isinstance(resolved.get("properties"), dict):
                    validate_model_schema(resolved, f"{path}.properties.{field_name}")

    validate_model_schema(schema, "$")
    for name, definition in definitions.items():
        validate_model_schema(definition, f"$.$defs.{name}")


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


def validate_camera_payload_ui(payload_model: type[BaseModel]) -> None:  # ruff: ignore[complex-structure, too-many-statements]
    """Validate Studio UI metadata emitted by a camera payload model."""
    schema = payload_model.model_json_schema()
    definitions = schema.get("$defs", {})

    def error(path: str, message: str) -> None:
        error_message = f"{payload_model.__name__} camera UI schema at {path}: {message}"
        raise ValueError(error_message)

    def resolve(field_schema: dict[str, Any]) -> dict[str, Any]:
        reference = field_schema.get("$ref")
        if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
            return field_schema
        resolved = definitions.get(reference.removeprefix("#/$defs/"))
        return resolved if isinstance(resolved, dict) else field_schema

    def validate_info(info: object, path: str) -> None:
        if not isinstance(info, dict):
            error(path, "info must be an object")
            return
        description = info.get("description")
        if not isinstance(description, str) or not description:
            error(path, "info.description must be a non-empty string")
        if (title := info.get("title")) is not None and not isinstance(title, str):
            error(path, "info.title must be a string")
        if (link_url := info.get("link_url")) is not None and not isinstance(link_url, str):
            error(path, "info.link_url must be a string")
        if (variant := info.get("variant")) is not None and variant not in {"info", "help"}:
            error(path, "info.variant must be one of: info, help")

    def validate_items(  # ruff: ignore[complex-structure, too-many-branches]
        items: list[object], properties: dict[str, Any], path: str, owned_fields: set[str] | None = None
    ) -> None:
        owned_fields = set() if owned_fields is None else owned_fields
        for index, item in enumerate(items):
            item_path = f"{path}[{index}]"
            if not isinstance(item, dict):
                error(item_path, "must be an object")
                continue
            kind = item.get("kind")
            if kind == "info":
                if not isinstance(item.get("text"), str):
                    error(item_path, "info items require a text string")
                if "variant" in item and item["variant"] not in {"info", "warning"}:
                    error(item_path, "info item variant must be 'info' or 'warning'")
                continue
            if kind == "section":
                if not isinstance(item.get("id"), str):
                    error(item_path, "section items require an id string")
                section_items = item.get("items")
                if not isinstance(section_items, list):
                    error(item_path, "section items require a list of items")
                    continue
                validate_items(section_items, properties, f"{item_path}.items", owned_fields)
                continue
            if kind == "field":
                name = item.get("name")
                if not isinstance(name, str) or name not in properties:
                    error(item_path, "field items must reference an existing payload field")
                    continue
                if (info := item.get("info")) is not None:
                    validate_info(info, f"{item_path}.info")
                if "fingerprint_key" in item:
                    key = item["fingerprint_key"]
                    if not isinstance(key, str) or not key:
                        error(item_path, "fingerprint_key must be a non-empty string")
                if name in owned_fields:
                    error(item_path, f"field '{name}' is owned more than once")
                owned_fields.add(name)
                continue
            if kind == "camera_device":
                if "device_discovery" in item and not isinstance(item["device_discovery"], bool):
                    error(item_path, "camera_device item device_discovery must be a boolean")
                continue
            if kind == "stream_profile":
                if "fps_fallback" in item and item["fps_fallback"] not in ("first", "last"):
                    error(item_path, "fps_fallback must be 'first' or 'last'")
                if "resolution_optional" in item and not isinstance(item["resolution_optional"], bool):
                    error(item_path, "resolution_optional must be a boolean")
                bindings = item.get("bind")
                if not isinstance(bindings, dict):
                    error(item_path, "stream_profile items require a bind object")
                    continue
                for binding in ("width", "height", "fps"):
                    name = bindings.get(binding)
                    if not isinstance(name, str) or name not in properties:
                        error(item_path, f"stream_profile bind.{binding} must reference an existing payload field")
                    elif name in owned_fields:
                        error(item_path, f"field '{name}' is owned more than once")
                    else:
                        owned_fields.add(name)
                continue
            error(item_path, "has an unsupported or missing kind")

    visited: set[int] = set()

    def validate_model_schema(model_schema: object, path: str) -> None:  # ruff: ignore[too-many-branches]
        if not isinstance(model_schema, dict) or id(model_schema) in visited:
            return
        visited.add(id(model_schema))
        properties = model_schema.get("properties")
        ui = model_schema.get("x-physicalai-ui")
        if ui is not None:
            if not isinstance(ui, list):
                error(f"{path}.x-physicalai-ui", "must be a list of items")
            else:
                validate_items(ui, properties if isinstance(properties, dict) else {}, f"{path}.x-physicalai-ui")
        if not isinstance(properties, dict):
            return
        if "x-physicalai-form-defaults" in model_schema:
            defaults = model_schema["x-physicalai-form-defaults"]
            if not isinstance(defaults, dict) or not defaults.keys() <= properties.keys():
                error(f"{path}.x-physicalai-form-defaults", "must map existing payload fields to defaults")
        for field_name, field_schema in properties.items():
            if not isinstance(field_schema, dict):
                continue
            resolved = resolve(field_schema)
            field_ui = field_schema.get("x-physicalai-ui", resolved.get("x-physicalai-ui"))
            if field_ui is not None and not isinstance(field_ui, dict):
                error(f"{path}.properties.{field_name}.x-physicalai-ui", "must be an object")
            if isinstance(field_ui, dict):
                if (info := field_ui.get("info")) is not None:
                    validate_info(info, f"{path}.properties.{field_name}.x-physicalai-ui.info")
                for option_name in ("required", "advanced_configuration"):
                    if option_name in field_ui and not isinstance(field_ui[option_name], bool):
                        error(f"{path}.properties.{field_name}.x-physicalai-ui", f"{option_name} must be a boolean")
            if isinstance(resolved, dict) and isinstance(resolved.get("properties"), dict):
                validate_model_schema(resolved, f"{path}.properties.{field_name}")

    validate_model_schema(schema, "$")
    for name, definition in definitions.items():
        validate_model_schema(definition, f"$.$defs.{name}")
