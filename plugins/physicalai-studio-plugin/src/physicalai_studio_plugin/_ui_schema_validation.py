# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validate the schema extensions used by the Studio catalog forms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from pydantic import BaseModel


class _UiSchemaValidator(ABC):
    _supports_form_defaults = False

    def __init__(self, payload_model: type[BaseModel], description: str) -> None:
        self._schema = payload_model.model_json_schema()
        self._definitions = self._schema.get("$defs", {})
        self._description = f"{payload_model.__name__} {description}"
        self._visited: set[int] = set()

    def validate(self) -> None:
        """Validate the root schema and all referenced model definitions."""
        self._validate_model(self._schema, "$")
        for name, definition in self._definitions.items():
            self._validate_model(definition, f"$.$defs.{name}")

    def _error(self, path: str, message: str) -> NoReturn:
        error_message = f"{self._description} at {path}: {message}"
        raise ValueError(error_message)

    def _resolve(self, field: dict[str, Any]) -> dict[str, Any]:
        reference = field.get("$ref")
        if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
            return field
        resolved = self._definitions.get(reference.removeprefix("#/$defs/"))
        return resolved if isinstance(resolved, dict) else field

    def _validate_model(self, schema: object, path: str) -> None:
        if not isinstance(schema, dict) or id(schema) in self._visited:
            return
        self._visited.add(id(schema))
        properties = schema.get("properties")
        if (ui := schema.get("x-physicalai-ui")) is not None:
            ui_path = f"{path}.x-physicalai-ui"
            if not isinstance(ui, list):
                self._error(ui_path, "must be a list of items")
            self._validate_items(ui, properties if isinstance(properties, dict) else {}, ui_path, set())
        if not isinstance(properties, dict):
            return
        if self._supports_form_defaults and "x-physicalai-form-defaults" in schema:
            defaults = schema["x-physicalai-form-defaults"]
            if not isinstance(defaults, dict) or not defaults.keys() <= properties.keys():
                self._error(f"{path}.x-physicalai-form-defaults", "must map existing payload fields to defaults")
        for name, field in properties.items():
            if not isinstance(field, dict):
                continue
            field_path = f"{path}.properties.{name}"
            resolved = self._resolve(field)
            self._validate_field_metadata(field, resolved, f"{field_path}.x-physicalai-ui")
            if isinstance(resolved.get("properties"), dict):
                self._validate_model(resolved, field_path)

    def _validate_items(
        self, items: list[object], properties: dict[str, Any], path: str, owned_fields: set[str]
    ) -> None:
        for index, item in enumerate(items):
            item_path = f"{path}[{index}]"
            if not isinstance(item, dict):
                self._error(item_path, "must be an object")
            kind = item.get("kind")
            if kind == "info":
                if not isinstance(item.get("text"), str):
                    self._error(item_path, "info items require a text string")
                if "variant" in item:
                    variant = item["variant"]
                    if not isinstance(variant, str) or variant not in {"info", "warning"}:
                        self._error(item_path, "info item variant must be 'info' or 'warning'")
            elif kind == "section":
                if not isinstance(item.get("id"), str):
                    self._error(item_path, "section items require an id string")
                section_items = item.get("items")
                if not isinstance(section_items, list):
                    self._error(item_path, "section items require a list of items")
                self._validate_items(section_items, properties, f"{item_path}.items", owned_fields)
            else:
                self._validate_control(item, properties, item_path, owned_fields)

    def _validate_info(self, metadata: dict[str, Any], path: str) -> None:
        info = metadata.get("info")
        if info is None:
            return
        path = f"{path}.info"
        if not isinstance(info, dict):
            self._error(path, "info must be an object")
        description = info.get("description")
        if not isinstance(description, str) or not description:
            self._error(path, "info.description must be a non-empty string")
        if (title := info.get("title")) is not None and not isinstance(title, str):
            self._error(path, "info.title must be a string")
        if (link_url := info.get("link_url")) is not None and not isinstance(link_url, str):
            self._error(path, "info.link_url must be a string")
        variant = info.get("variant")
        if variant is not None and (not isinstance(variant, str) or variant not in {"info", "help"}):
            self._error(path, "info.variant must be one of: info, help")

    def _validate_field_options(self, field_ui: dict[str, Any], path: str) -> None:
        for name in ("required", "advanced_configuration"):
            if name in field_ui and not isinstance(field_ui[name], bool):
                self._error(path, f"{name} must be a boolean")

    def _claim_field(self, name: str, owned_fields: set[str], path: str) -> None:
        if name in owned_fields:
            self._error(path, f"field '{name}' is owned more than once")
        owned_fields.add(name)

    @abstractmethod
    def _validate_control(
        self, item: dict[str, Any], properties: dict[str, Any], path: str, owned_fields: set[str]
    ) -> None: ...

    @abstractmethod
    def _validate_field_metadata(self, field: dict[str, Any], resolved: dict[str, Any], path: str) -> None: ...


class RobotUiSchemaValidator(_UiSchemaValidator):
    """Validate Studio robot controls and field bindings."""

    def __init__(self, payload_model: type[BaseModel]) -> None:
        super().__init__(payload_model, "UI schema")

    def _validate_control(
        self, item: dict[str, Any], properties: dict[str, Any], path: str, owned_fields: set[str]
    ) -> None:
        kind = item.get("kind")
        if kind == "connection":
            self._validate_connection(item, properties, path, owned_fields)
            return
        if not isinstance(kind, str) or kind not in {"field", "ip_address", "calibration"}:
            self._error(path, "has an unsupported or missing kind")
        name = item.get("name")
        if not isinstance(name, str) or name not in properties:
            self._error(path, f"{kind} items must reference an existing payload field")
        self._validate_info(item, path)
        if kind == "ip_address" and self._resolve(properties[name]).get("type") != "string":
            self._error(path, "ip_address items must reference a string payload field")
        if kind == "calibration" and not self._is_object_field(properties[name]):
            self._error(path, "calibration items must reference an object payload field")
        self._claim_field(name, owned_fields, path)

    def _validate_connection(
        self, item: dict[str, Any], properties: dict[str, Any], path: str, owned_fields: set[str]
    ) -> None:
        bindings = item.get("bind")
        if not isinstance(bindings, dict) or not isinstance(bindings.get("connection"), str):
            self._error(path, "connection items require bind.connection")
        self._validate_info(item, path)
        for binding in ("connection", "serial_number"):
            field = bindings.get(binding)
            if field is None:
                continue
            if not isinstance(field, str) or field not in properties:
                self._error(path, f"bind.{binding} must reference an existing payload field")
            if self._resolve(properties[field]).get("type") != "string":
                self._error(path, f"bind.{binding} must reference a string payload field")
            self._claim_field(field, owned_fields, path)
        for name in ("device_discovery", "identify", "manual_entry", "required"):
            if name in item and not isinstance(item[name], bool):
                self._error(path, f"connection item {name} must be a boolean")

    def _is_object_field(self, field: dict[str, Any]) -> bool:
        resolved = self._resolve(field)
        if resolved.get("type") == "object":
            return True
        variants = resolved.get("anyOf")
        return isinstance(variants, list) and any(
            isinstance(variant, dict) and self._resolve(variant).get("type") == "object" for variant in variants
        )

    def _validate_field_metadata(self, field: dict[str, Any], resolved: dict[str, Any], path: str) -> None:
        if isinstance(field_ui := field.get("x-physicalai-ui"), dict):
            self._validate_info(field_ui, path)
        resolved_ui = resolved.get("x-physicalai-ui")
        if resolved_ui is not None and not isinstance(resolved_ui, (dict, list)):
            self._error(path, "must be an object or item list")
        if isinstance(resolved_ui, dict):
            self._validate_field_options(resolved_ui, path)


class CameraUiSchemaValidator(_UiSchemaValidator):
    """Validate Studio camera controls and profile bindings."""

    _supports_form_defaults = True

    def __init__(self, payload_model: type[BaseModel]) -> None:
        super().__init__(payload_model, "camera UI schema")

    def _validate_control(
        self, item: dict[str, Any], properties: dict[str, Any], path: str, owned_fields: set[str]
    ) -> None:
        kind = item.get("kind")
        if kind == "field":
            name = item.get("name")
            if not isinstance(name, str) or name not in properties:
                self._error(path, "field items must reference an existing payload field")
            self._validate_info(item, path)
            if "fingerprint_key" in item:
                key = item["fingerprint_key"]
                if not isinstance(key, str) or not key:
                    self._error(path, "fingerprint_key must be a non-empty string")
            self._claim_field(name, owned_fields, path)
        elif kind == "camera_device":
            if "device_discovery" in item and not isinstance(item["device_discovery"], bool):
                self._error(path, "camera_device item device_discovery must be a boolean")
        elif kind == "stream_profile":
            self._validate_stream_profile(item, properties, path, owned_fields)
        else:
            self._error(path, "has an unsupported or missing kind")

    def _validate_stream_profile(
        self, item: dict[str, Any], properties: dict[str, Any], path: str, owned_fields: set[str]
    ) -> None:
        if "fps_fallback" in item:
            fallback = item["fps_fallback"]
            if not isinstance(fallback, str) or fallback not in {"first", "last"}:
                self._error(path, "fps_fallback must be 'first' or 'last'")
        if "resolution_optional" in item and not isinstance(item["resolution_optional"], bool):
            self._error(path, "resolution_optional must be a boolean")
        bindings = item.get("bind")
        if not isinstance(bindings, dict):
            self._error(path, "stream_profile items require a bind object")
        for binding in ("width", "height", "fps"):
            name = bindings.get(binding)
            if not isinstance(name, str) or name not in properties:
                self._error(path, f"stream_profile bind.{binding} must reference an existing payload field")
            self._claim_field(name, owned_fields, path)

    def _validate_field_metadata(self, field: dict[str, Any], resolved: dict[str, Any], path: str) -> None:
        field_ui = field.get("x-physicalai-ui", resolved.get("x-physicalai-ui"))
        if field_ui is None:
            return
        if not isinstance(field_ui, dict):
            self._error(path, "must be an object")
        self._validate_info(field_ui, path)
        self._validate_field_options(field_ui, path)
