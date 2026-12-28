"""
Minimal local compatibility layer for the `schema` package.

It supports the subset used by MicroCBR:
- `Schema(...).validate(data)`
- `SchemaError`
- `Optional(key)`

The implementation intentionally stays small and only validates the basic
container and scalar structures exercised by kb.py and reasoning.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class SchemaError(Exception):
    def __init__(self, message: str, path: list[Any] | None = None, error: Any = None):
        super().__init__(message)
        self.path = path or []
        self.error = error


@dataclass(frozen=True)
class Optional:
    key: Any


class Schema:
    def __init__(self, schema: Any):
        self.schema = schema

    def validate(self, data: Any) -> Any:
        self._validate(self.schema, data, path=[])
        return data

    def _validate(self, schema: Any, data: Any, path: list[Any]) -> None:
        if isinstance(schema, type):
            if not isinstance(data, schema):
                raise SchemaError(
                    f"Expected {schema.__name__}, got {type(data).__name__}",
                    path=path,
                    error=data,
                )
            return

        if isinstance(schema, list):
            if not isinstance(data, list):
                raise SchemaError("Expected list", path=path, error=data)
            if not schema:
                return
            item_schema = schema[0]
            for idx, item in enumerate(data):
                self._validate(item_schema, item, path + [idx])
            return

        if isinstance(schema, dict):
            if not isinstance(data, dict):
                raise SchemaError("Expected dict", path=path, error=data)

            required = {}
            optional = {}
            for key, value in schema.items():
                if isinstance(key, Optional):
                    optional[key.key] = value
                else:
                    required[key] = value

            for key, value_schema in required.items():
                if key not in data:
                    raise SchemaError(f"Missing key: {key}", path=path + [key], error=data)
                self._validate(value_schema, data[key], path + [key])

            for key, value in data.items():
                if key in required:
                    continue
                if key in optional:
                    self._validate(optional[key], value, path + [key])
            return

        if schema is Any:
            return

        if schema != data:
            raise SchemaError(f"Expected {schema!r}, got {data!r}", path=path, error=data)
