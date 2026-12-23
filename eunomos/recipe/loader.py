"""讀取專案檔與它的格式定義。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from eunomos.assets.config import get_resource_path

SCHEMA_PATH = get_resource_path("eunomos/recipe/schema.json")


def load_schema() -> dict[str, Any]:
    """專案檔的格式定義。"""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_recipe(path: str | Path) -> dict[str, Any]:
    """讀取 recipe.json 檔案。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_recipe(recipe: dict[str, Any]) -> None:
    """以 JSON Schema Draft 2020-12 驗證配方；不合規時拋出 ValidationError。"""
    schema = load_schema()
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    validator_cls(schema).validate(recipe)
