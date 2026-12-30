"""Read configs/config.yaml and keep the repo paths the loaders use.

Story: every RAG loader reads the same YAML file from the repo root.
Steps: resolve the root from this file, then parse YAML once.
Downstream: retrieval, prompt, and generation loaders call load_yaml_config.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# src/ai_doc/rag/yaml_config.py → repo root
APP_ROOT = Path(__file__).resolve().parents[3]
PROMPTS_PATH = APP_ROOT / "configs" / "prompts.yaml"
CONFIG_PATH = APP_ROOT / "configs" / "config.yaml"


@lru_cache(maxsize=1)
def load_yaml_config() -> dict[str, Any]:
    """Read configs/config.yaml once. Missing file yields an empty mapping."""
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
