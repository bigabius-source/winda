"""Smoke-test critical tools from an installed wheel after first-run setup.

This script is run outside the checkout with an isolated LOCAL2_DATA_DIR so
repository config files cannot mask missing or broken packaged defaults.
"""
from __future__ import annotations

from pathlib import Path

import local

# The test must exercise the installed distribution, not src/local.
package_path = Path(local.__file__).resolve()
assert "site-packages" in package_path.parts, package_path

from local.cli import _cmd_setup
from local.config_loader import ConfigManager, get_config

_cmd_setup(config_only=True)
ConfigManager.invalidate()

from local.tools.datetime_tool import DateTimeTool
from local.tools.location_tool import LocationTool
from local.tools.search_memory_tool import SearchMemoryTool
from local.tools.semantic_scholar_tool import SemanticScholarTool

tools = [
    (DateTimeTool(), "get_datetime"),
    (LocationTool(), "get_location"),
    (SearchMemoryTool(memory_service=object()), "search_memory"),
    (SemanticScholarTool(), "search_papers"),
]

for tool, expected_name in tools:
    schema = tool._build_schema()
    function = schema.get("function") or {}
    assert function.get("name") == expected_name, (
        f"{type(tool).__name__} schema name was {function.get('name')!r}"
    )

critic = get_config("critic")
required_rubrics = (
    "style_rubric",
    "clarity_rubric",
    "empathic_rubric",
    "interpretive_rubric",
    "creative_rubric",
    "persona_rubric_map",
)
missing = [key for key in required_rubrics if not critic.get(key)]
assert not missing, f"Packaged critic config is missing: {missing}"

print("Installed-wheel setup and tool-schema smoke test passed.")
