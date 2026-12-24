from pathlib import Path

import pytest

from cppagent.prompts.registry import PromptRegistry, PromptRegistryError

SEED_PATH = Path(__file__).parents[2] / "cppagent" / "prompts" / "prompts.json"


def test_loads_seed_prompts_json():
    registry = PromptRegistry(str(SEED_PATH))
    assert registry.has("generate_new_function")
    assert registry.has("compiler_guided_fix")
    entry = registry.get("minimal_patch")
    assert "smallest correct change" in entry.prompt


def test_malformed_json_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json")
    with pytest.raises(PromptRegistryError):
        PromptRegistry(str(bad))


def test_duplicate_id_raises(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text(
        '{"prompts": [{"id": "a", "description": "d1", "prompt": "p1"},'
        '{"id": "a", "description": "d2", "prompt": "p2"}]}'
    )
    with pytest.raises(PromptRegistryError):
        PromptRegistry(str(dup))


def test_get_unknown_id_raises():
    registry = PromptRegistry(str(SEED_PATH))
    with pytest.raises(KeyError):
        registry.get("does_not_exist")


def test_all_returns_every_entry():
    registry = PromptRegistry(str(SEED_PATH))
    ids = {p.id for p in registry.all()}
    assert "generate_new_function" in ids
    assert "planning_decompose_or_direct" in ids
