import pytest

from cppagent.llm.lm import LM
from cppagent.llm.models import ModelRegistry, Role


def test_register_and_get_by_role():
    registry = ModelRegistry()
    planner_lm = LM(model="anthropic/x")
    registry.register(Role.PLANNER, planner_lm)
    assert registry.get(Role.PLANNER) is planner_lm


def test_register_by_plain_string_role():
    registry = ModelRegistry()
    coder_lm = LM(model="anthropic/y")
    registry.register("coder", coder_lm)
    assert registry.get("coder") is coder_lm
    assert registry.get(Role.CODER) is coder_lm  # Role is a str Enum, so this resolves too


def test_default_fallback_covers_unregistered_roles():
    registry = ModelRegistry()
    default_lm = LM(model="anthropic/default")
    registry.register("default", default_lm)
    assert registry.get(Role.OPTIMIZER) is default_lm


def test_missing_role_and_no_default_raises():
    registry = ModelRegistry()
    with pytest.raises(KeyError):
        registry.get(Role.PLANNER)


def test_ladder_escalates_per_block_and_restores():
    from cppagent.llm.models import ModelRegistry

    x, y, z, pinned = object(), object(), object(), object()
    models = ModelRegistry()
    models.register_ladder([x, y, z])
    models.register("planner", pinned)
    assert models.get("coder") is x
    with models.at_least(1):
        assert models.get("coder") is y
        with models.at_least(0):  # never back down inside an escalated block
            assert models.get("coder") is y
        with models.at_least(5):  # clamped to the last model
            assert models.get("repair") is z
        assert models.get("planner") is pinned
    assert models.get("coder") is x
