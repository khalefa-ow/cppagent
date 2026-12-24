

def test_get_prefers_role_then_fallback_then_default():
    from cppagent import LM, ModelRegistry, Role

    default, rlm, sub = LM(model="a/default"), LM(model="a/rlm"), LM(model="a/sub")
    models = ModelRegistry()
    models.register("default", default)
    assert models.get(Role.RLM_SUB, fallback=Role.RLM) is default
    models.register(Role.RLM, rlm)
    assert models.get(Role.RLM_SUB, fallback=Role.RLM) is rlm
    models.register(Role.RLM_SUB, sub)
    assert models.get(Role.RLM_SUB, fallback=Role.RLM) is sub
