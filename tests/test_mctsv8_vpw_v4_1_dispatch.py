from types import SimpleNamespace

import mllms.base_models as base_models


def make_model():
    model = object.__new__(base_models.Model)
    model.prompt_cfg = SimpleNamespace(name='mctsv8_vpw_v4_1')
    model.cfg = SimpleNamespace(prompt_method=model.prompt_cfg)
    model.model = object()
    model.embedding_model = None
    return model


def test_v41_dispatch_is_explicit(monkeypatch):
    monkeypatch.setattr(
        base_models,
        'mcts_forward_vpw_v4_1',
        lambda *args, **kwargs: 'vpw-v4.1',
        raising=False,
    )
    monkeypatch.setattr(base_models, 'mcts_forward_v8', lambda *a, **k: 'legacy')
    assert make_model().get_response('q', 'image') == 'vpw-v4.1'
