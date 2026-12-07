import inspect

from mllms.base_models import Qwen25_Model


def test_qwen25_local_model_accepts_per_request_temperature():
    params = inspect.signature(Qwen25_Model.get_response).parameters
    assert "temperature" in params
