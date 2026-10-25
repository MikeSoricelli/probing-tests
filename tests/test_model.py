import pytest

from positional_probe.config import ModelCfg, load_config
from positional_probe.model import ModelMeta, get_layers, load_model, resolve_quant


@pytest.fixture
def tiny_cfg():
    return load_config("configs/tiny_test.yaml")


def test_resolve_quant():
    n = 8_000_000_000
    assert resolve_quant("4bit", 0, n) == "4bit"
    assert resolve_quant("auto", 80 * 2**30, n) == "none"
    assert resolve_quant("auto", 24 * 2**30, n) == "8bit"
    assert resolve_quant("auto", 12 * 2**30, n) == "4bit"
    assert resolve_quant("auto", None, n) == "none"


def test_model_meta_as_dict_keys():
    meta = ModelMeta("m", "none", "bfloat16", 2, 16)
    assert meta.as_dict() == {"model": "m", "quant": "none", "dtype": "bfloat16",
                              "n_layers": 2, "d_model": 16}


def test_get_layers_unknown_architecture():
    class Odd:
        pass

    with pytest.raises(ValueError, match="Odd"):
        get_layers(Odd())


@pytest.mark.network
def test_load_tiny(tiny_cfg):
    model, tok, meta = load_model(tiny_cfg.model)
    assert len(get_layers(model)) == meta.n_layers and tok.padding_side == "left"
    assert meta.as_dict()["quant"] == "none" and meta.d_model == 16
    assert not model.training


@pytest.mark.network
def test_quantized_without_cuda_raises():
    import torch
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(ValueError, match="CUDA"):
        load_model(ModelCfg(name="hf-internal-testing/tiny-random-LlamaForCausalLM", quant="4bit"))
