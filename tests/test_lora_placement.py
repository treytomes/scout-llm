import pytest
import torch

from model.lora import LoRALinear


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('depth', [1, 2])
def test_projection_placement(dtype, depth):
    projection = torch.nn.Linear(8, 12, dtype=dtype)
    x = torch.ones(1, 8, dtype=dtype)
    layer = projection
    for _ in range(depth):
        layer = LoRALinear(layer, rank=2, alpha=4)
    for tensor in (layer.lora_A, layer.lora_B):
        assert tensor.dtype == projection.weight.dtype and tensor.device == projection.weight.device
    assert torch.equal(layer(x), projection(x))
