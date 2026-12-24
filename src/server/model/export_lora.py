"""LoRA operations for export generations. No filesystem or ambient adapter lookup."""
import torch
from torch import nn

from . import lora
from .export_schema import exact_keys, require, validate_scale, validate_contributions


def targets(module):
    for i, block in enumerate(module.blocks):
        for name in ('qkv', 'out'):
            yield f'blocks.{i}.attn.{name}', getattr(block.attn, name)


def description(module, rank, alpha):
    validate_scale(rank, alpha)
    return dict(module_index=1, rank=rank, alpha=alpha, targets=[k for k, _ in targets(module)])


def tensor(value, shape, key):
    require(isinstance(value, torch.Tensor) and value.layout == torch.strided
            and value.device.type == 'cpu' and value.dtype == torch.float32
            and tuple(value.shape) == tuple(shape) and torch.isfinite(value).all().item(),
            f'Invalid float32 export tensor: {key}')


def validate_state(module, state, rank):
    expected = {}
    for name, layer in targets(module):
        while isinstance(layer, lora.LoRALinear):
            layer = layer.base
        require(isinstance(layer, nn.Linear), 'Unexpected projection')
        expected[name + '.lora_A'] = (rank, layer.in_features)
        expected[name + '.lora_B'] = (layer.out_features, rank)
    exact_keys(state, expected)
    for key, shape in expected.items():
        tensor(state[key], shape, key)


def _depth(module, rank, alpha, *, pending=False):
    validate_scale(rank, alpha)
    depths = set()
    for _, layer in targets(module):
        depth = 0
        while isinstance(layer, lora.LoRALinear):
            role = 'pending' if pending and depth == 0 else 'persistent'
            require(getattr(layer, '_export_role', None) == role, f'Expected {role} adapter')
            require(layer.rank == rank and layer.alpha == alpha and layer.scale == alpha / rank,
                    'Adapter rank or scale mismatch')
            depth += 1
            layer = layer.base
        require(isinstance(layer, nn.Linear), 'Invalid base projection')
        depths.add(depth)
    require(len(depths) == 1, 'Inconsistent adapter depth')
    return depths.pop()


def _state(module):
    return {k: v.detach().cpu() for k, v in lora.lora_state_dict(module).items()}


def begin(model, *, rank, alpha):
    """Add the sole trainable outer layer to a frozen or persistent source."""
    module = model.expert_modules[1]
    require(_depth(module, rank, alpha) in (0, 1), 'Unexpected adapter depth')
    require(not any(p.requires_grad for p in model.parameters()), 'Expected frozen source')
    lora.attach_lora(module, rank, alpha)
    for _, layer in targets(module):
        layer._export_role = 'pending'


def contribution(model, contribution_id, token_weight):
    module = model.expert_modules[1]
    layer = module.blocks[0].attn.qkv
    require(isinstance(layer, lora.LoRALinear), 'No outer adapter')
    rank, alpha = layer.rank, layer.alpha
    require(_depth(module, rank, alpha, pending=True) in (1, 2), 'Unexpected adapter depth')
    outer = {p for _, proj in targets(module) for p in (proj.lora_A, proj.lora_B)}
    require(outer == {p for p in model.parameters() if p.requires_grad}, 'Expected only one trainable adapter')
    record = dict(id=contribution_id, token_weight=token_weight)
    validate_contributions([record])
    state = _state(module)
    validate_state(module, state, rank)
    return dict(record, rank=rank, alpha=alpha, state=state)


def _install(module, state, rank, alpha):
    """Validate every key before using the legacy copy helper, never its partial-load behavior."""
    require(_depth(module, rank, alpha) in (0, 1), 'Unexpected adapter depth')
    validate_state(module, state, rank)
    lora.load_lora_state_dict(module, state, rank, alpha)
    for _, layer in targets(module):
        layer._export_role = 'persistent'
    module.requires_grad_(False)


def finish(model, contributions, *, decay):
    """Merge ordered pending records plus the current outer adapter (last)."""
    require(type(decay) in (int, float) and 0 <= decay <= 1, 'Invalid decay')
    require(isinstance(contributions, list) and contributions, 'Missing contributions')
    module = model.expert_modules[1]
    records = []
    for item in contributions:
        exact_keys(item, {'id', 'token_weight', 'rank', 'alpha', 'state'})
        records.append(dict(id=item['id'], token_weight=item['token_weight']))
    validate_contributions(records)
    current = contribution(model, records[-1]['id'], records[-1]['token_weight'])
    rank, alpha = current['rank'], current['alpha']
    for item in contributions:
        validate_scale(item['rank'], item['alpha'])
        require((item['rank'], item['alpha']) == (rank, alpha), 'Incompatible adapter settings')
        validate_state(module, item['state'], rank)
    require(all(torch.equal(value, contributions[-1]['state'][k]) for k, value in current['state'].items()),
            'Last contribution is not the current adapter')
    stacked = _depth(module, rank, alpha, pending=True) == 2
    persistent = {}
    if stacked:
        for name, layer in targets(module):
            for key in ('lora_A', 'lora_B'):
                persistent[name + '.' + key] = getattr(layer.base, key).detach().cpu()
        validate_state(module, persistent, rank)
    total = sum(r['token_weight'] for r in records)
    result = {}
    for key in current['state']:
        mean = sum(item['state'][key].detach() * (item['token_weight'] / total) for item in contributions)
        result[key] = decay * persistent[key] + (1 - decay) * mean if stacked else mean
    validate_state(module, result, rank)
    lora.detach_lora(module)
    _install(module, result, rank, alpha)
    model.eval()
    return records
