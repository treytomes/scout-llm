"""Phase 1 update state on a tiny, deterministic CPU model (#11 R-5)."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from train.continuity import phase1_optimizer


ORIGINAL = dict(max_steps=10, lr=.01, min_lr=.001, warmup_steps=4)
CHANGED = dict(max_steps=13, lr=.02, min_lr=.002, warmup_steps=2)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert_modules = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 1)])
        self.expert_modules[0].requires_grad_(False)


def advance(model, optimizer, scheduler, count):
    rates = []
    for _ in range(count):
        optimizer.zero_grad()
        model.expert_modules[1](torch.tensor([[1., -2.]])).square().sum().backward()
        rates.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    return rates


def snapshot(model, count):
    opt, sched, step, schedule = phase1_optimizer(model, {'step': 999}, True, True, **ORIGINAL)
    assert step == 0
    advance(model, opt, sched, count)
    return opt, sched, deepcopy({
        'step': count, 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
        'config': {'schedule': schedule},
    })


@pytest.mark.parametrize('count', [0, 1, 4, 6, 10, 11])
def test_resume_matches_uninterrupted(count):
    model = Tiny()
    opt, sched, checkpoint = snapshot(model, count)
    resumed = deepcopy(model)
    restored, scheduler, step, schedule = phase1_optimizer(resumed, checkpoint, False, False, **CHANGED)
    assert step == count
    assert schedule == checkpoint['config']['schedule'] == {'type': 'warmup_cosine', **ORIGINAL}
    expected = advance(model, opt, sched, 13 - count)
    assert advance(resumed, restored, scheduler, 13 - count) == expected
    for actual, reference in zip(resumed.parameters(), model.parameters()):
        assert torch.equal(actual, reference)


def test_start_requires_explicit_reset():
    with pytest.raises(RuntimeError, match='reset_optimizer=True'):
        phase1_optimizer(Tiny(), {'step': 999}, True, False, **ORIGINAL)


def test_later_reset_only_discards_training_state():
    model = Tiny()
    _, _, checkpoint = snapshot(model, 5)
    before = deepcopy(model.state_dict())
    opt, sched, step, schedule = phase1_optimizer(model, checkpoint, False, True, **CHANGED)
    assert schedule == {'type': 'warmup_cosine', **CHANGED}
    assert step == sched.last_epoch == 0
    assert not opt.state
    group, = opt.param_groups
    assert group['weight_decay'] == .1 and group['betas'] == (.9, .95)
    assert list(map(id, group['params'])) == list(map(id, model.expert_modules[1].parameters()))
    torch.testing.assert_close(before, model.state_dict(), rtol=0, atol=0)
    assert advance(model, opt, sched, 3) == pytest.approx([.01, .02, .02])


@pytest.mark.parametrize('key', ['optimizer', 'scheduler', 'step', 'config'])
def test_missing_state(key):
    model = Tiny()
    _, _, checkpoint = snapshot(model, 1)
    del checkpoint[key]
    with pytest.raises(RuntimeError, match='Phase 1'):
        phase1_optimizer(model, checkpoint, False, False, **CHANGED)


@pytest.mark.parametrize('path,value', [
    (('step',), True),
    (('step',), 2),
    (('config', 'schedule'), {}),
    (('config', 'schedule', 'type'), 'linear'),
    (('config', 'schedule', 'lr'), float('nan')),
    (('config', 'schedule', 'max_steps'), 11),
    (('config', 'schedule', 'warmup_steps'), 0),
    (('optimizer', 'state'), {}),
    (('optimizer', 'state', 0, 'exp_avg'), torch.zeros(3)),
    (('optimizer', 'state', 0, 'exp_avg_sq'), None),
    (('optimizer', 'state', 0, 'exp_avg_sq'), -torch.ones(1, 2)),
    (('optimizer', 'state', 0, 'exp_avg'), torch.full((1, 2), float('nan'))),
    (('optimizer', 'state', 0, 'step'), torch.tensor(True)),
    (('optimizer', 'state', 0, 'step'), torch.tensor(2.)),
    (('optimizer', 'param_groups', 0, 'params'), [0, 0]),
    (('optimizer', 'param_groups', 0, 'lr'), .02),
    (('optimizer', 'param_groups', 0, 'betas'), (.9, .99)),
    (('scheduler',), {}),
    (('scheduler', '_schedulers'), []),
    (('scheduler', '_schedulers', 0, 'last_epoch'), 0),
    (('scheduler', '_schedulers', 1, 'T_max'), 35),
    (('scheduler', '_last_lr'), [.01]),
])
def test_incompatible_state(path, value):
    model = Tiny()
    _, _, checkpoint = snapshot(model, 1)
    target = checkpoint
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(RuntimeError, match='Phase 1'):
        phase1_optimizer(model, checkpoint, False, False, **CHANGED)
