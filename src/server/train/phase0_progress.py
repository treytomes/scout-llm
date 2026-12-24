"""Validate Phase 0 progress independently of model lineage or sampling order."""
import math

import torch

from .publication import _metadata

VERSION = 'phase0-updates-v1'


def warmup_factor(length):
    return lambda step: min(1.0, (step + 1) / length)


def progress_step(checkpoint, metadata):
    step = checkpoint.get('step')
    if type(step) is not int or step < 0:
        raise ValueError('missing or invalid checkpoint step')
    scheduler = checkpoint.get('scheduler')
    if not isinstance(scheduler, dict):
        raise ValueError('missing or invalid scheduler')
    epoch = scheduler.get('last_epoch')
    if type(epoch) is not int or epoch != step:
        raise ValueError('scheduler.last_epoch disagrees with checkpoint step')
    if 'progress_version' in checkpoint:
        if checkpoint['progress_version'] != VERSION:
            raise ValueError('unknown progress_version')
        if 'latest.pt' not in metadata:
            raise ValueError('missing latest.pt metadata')
    if 'latest.pt' in metadata:
        recorded = metadata['latest.pt'].get('step')
        if type(recorded) is not int or recorded != step:
            raise ValueError('latest.pt metadata disagrees with checkpoint step')
    return step


def _rate(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid scheduler learning rate')
    return value


def _validate_scheduler(saved, scheduler, step):
    # load_state_dict alone accepts missing keys. Validate the saved schedule,
    # not a newly requested horizon (which may differ on ordinary resume).
    template = scheduler.state_dict()
    warm, cosine = saved['_schedulers']
    if (set(saved) != set(template) or any(set(child) != set(expected)
            for child, expected in zip((warm, cosine), template['_schedulers']))):
        raise ValueError('incompatible warmup/cosine scheduler structure')
    milestone, = saved['_milestones']
    if type(milestone) is not int or milestone <= 0:
        raise ValueError('invalid warmup milestone')
    if type(cosine['T_max']) is not int or cosine['T_max'] <= 0:
        raise ValueError('invalid cosine horizon')
    _rate(cosine['eta_min'])
    peak, = warm['base_lrs']
    _rate(peak)
    if warm['lr_lambdas'] != [None] or cosine['base_lrs'] != [peak]:
        raise ValueError('incompatible scheduler children')
    for child, epoch in ((warm, min(step, milestone - 1)), (cosine, max(-1, step - milestone))):
        if type(child['last_epoch']) is not int or child['last_epoch'] != epoch:
            raise ValueError('scheduler child epoch disagrees with completed updates')
        # Internal call counts include initialization, not just optimizer updates.
        calls = epoch + (2 if child is cosine else 1)
        if type(child['_step_count']) is not int or child['_step_count'] != calls:
            raise ValueError('inconsistent scheduler child calls')
        rate, = child['_last_lr']
        _rate(rate)
    active = warm if step < milestone else cosine
    if saved['_last_lr'] != active['_last_lr']:
        raise ValueError('inconsistent scheduler learning rate')
    return peak, active['_last_lr'][0]


def _validate_adam(saved, model, optimizer, step, peak, rate):
    expected, = optimizer.state_dict()['param_groups']
    group, = saved['param_groups']
    if group != dict(expected, lr=rate, initial_lr=peak):
        raise ValueError('incompatible AdamW parameter group or learning rate')
    states = saved['state']
    if not isinstance(states, dict) or any(type(i) is not int or i not in group['params'] for i in states):
        raise ValueError('invalid AdamW state indices')
    dormant = {id(p) for p in model.router.parameters()}
    for index, param in enumerate(optimizer.param_groups[0]['params']):
        if index not in states:
            if step and id(param) not in dormant:
                raise ValueError(f'missing AdamW state for parameter {index}')
            continue
        state = states[index]
        if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('incomplete AdamW state')
        count = state['step']
        if torch.is_tensor(count) and count.ndim == 0:
            count = count.item()
        if type(count) not in (int, float) or count != step:
            raise ValueError(f'AdamW step mismatch for parameter {index}')
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = state[key]
            if (not torch.is_tensor(moment) or moment.shape != param.shape or moment.dtype != param.dtype
                    or not torch.isfinite(moment).all() or (key == 'exp_avg_sq' and (moment < 0).any())):
                raise ValueError(f'invalid AdamW {key} for parameter {index}')


def restore_progress(directory, checkpoint, model, optimizer, scheduler):
    try:
        step = progress_step(checkpoint, _metadata(directory))
        peak, rate = _validate_scheduler(checkpoint['scheduler'], scheduler, step)
        _validate_adam(checkpoint['optimizer'], model, optimizer, step, peak, rate)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        # LambdaLR serializes a plain function as None. Loading the milestone
        # alone would still run the caller's warmup closure on the next step.
        milestone, = checkpoint['scheduler']['_milestones']
        scheduler._schedulers[0].lr_lambdas = [warmup_factor(milestone)]
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f'Invalid Phase 0 progress: {exc}. Preserve the original files and restore a '
                         'known-good set, or use reset_optimizer=True with admissible weights.') from exc
    return step
