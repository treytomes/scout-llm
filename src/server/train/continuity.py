"""Phase 1 AdamW and warmup/cosine continuity (#11 R-5)."""
import math

import torch


def _validate_schedule(schedule):
    if not isinstance(schedule, dict) or schedule.get('type') != 'warmup_cosine':
        raise ValueError('unsupported schedule type')
    for key in ('max_steps', 'warmup_steps'):
        if type(schedule[key]) is not int or schedule[key] <= 0:
            raise ValueError(f'invalid schedule {key}')
    for key in ('lr', 'min_lr'):
        if type(schedule[key]) not in (int, float) or not math.isfinite(schedule[key]):
            raise ValueError(f'invalid schedule {key}')
    if not 0 <= schedule['min_lr'] <= schedule['lr'] or schedule['lr'] == 0:
        raise ValueError('invalid schedule learning rates')


def _validate_scheduler(scheduler, saved, step, schedule):
    # PyTorch accepts partial scheduler dictionaries. Compare against the fresh
    # state, advancing its counters analytically rather than replaying all steps.
    expected = scheduler.state_dict()
    warmup, cosine = expected['_schedulers']
    length = schedule['warmup_steps']
    peak = schedule['lr']
    warmup['last_epoch'] = min(step, length - 1)
    warmup['_step_count'] += warmup['last_epoch']
    rate = peak * ((warmup['last_epoch'] + 1) / length)
    warmup['_last_lr'] = [rate]
    if step >= length:
        epoch = step - length
        cosine['last_epoch'] = epoch
        cosine['_step_count'] += epoch + 1
        floor = schedule['min_lr']
        rate = floor + (peak - floor) * (1 + math.cos(math.pi * epoch / cosine['T_max'])) / 2
        # CosineAnnealingLR updates recursively, so allow accumulated roundoff.
        actual, = saved['_last_lr']
        if type(actual) not in (int, float) or not math.isclose(actual, rate, abs_tol=peak * 1e-12):
            raise ValueError('scheduler learning rate disagrees with schedule')
        rate = actual
        cosine['_last_lr'] = [rate]
    expected.update(last_epoch=step, _last_lr=[rate])
    if saved != expected:
        raise ValueError('scheduler state disagrees with schedule or completed updates')
    return rate


def _validate_adam(optimizer, saved, step, rate):
    groups = optimizer.state_dict()['param_groups']
    groups[0]['lr'] = rate
    if saved['param_groups'] != groups:
        raise ValueError('AdamW parameter group or learning rate mismatch')
    params = optimizer.param_groups[0]['params']
    states = saved['state']
    if not isinstance(states, dict) or set(states) != set(range(len(params) if step else 0)):
        raise ValueError('incomplete AdamW parameter state')
    for index, state in states.items():
        if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('incompatible AdamW state')
        count = state['step']
        if (not torch.is_tensor(count) or count.ndim != 0
                or not count.is_floating_point() or count.item() != step):
            raise ValueError('AdamW step disagrees with completed updates')
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = state[key]
            param = params[index]
            if (not torch.is_tensor(moment) or moment.shape != param.shape
                    or moment.dtype != param.dtype or not torch.isfinite(moment).all()
                    or (key == 'exp_avg_sq' and (moment < 0).any())):
                raise ValueError(f'incompatible AdamW {key} for parameter {index}')


def phase1_optimizer(model, checkpoint, is_start, reset_optimizer, max_steps, lr, min_lr, warmup_steps):
    """Return optimizer, scheduler, completed updates and schedule for the next save."""
    from train.train import build_scheduler

    if is_start and not reset_optimizer:
        raise RuntimeError('Phase 1 prepared start requires reset_optimizer=True')
    try:
        if reset_optimizer:
            schedule = dict(type='warmup_cosine', max_steps=max_steps, lr=lr,
                            min_lr=min_lr, warmup_steps=warmup_steps)
            step = 0
        else:
            schedule = checkpoint['config']['schedule']
            step = checkpoint['step']
            if type(step) is not int or step < 0:
                raise ValueError('invalid completed update count')
        _validate_schedule(schedule)
        optimizer = torch.optim.AdamW(model.expert_modules[1].parameters(), lr=schedule['lr'],
                                      weight_decay=0.1, betas=(0.9, 0.95))
        scheduler = build_scheduler(optimizer, schedule['max_steps'], schedule['warmup_steps'],
                                    schedule['min_lr'])
        if not reset_optimizer:
            rate = _validate_scheduler(scheduler, checkpoint['scheduler'], step, schedule)
            _validate_adam(optimizer, checkpoint['optimizer'], step, rate)
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
        return optimizer, scheduler, step, schedule.copy()
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, RuntimeError, OverflowError) as exc:
        raise RuntimeError(f'Phase 1 optimizer/scheduler initialization failed: {exc}. '
                           'Check schedule settings or restore a valid Phase 1 checkpoint.') from exc
