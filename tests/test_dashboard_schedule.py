"""#25: the stopping target is not a new warmup or decay schedule."""
import asyncio
from unittest.mock import Mock

import pytest
import torch

import config
from routes import training as web
from tests.test_phase_training import tiny, train, run, read, prepare_fixture


@pytest.mark.parametrize('rate,warmup,reset', [(5e-5, 50, True), (.00032, 17, False), (None, None, False)])
def test_schedule_forwarded_without_changing_omission(monkeypatch, rate, warmup, reset):
    manager = Mock(job=None)
    monkeypatch.setattr(web, 'training_manager', manager)
    fields = {} if rate is None else dict(lr=rate, warmup_steps=warmup)
    req = web.StartTrainingRequest(**fields, reset_optimizer=reset, max_steps=400,
                                   batch_size=8, freeze_modules=[], freeze_language_core=False)
    assert web.start_training(req) == {'status': 'started'}
    args = manager.start_training.call_args.kwargs
    assert (args['lr'], args['warmup_steps'], args['reset_optimizer']) == (rate, warmup, reset)
    assert args['freeze_modules'] == [] and args['freeze_language_core'] is False


def test_dashboard_uses_current_floor(monkeypatch):
    monkeypatch.setattr(config, 'MIN_LR', .000017)
    chunks = []

    async def capture(message):
        if message['type'] == 'http.response.body':
            chunks.append(message['body'])

    async def receive():
        await asyncio.Event().wait()

    asyncio.run(web.index()({'type': 'http', 'method': 'GET', 'headers': []}, receive, capture))
    assert f'data-min-lr="{config.MIN_LR}"' in b''.join(chunks).decode()


@pytest.mark.parametrize('boundary', [1, 5])
@pytest.mark.parametrize('lineage', ['rebuild', 'legacy', 'phase1'])
def test_applied_rates_follow_checkpoint(tiny, tmp_path, monkeypatch, lineage, boundary):
    config.MODEL_TINYSTORIES['dropout'] = 0.
    config.MODEL_CONVERSATIONAL['dropout'] = 0.
    repo = train.DatasetRepository()
    repo.get_dataset('fixture').get_tokenized = lambda split: [{'tokens': [1,2,3,4,5,6,7,23]}] * 2
    monkeypatch.setattr(train, 'DatasetRepository', lambda: repo)
    adam = train.AdamW.step
    rates = []

    def record(opt, *args, **kwargs):
        rates.append(opt.param_groups[0]['lr'])
        return adam(opt, *args, **kwargs)

    monkeypatch.setattr(train.AdamW, 'step', record)
    original = dict(lr=.001, warmup_steps=4, min_lr=.00001, reset_optimizer=lineage == 'phase1')
    for restart in (False, True):
        root = tmp_path / str(restart)
        root.mkdir()
        monkeypatch.setattr(config, 'CHECKPOINT_DIR', root)
        monkeypatch.setattr(config, 'TRAINING_LOG_DIR', root)
        torch.manual_seed(89)
        if lineage == 'phase1':
            prepare_fixture(tiny, root)
            with pytest.raises(RuntimeError, match='reset_optimizer'):
                run(10, warmup_steps=4)
        rates.clear()
        stop = [False]
        for row in train.run_training('fixture', config.MODEL_TINYSTORIES, 1, 10,
                                      stop_flag=stop, **original):
            if restart and row['step'] == boundary:
                stop[0] = True
        if not restart:
            expected = rates.copy()
            assert len(expected) == 10 and expected[:4] == pytest.approx([.00025,.0005,.00075,.001])
            continue
        path = root / 'latest.pt'
        if lineage == 'legacy':
            saved = read(path)
            saved['config']['provenance'] = 'legacy'
            saved.pop('progress_version')
            torch.save(saved, path)
        rows = run(8, warmup_steps=8, lr=.003, min_lr=.00002)
        assert [r['step'] for r in rows] == list(range(boundary + 1, 9))
        assert rates == expected[:8]
        saved = read(path)['scheduler']
        assert saved['_milestones'] == [4]
        assert saved['_schedulers'][1]['T_max'] == 6
        assert saved['_schedulers'][1]['eta_min'] == .00001
        rates.clear()
        run(2, reset=True, lr=.003, warmup_steps=8)
        assert rates == pytest.approx([.003/8, .003/4])
