"""#24: Phase 0 progress counts actual updates, not shuffled sample positions."""
import csv
import json
from pathlib import Path

import pytest
import torch

import config
from tests.test_phase_training import tiny, train, read, run
from tests.test_phase_admission import inventory, forbidden

VERSION = 'phase0-updates-v1'
OPTIONS = dict(warmup_steps=1, lr=.002, min_lr=.0001)


def check_snapshot(root, n):
    meta = json.loads((root / 'metadata.json').read_text())
    for name in (f'model_{n}.pt', 'latest.pt'):
        c = read(root / name)
        assert c['step'] == meta[name]['step'] == c['scheduler']['last_epoch'] == n
        assert {int(x['step']) for x in c['optimizer']['state'].values()} == {n}
        assert c['progress_version'] == VERSION
        assert 'progress_version' not in c['config'] and 'progress_version' not in meta[name]
    return c


def csv_steps(root):
    with next(root.glob('training_*.csv')).open() as stream:
        return [int(r['step']) for r in csv.DictReader(stream)]


def test_interrupted_periodic_matches_control(tiny, tmp_path, monkeypatch):
    class Interrupted(Exception):
        pass

    config.MODEL_TINYSTORIES['dropout'] = 0.
    repo = train.DatasetRepository()
    repo.get_dataset('fixture').get_tokenized = lambda split: [{'tokens': [1,2,3,4,5,6,7,23]}] * 2
    monkeypatch.setattr(train, 'DatasetRepository', lambda: repo)
    adam, forward, save = train.AdamW.step, train.ScoutModel.forward, train.save_checkpoint

    def update(opt, *args, **kw):
        rates.append(opt.param_groups[0]['lr'])
        return adam(opt, *args, **kw)

    def observe(model, x, *args, **kw):
        inputs.append(x.tolist())
        return forward(model, x, *args, **kw)

    def publish(*args, **kw):
        save(*args, **kw)
        saves.append(args[1])
        if interrupt and len(saves) == 1:
            raise Interrupted

    monkeypatch.setattr(train.AdamW, 'step', update)
    monkeypatch.setattr(train.ScoutModel, 'forward', observe)
    monkeypatch.setattr(train, 'save_checkpoint', publish)
    for interrupt in (False, True):
        root = tmp_path / str(interrupt)
        root.mkdir()
        monkeypatch.setattr(config, 'TRAINING_LOG_DIR', root)
        monkeypatch.setattr(config, 'CHECKPOINT_DIR', root)
        torch.manual_seed(89)
        rates, inputs, saves = [], [], []
        if interrupt:
            with pytest.raises(Interrupted):
                run(4, **OPTIONS)
            assert len(rates) == 2 and saves == [2]
            check_snapshot(root, 2)
        metrics = run(4, **OPTIONS)
        assert [row['step'] for row in metrics] == ([3, 4] if interrupt else [1, 2, 3, 4])
        assert saves == [2, 4] and len(rates) == 4
        assert inputs == [[[1,2,3,4,5,6,7]]] * 4
        state = check_snapshot(root, 4)['model']
        if not interrupt:
            expected, expected_rates = state, rates
        else:
            assert rates == expected_rates and rates[2] == pytest.approx(.001525)
            assert state.keys() == expected.keys()
            assert all(torch.equal(v, expected[k]) for k, v in state.items())


def test_metrics_validation_and_nonboundary_final(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'SAVE_INTERVAL', 5)
    rows = run(11, **OPTIONS)
    assert csv_steps(tmp_path) == [r['step'] for r in rows] == list(range(1, 12))
    assert [r['step'] for r in rows if r['val_loss'] is not None] == [10]
    assert sorted(p.name for p in tmp_path.glob('model_*.pt')) == ['model_10.pt','model_11.pt','model_5.pt']
    check_snapshot(tmp_path, 11)


@pytest.mark.parametrize('stop_after', [1, 2])
def test_cooperative_stop(tiny, tmp_path, monkeypatch, stop_after):
    saves, stop = [], [False]
    save = train.save_checkpoint

    def publish(*args, **kw):
        saves.append(args[1])
        save(*args, **kw)

    monkeypatch.setattr(train, 'save_checkpoint', publish)
    for i, row in enumerate(train.run_training('fixture', config.MODEL_TINYSTORIES, 1, 5,
                                               stop_flag=stop, **OPTIONS), 1):
        if i == stop_after:
            stop[0] = True
    assert saves == [stop_after]
    check_snapshot(tmp_path, stop_after)


@pytest.mark.parametrize('target', [None, 2, 1])
def test_no_work_never_publishes(tiny, tmp_path, monkeypatch, target):
    if target:
        run(2, **OPTIONS)
    def snapshots():
        return {k:v for k,v in inventory(tmp_path).items() if not k.endswith('.csv')}
    before = snapshots()
    monkeypatch.setattr(train, 'save_checkpoint', forbidden)
    assert run(target or 3, stop_flag=[target is None], **OPTIONS) == []
    assert snapshots() == before


@pytest.mark.parametrize('which', ['optimizer', 'scheduler'])
def test_failed_pair_not_reported(tiny, tmp_path, monkeypatch, which):
    def fail(*args, **kwargs):
        raise RuntimeError('injected failure')
    monkeypatch.setattr(train.AdamW if which == 'optimizer' else train.SequentialLR, 'step', fail)
    monkeypatch.setattr(train, 'save_checkpoint', forbidden)
    with pytest.raises(RuntimeError, match='injected failure'):
        next(train.run_training('fixture', config.MODEL_TINYSTORIES, 1, 3, **OPTIONS))
    assert csv_steps(tmp_path) == [] and not list(tmp_path.glob('*.pt'))


@pytest.fixture
def snapshot(tiny, tmp_path):
    run(2, **OPTIONS)
    return tmp_path / 'latest.pt'


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('sidecar', [False, True])
def test_unmarked_final_resume(snapshot, legacy, sidecar):
    c = read(snapshot)
    c.pop('progress_version', None)
    if legacy:
        c['config']['provenance'] = 'legacy'
    if not sidecar:
        (snapshot.parent / 'metadata.json').unlink()
    (snapshot.parent / 'model_2.pt').unlink()
    torch.save(c, snapshot)
    run(3, **OPTIONS)
    saved = check_snapshot(snapshot.parent, 3)
    assert saved['config']['provenance'] == ('legacy' if legacy else 'rebuild-v1')


@pytest.mark.parametrize('legacy', [False, True])
def test_reset_preserves_lineage(snapshot, legacy):
    c = read(snapshot)
    if legacy:
        c['config']['provenance'] = 'legacy'
    c['step'] = 99
    c.pop('optimizer')
    c['scheduler'] = {}
    torch.save(c, snapshot)
    assert [r['step'] for r in run(1, reset=True, **OPTIONS)] == [1]
    assert check_snapshot(snapshot.parent, 1)['config']['provenance'] == ('legacy' if legacy else 'rebuild-v1')


@pytest.mark.parametrize('legacy', [False, True])
def test_bad_progress_rejected_before_work(snapshot, monkeypatch, legacy):
    meta_path = snapshot.parent / 'metadata.json'
    original = read(snapshot)
    if legacy:
        original['config']['provenance'] = 'legacy'
    original['progress_version'] = VERSION
    torch.save(original, snapshot)
    raw = snapshot.read_bytes()
    original_meta = meta_path.read_text()
    for name in ('build_log_path', 'DatasetRepository', 'save_checkpoint'):
        monkeypatch.setattr(train, name, forbidden)
    monkeypatch.setattr(train.AdamW, 'step', forbidden)
    for case in ('lag', 'version', 'null', 'step', 'negative', 'absent', 'epoch', 'child',
                 'milestone', 'schedule', 'optimizer', 'missing_state', 'missing_moment',
                 'bad_shape', 'counter', 'boolean', 'fraction', 'nan', 'vector', 'sidecar',
                 'missing_sidecar', 'legacy_sidecar', 'bad_group'):
        snapshot.write_bytes(raw)
        c = read(snapshot)
        meta = json.loads(original_meta)
        opt, sched = c['optimizer'], c['scheduler']
        state = opt['state'][0]
        if case == 'lag':
            c.pop('progress_version')
            c['step'] = meta['latest.pt']['step'] = 1
        elif case == 'version': c['progress_version'] = 'future'
        elif case == 'null': c['progress_version'] = None
        elif case == 'step': c['step'] = True
        elif case == 'negative': c['step'] = -1
        elif case == 'absent': del c['step']
        elif case == 'epoch': sched['last_epoch'] = 3
        elif case == 'child': sched['_schedulers'][1] = {}
        elif case == 'milestone': sched['_milestones'] = []
        elif case == 'schedule': del c['scheduler']
        elif case == 'optimizer': del c['optimizer']
        elif case == 'missing_state': del opt['state'][0]
        elif case == 'missing_moment': del state['exp_avg']
        elif case == 'bad_shape': state['exp_avg_sq'] = torch.zeros(1)
        elif case == 'counter': state['step'] = torch.tensor(1.)
        elif case == 'boolean': state['step'] = True
        elif case == 'fraction': state['step'] = 2.5
        elif case == 'nan': state['step'] = float('nan')
        elif case == 'vector': state['step'] = torch.tensor([2.])
        elif case == 'sidecar': meta['latest.pt']['step'] = 3
        elif case == 'missing_sidecar': del meta['latest.pt']
        elif case == 'legacy_sidecar':
            del c['progress_version']
            meta['latest.pt']['step'] = 2.0
        elif case == 'bad_group': opt['param_groups'][0]['params'].pop()
        torch.save(c, snapshot)
        meta_path.write_text(json.dumps(meta))
        before = inventory(snapshot.parent)
        with pytest.raises(ValueError, match='reset_optimizer'):
            run(4, **OPTIONS)
        assert before == inventory(snapshot.parent), case


def test_zero_state_and_dormant_router(tiny, tmp_path):
    model, opt, sched, _, cfg = train._setup_run(tmp_path, tiny, config.MODEL_TINYSTORIES,
        'cpu', None, False, False, 4, .002, .0001, 1)
    train.save_checkpoint(tmp_path, 0, model, opt, sched, cfg)
    path = tmp_path / 'latest.pt'
    c = read(path)
    assert 'progress_version' not in c and not c['optimizer']['state']
    run(2, **OPTIONS)
    c = check_snapshot(tmp_path, 2)
    missing = [name for i, (name, _) in enumerate(model.named_parameters()) if i not in c['optimizer']['state']]
    assert missing and all(name.startswith('router.') for name in missing)
    for entry in c['optimizer']['state'].values():
        entry['step'] = 2
    torch.save(c, path)
    run(3, **OPTIONS)
    check_snapshot(tmp_path, 3)


def test_mid_warmup_resume(tiny, tmp_path):
    stop = [False]
    options = dict(OPTIONS, warmup_steps=3)
    for metrics in train.run_training('fixture', config.MODEL_TINYSTORIES, 1, 5,
                                      stop_flag=stop, **options):
        stop[0] = True
    check_snapshot(tmp_path, 1)
    rows = run(5, **options)
    assert [m['step'] for m in rows] == [2, 3, 4, 5]
    assert rows[0]['lr'] == pytest.approx(.002)
    check_snapshot(tmp_path, 5)


@pytest.mark.parametrize('kind', [train.AdamW, train.SequentialLR])
def test_load_failure_is_not_a_silent_reset(snapshot, monkeypatch, kind):
    before = inventory(snapshot.parent)

    def fail(*args, **kw):
        raise RuntimeError('injected load error')

    monkeypatch.setattr(kind, 'load_state_dict', fail)
    monkeypatch.setattr(train, 'build_log_path', forbidden)
    monkeypatch.setattr(train, 'DatasetRepository', forbidden)
    with pytest.raises(ValueError, match='injected load error.*reset_optimizer'):
        run(4, **OPTIONS)
    assert inventory(snapshot.parent) == before
