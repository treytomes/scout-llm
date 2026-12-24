"""Exercise Scout's training entry point without network, user data or production weights."""
import json
from types import SimpleNamespace

import pytest
import torch

import config
from corpus.models import packed_chunk_dataset
from model import loader
from model.model import ScoutModel
from train import train


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    cfg = dict(dim=16, layer=2, heads=2, dropout=0.15, mlp_ratio=2, block_size=8)
    token = SimpleNamespace(vocab_size=24, get_vocab=lambda: {str(i): i for i in range(24)},
                            all_special_ids=[0, 1, 23], eos_token_id=23, name_or_path=config.TOKENIZER_NAME)
    for k, v in dict(MODEL_TINYSTORIES=cfg, MODEL_CONVERSATIONAL=dict(cfg, layer=1, dropout=0.1),
                     BLOCK_SIZE=8, CHECKPOINT_DIR=tmp_path, TRAINING_LOG_DIR=tmp_path,
                     NUM_WORKERS=0, LOG_INTERVAL=1, SAVE_INTERVAL=2).items():
        monkeypatch.setattr(config, k, v)
    for mod in (train, loader, packed_chunk_dataset):
        monkeypatch.setattr(mod, 'load_tokenizer', lambda: token)
    data = SimpleNamespace(is_tokenized=lambda: True, get_split_names=lambda: ['train', 'validation'],
                           get_tokenized=lambda split: [{'tokens': list(range(8))}] * 2)
    info = SimpleNamespace(normalizer='TinyStoriesNormalizer')
    monkeypatch.setattr(train, 'DatasetRepository', lambda: SimpleNamespace(
        get_dataset=lambda _: data, load_dataset_info=lambda _: info))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    compile_model = torch.compile
    monkeypatch.setattr(torch, 'compile', lambda m: compile_model(m, backend='eager'))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(89)
        try:
            yield token
        finally:
            torch.set_num_threads(threads)


def run(steps, reset=False, preset=None, **options):
    return list(train.run_training('fixture', preset or config.MODEL_TINYSTORIES,
                                   1, steps, reset_optimizer=reset, **options))


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


@pytest.mark.parametrize('broken', [False, True])
def test_validation_restores_every_mode_even_on_failure(tiny, broken):
    model = ScoutModel(tiny.vocab_size, config.MODEL_TINYSTORIES)
    model.add_module(config.MODEL_CONVERSATIONAL)
    model.train()
    model.expert_modules[0].eval()
    model.language.eval()
    model.router.eval()
    before = [m.training for m in model.modules()]

    def batches():
        assert not any(m.training for m in model.modules())
        if broken:
            raise RuntimeError('bad fixture')
        yield {'input_ids': torch.tensor([[1, 2]]), 'labels': torch.tensor([[2, 3]])}

    if broken:
        with pytest.raises(RuntimeError, match='bad fixture'):
            train.validation_loss(model, batches(), torch.device('cpu'))
    else:
        assert train.validation_loss(model, batches(), torch.device('cpu')) > 0
    assert [m.training for m in model.modules()] == before


def test_phase0_saves_provenance_and_stays_trainable(tiny, tmp_path):
    run(2, warmup_steps=1)
    latest = tmp_path / 'latest.pt'
    saved = read(latest)
    assert saved['config'].get('provenance') == 'rebuild-v1'
    assert saved['config']['module_configs'] == [config.MODEL_TINYSTORIES]
    assert saved['config']['frozen_modules'] == []
    run(1, reset=True, warmup_steps=1)
    reset = read(latest)
    assert reset['step'] == 1 and reset['config']['provenance'] == 'rebuild-v1'
    assert not torch.equal(saved['model']['_orig_mod.language.emb.weight'],
                           reset['model']['_orig_mod.language.emb.weight'])


def test_legacy_resave_cannot_manufacture_eligibility(tiny, tmp_path):
    model = ScoutModel(tiny.vocab_size, config.MODEL_TINYSTORIES)
    latest = tmp_path / 'latest.pt'
    torch.save({'model': model.state_dict(), 'step': 4, 'config': {'phase': 0}}, latest)
    run(1, reset=True, warmup_steps=1)
    assert read(latest)['config'].get('provenance') == 'legacy'


def prepare_fixture(tiny, tmp_path):
    from scripts import phase_transition
    from unittest.mock import patch
    run(2, warmup_steps=1)
    latest = tmp_path / 'latest.pt'
    original = latest.read_bytes()
    with patch.object(phase_transition, 'load_tokenizer', return_value=tiny):
        phase_transition.main([])
        assert latest.read_bytes() == original == (tmp_path / 'phase0_reference.pt').read_bytes()
        phase_transition.main(['--activate'])
    assert latest.read_bytes() == (tmp_path / 'phase1_start.pt').read_bytes()
    return latest


def test_rejects_before_logging_or_dataset_access(tiny, tmp_path, monkeypatch):
    latest = prepare_fixture(tiny, tmp_path)
    monkeypatch.setattr(train, 'build_log_path', lambda: pytest.fail('created log before preflight'))
    monkeypatch.setattr(train, 'DatasetRepository', lambda: pytest.fail('accessed data before preflight'))
    for options in ({}, {'reset': True, 'freeze_modules': [1]}):
        with pytest.raises((ValueError, RuntimeError)):
            run(2, **options)
    metadata = tmp_path / 'metadata.json'
    state = json.loads(metadata.read_text())
    state['latest.pt']['phase'] = 0
    metadata.write_text(json.dumps(state))
    with pytest.raises((ValueError, RuntimeError)):
        run(2, reset=True)
    latest.unlink()
    with pytest.raises((ValueError, RuntimeError)):
        run(2, reset=True)


def test_real_transition_training_and_resume(tiny, tmp_path):
    from train.foundation import strict_model
    latest = prepare_fixture(tiny, tmp_path)
    reference = tmp_path / 'phase0_reference.pt'
    start = tmp_path / 'phase1_start.pt'
    originals = [p.read_bytes() for p in (reference, start)]
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    base = strict_model(read(reference), tiny, 0).eval()
    expected = base(ids).detach()

    def probe(path):
        checkpoint = read(path)
        model = strict_model(checkpoint, tiny, 1).eval()
        assert len(model.expert_modules[0].blocks) == 2
        assert len(model.expert_modules[1].blocks) == 1
        torch.testing.assert_close(model(ids, skip_modules={1}), expected, rtol=1e-5, atol=1e-6)
        assert model.language.head.weight is model.language.emb.weight
        for name, p in base.named_parameters():
            if not name.startswith('router.'):
                assert torch.equal(p, model.get_parameter(name))
        return model(ids).detach(), [p.detach().clone() for p in model.expert_modules[1].parameters()]

    before, initial = probe(start)
    metrics = run(5, reset=True, preset=config.MODEL_CONVERSATIONAL, warmup_steps=2, lr=0.005)
    assert [row['step'] for row in metrics] == list(range(1, 6))
    after, first = probe(latest)
    assert not torch.equal(before, after)
    assert any(not torch.equal(a, b) for a, b in zip(initial, first))
    sidecar = json.loads((tmp_path / 'metadata.json').read_text())
    for step in (2, 4, 5):
        path = tmp_path / f'model_p1_{step}.pt'
        saved = read(path)
        assert step == sidecar[path.name]['step'] == saved['step'] == saved['scheduler']['last_epoch']
        assert {int(state['step']) for state in saved['optimizer']['state'].values()} == {step}
        probe(path)
    assert sidecar['latest.pt']['step'] == 5
    resumed = run(11, preset=config.MODEL_TINYSTORIES, warmup_steps=20, lr=0.9)
    assert [row['step'] for row in resumed] == list(range(6, 12))
    assert resumed[4]['val_loss'] is not None
    _, second = probe(latest)
    assert any(not torch.equal(a, b) for a, b in zip(first, second))
    assert originals == [p.read_bytes() for p in (reference, start)]
    run(1, reset=True, warmup_steps=2)
    assert read(latest)['step'] == 1
    probe(latest)


def test_incomplete_rebuild_must_not_be_resaved(tiny, tmp_path):
    run(1, warmup_steps=1)
    latest = tmp_path / 'latest.pt'
    damaged = read(latest)
    del damaged['model']['_orig_mod.expert_modules.0.ln.weight']
    torch.save(damaged, latest)
    before = latest.read_bytes()
    with pytest.raises((ValueError, RuntimeError), match='missing|Missing'):
        run(1, reset=True, warmup_steps=1)
    assert latest.read_bytes() == before


@pytest.mark.parametrize('boundary,periodic', [(2, True), (3, False), (6, True), (7, False)])
def test_published_schedule_matches_continuous(tiny, tmp_path, monkeypatch, boundary, periodic):
    import shutil
    from train import publication
    latest = prepare_fixture(tiny, tmp_path)
    other = tmp_path / 'baseline'
    shutil.copytree(tmp_path, other)
    with monkeypatch.context() as m:
        m.setattr(config, 'CHECKPOINT_DIR', other)
        uninterrupted = run(10, reset=True, warmup_steps=4, lr=0.006)
    stop = [False]
    first = train.run_training('fixture', config.MODEL_CONVERSATIONAL, 1, 10,
                               reset_optimizer=True, warmup_steps=4, lr=0.006, stop_flag=stop)
    if periodic:
        publish = publication.publish

        class Saved(Exception):
            pass

        def stop_after_periodic(directory, filename, checkpoint):
            publish(directory, filename, checkpoint)
            if checkpoint['step'] == boundary:
                raise Saved

        with monkeypatch.context() as m:
            m.setattr(publication, 'publish', stop_after_periodic)
            with pytest.raises(Saved):
                list(first)
    else:
        for row in first:
            if row['step'] == boundary:
                stop[0] = True
    assert read(latest)['step'] == boundary
    resumed = run(10, warmup_steps=1, lr=0.07)
    assert [(r['step'], r['lr']) for r in resumed] == [
        (r['step'], r['lr']) for r in uninterrupted[boundary:]]


def test_phase0_context_can_grow_without_losing_provenance(tiny, tmp_path):
    run(1, preset=dict(config.MODEL_TINYSTORIES, block_size=4), warmup_steps=1)
    latest = tmp_path / 'latest.pt'
    assert read(latest)['config']['block_size'] == 4
    run(1, reset=True, warmup_steps=1)
    saved = read(latest)
    assert saved['config']['provenance'] == 'rebuild-v1'
    assert saved['config']['block_size'] == 8
    assert saved['model']['_orig_mod.expert_modules.0.blocks.0.attn.rope_cos'].size(0) == 8
