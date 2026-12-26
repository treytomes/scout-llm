"""#66: calibrated scores belong to exact texts and recorded scoring methods."""
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import voice_calibration_train as cli


@pytest.fixture
def score(tmp_path, monkeypatch):
    cache = tmp_path / 'scores.json'
    monkeypatch.setattr(cli, 'SCORES_CACHE', cache)
    client = Mock()
    client.return_value.chat.return_value = '{"score":7,"reason":"valid"}'
    monkeypatch.setattr(cli, 'OllamaClient', client)
    def run(texts, *, regex=True, model=None, reuse=True):
        return cli.score_corpus([{'text': x} for x in texts], SimpleNamespace(model=model),
                                regex_only=regex, use_cached=reuse, verbose=False)
    run.cache = cache
    run.client = client
    return run


def test_control_no_client(score):
    initial = score(['A', 'B'])
    before = score.cache.read_bytes()
    assert score(['A', 'B'], regex=False) == initial
    score.client.assert_not_called()
    assert score.cache.read_bytes() == before


@pytest.mark.parametrize('changed', [['B','A'], ['C','A'], ['A ', 'B'], ['A', 'B\n']])
def test_drift_refused_until_explicit_rescore(score, changed, monkeypatch):
    judge = Mock(side_effect=lambda text: {'A':9,'B':2,'C':5}[text.strip()])
    monkeypatch.setattr(cli, '_score_with_regex', judge)
    score(['A','B'])
    before = score.cache.read_bytes()
    judge.reset_mock()
    with pytest.raises(ValueError, match='--no-cache'):
        score(changed)
    judge.assert_not_called()
    assert score.cache.read_bytes() == before
    updated = score(changed, reuse=False)
    for value, i, reason in updated:
        assert value == {'A':9,'B':2,'C':5}[changed[i].strip()]
    backup = score.cache.parent / 'scores.json.backups' / (sha256(before).hexdigest()+'.json')
    assert backup.read_bytes() == before


@pytest.mark.parametrize('provider', ['regex','ollama'])
def test_duplicate_text_per_index_and_private_diagnostic(score, provider):
    text = 'sensitive-dialogue'
    score([text,text], regex=provider=='regex', model='judge')
    cache = json.loads(score.cache.read_bytes())
    assert cache['0']['text_sha256'] == cache['1']['text_sha256'] == sha256(text.encode()).hexdigest()
    del cache['0']
    cache['1']['scorer_sha256'] = '0'*64
    score.cache.write_text(json.dumps(cache))
    score.client.reset_mock()
    with pytest.raises(ValueError) as exc:
        score([text,text], regex=False, model='judge')
    assert text not in str(exc.value) and '1' in str(exc.value)
    score.client.assert_not_called()
    assert json.loads(score.cache.read_bytes()) == cache


@pytest.mark.parametrize('field', ['SCORING_SYSTEM', 'SCORING_USER', 'SCORING_OPTIONS', 'PARSER_VERSION', 'SCALE_VERSION'])
def test_model_rubric_drift_before_mode_switch(score, monkeypatch, field):
    score(['A'], regex=False, model='judge')
    before = score.cache.read_bytes()
    monkeypatch.setattr(cli, field, {'temperature': .2, 'num_predict': 100} if field == 'SCORING_OPTIONS' else 'changed')
    with pytest.raises(ValueError, match='--no-cache'):
        score(['A'], regex=True)
    assert score.cache.read_bytes() == before


def test_full_text_beyond_prompt_limit(score):
    prefix = 'X'*3000
    score([prefix+'a'], regex=False, model='judge')
    with pytest.raises(ValueError):
        score([prefix+'b'], regex=False, model='judge')
    assert score.client.return_value.chat.call_count == 1


def test_regex_version_not_model(score, monkeypatch):
    score(['A'])
    monkeypatch.setattr(cli, 'SCORING_SYSTEM', 'different')
    score(['A'], regex=False, model='different')
    score.client.assert_not_called()
    monkeypatch.setattr(cli, 'REGEX_VERSION', 'changed')
    with pytest.raises(ValueError):
        score(['A'])


def test_model_switch_then_regex(score):
    for model in ['first', 'second']:
        score(['A'], regex=False, model=model)
        assert json.loads(score.cache.read_bytes())['0']['model'] == model
    assert score.client.call_count == 2
    score(['A'])
    entry = json.loads(score.cache.read_bytes())['0']
    assert entry['provider']=='regex' and 'model' not in entry
    assert score.client.call_count == 2


@pytest.mark.parametrize('fault', ['text', 'order', 'cache', 'rubric'])
def test_drift_while_scoring(score, monkeypatch, fault):
    data = [{'text':'A'}, {'text':'B'}]
    score.cache.write_bytes(b'{}')
    def drift(text):
        if text == 'B':
            if fault == 'text':
                data[0]['text'] = 'C'
            elif fault == 'order':
                data.reverse()
            elif fault == 'cache':
                score.cache.write_bytes(b'{"8":{}}')
            else:
                monkeypatch.setattr(cli, 'REGEX_VERSION', 'changed')
        return 7
    monkeypatch.setattr(cli, '_score_with_regex', drift)
    with pytest.raises(ValueError):
        cli.score_corpus(data, SimpleNamespace(model=None), regex_only=True)
    assert score.cache.read_bytes() == (b'{"8":{}}' if fault == 'cache' else b'{}')


def test_legacy_and_mixed_are_conflicts(score):
    score(['A'])
    cache = json.loads(score.cache.read_bytes())
    cache['1'] = {'score': 9, 'reason': 'legacy'}
    score.cache.write_text(json.dumps(cache))
    with pytest.raises(ValueError, match='--no-cache'):
        score(['A','B'])
    assert json.loads(score.cache.read_bytes()) == cache
    score(['A','B'], reuse=False)
    assert all('text_sha256' in v for v in json.loads(score.cache.read_bytes()).values())


def test_live_conflict_stops_before_filter_or_training(tmp_path, monkeypatch, capsys):
    import sys
    import datasets as hf
    import config
    from train import train
    monkeypatch.setattr(cli, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', tmp_path / 'checkpoints')
    monkeypatch.setattr(train, 'check_calibration_source', Mock())
    monkeypatch.setattr(sys, 'argv', ['calibration', '--regex-only'])
    data = tmp_path / 'data/datasets'
    hf.Dataset.from_dict({'text':['private-test-dialogue'] * 50}).save_to_disk(data / 'tinystories_dialogue/raw/train')
    cache = data / 'tinystories_dialogue/voice_scores.json'
    monkeypatch.setattr(cli, 'SCORES_CACHE', cache)
    cache.write_bytes(b'{"49":{"score":9,"reason":"legacy"}}')
    for name in ('score_dialogue', 'filter_corpus', 'prepare_dataset', 'run_calibration_training'):
        monkeypatch.setattr(cli, name, Mock(side_effect=AssertionError('unexpected downstream call')))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and train.check_calibration_source.call_count == 1
    error = capsys.readouterr().err
    assert '49' in error and 'private-test-dialogue' not in error
    assert cache.read_bytes() == b'{"49":{"score":9,"reason":"legacy"}}'
    assert not (data / 'voice_calibration').exists()
