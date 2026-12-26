"""Scout #4 AC-4: exercise calibration CLI with temporary scores and fake dialogues."""
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import voice_calibration_train as calibration

LEGACY = {'score': 10, 'reason': 'old score'}
REGEX = {'score': 1, 'reason': 'regex', 'provider': 'regex'}
MODEL = {'score': 8.5, 'reason': 'specific', 'provider': 'ollama', 'model': 'judge'}
OTHER = dict(MODEL, model='other')


def bound(index, entry):
    text = f'[Trey] {index}\n[Scout] I wonder.'
    return dict(entry, text_sha256=sha256(text.encode()).hexdigest(),
                scorer_sha256=calibration.scorer_digest(entry['provider'], entry.get('model')))


@pytest.fixture
def run(tmp_path, monkeypatch):
    for key in ('SCOUT_OLLAMA_MODEL', 'SCOUT_OLLAMA_URL'):
        monkeypatch.delenv(key, raising=False)
    cache = tmp_path / 'scores.json'
    monkeypatch.setattr(calibration, 'SCORES_CACHE', cache)
    client = Mock()
    client.return_value.chat.return_value = '{"score": 8.5, "reason": "specific"}'
    monkeypatch.setattr(calibration, 'OllamaClient', client)
    for name in ('prepare_dataset', 'run_calibration_training'):
        monkeypatch.setattr(calibration, name, Mock(side_effect=AssertionError("unexpected training or preparation")))

    def invoke(entries, *flags, n=1):
        if entries is not None:
            cache.write_text(json.dumps(entries))
        rows = [{'text': f'[Trey] {i}\n[Scout] I wonder.'} for i in range(n)]
        invoke.rows = rows
        dataset = MockDataset(rows)
        dataset.select = Mock(side_effect=lambda indices: [rows[i] for i in indices])
        invoke.select = dataset.select
        invoke.load = Mock(return_value=dataset)
        monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_from_disk=invoke.load, Dataset=MockDataset))
        monkeypatch.setattr(sys, 'argv', ['calibration', '--dry-run', *flags])
        calibration.main()
        return json.loads(cache.read_text())

    invoke.cache = cache
    invoke.client = client
    invoke.chat = client.return_value.chat
    return invoke


class MockDataset(list):
    pass


def test_complete_cache_without_model_and_filtering(run, capsys):
    entries = {str(i): bound(i, dict(REGEX, score=v)) for i, v in enumerate([1, 10, 6, 5])}
    assert run(entries, '--top-pct', '0.75', n=4) == entries
    assert run.cache.read_text() == json.dumps(entries)
    run.client.assert_not_called()
    run.select.assert_called_once_with([1, 2])
    output = capsys.readouterr().out.lower()
    assert 'legacy/unknown' not in output and 'regex: 4' in output
    run(entries, '--top-pct', '0.25', n=4)
    run.select.assert_called_once_with([1])


@pytest.mark.parametrize('entries,flags', [({'0': REGEX}, []), ({'0': MODEL, '1': LEGACY}, []),
                                           ({'0': LEGACY, '1': REGEX}, ['--no-cache']), (None, [])])
def test_missing_model_before_scoring_or_writes(run, entries, flags, capsys, monkeypatch):
    if entries and not flags:
        entries = {key: bound(key, entry if 'provider' in entry else REGEX) for key, entry in entries.items()}
    monkeypatch.setattr(calibration, '_score_with_regex', Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        run(entries, *flags, n=2)
    assert error.value.code == 2 and 'model' in capsys.readouterr().err.lower()
    run.chat.assert_not_called()
    if entries is None:
        assert not run.cache.exists()
    else:
        assert run.cache.read_text() == json.dumps(entries)


def test_only_nonmatching_model_rescored_no_startup_probe(run, monkeypatch):
    monkeypatch.setenv('SCOUT_OLLAMA_MODEL', 'judge')
    entries = {'0': bound(0, REGEX), '1': bound(1, REGEX), '2': bound(2, MODEL),
               '3': bound(3, OTHER), '90': OTHER}
    assert run(entries, '--concurrency', '1', n=4) == {**entries, '3': bound(3, MODEL)}
    run.client.assert_called_once()
    assert run.client.call_args.args[0].model == 'judge'
    run.chat.assert_called_once_with(calibration.SCORING_SYSTEM,
                                     calibration.SCORING_USER.format(dialogue=run.rows[3]['text']),
                                     temperature=0.1, num_predict=100)


def test_matching_cache_skips_initialization(run):
    assert run({'0': bound(0, MODEL)}, '--model', 'judge') == {'0': bound(0, MODEL)}
    run.client.assert_not_called()


def test_regex_only_reuses_bound_regex_not_model(run):
    entries = {'0': bound(0, REGEX), '1': bound(1, REGEX), '2': bound(2, MODEL), '9': OTHER}
    assert run(entries, '--regex-only', '--model', 'judge', n=3) == {**entries, '2': bound(2, dict(REGEX, score=10))}
    run.client.assert_not_called()


@pytest.mark.parametrize('flags,expected', [(['--regex-only'], dict(REGEX, score=10)), (['--model', 'judge'], MODEL)])
def test_no_cache_rescores_selected_only(run, flags, expected):
    assert run({'0': LEGACY, '7': OTHER}, '--no-cache', *flags) == {'0': bound(0, expected), '7': OTHER}
    if '--regex-only' in flags:
        run.client.assert_not_called()
    else:
        run.chat.assert_called_once()


@pytest.mark.parametrize('score', [None, False, True, '8', 0, 10.01])
def test_invalid_cache_is_rescored(run, score):
    assert run({'0': bound(0, dict(MODEL, score=score))}, '--model', 'judge') == {'0': bound(0, MODEL)}
    run.chat.assert_called_once()


@pytest.mark.parametrize('response', ['not JSON', '{"score":8}', '{"score":8 garbage}', '{"score":true}', '{"score":11}',
                                      '{"score":NaN}', '[]', '{"score":0}', None])
def test_invalid_judgments_and_client_errors_fall_back_visibly(run, response, capsys):
    if response is None:
        run.chat.side_effect = calibration.OllamaError('transport failed')
    else:
        run.chat.return_value = response
    entry = run(None, '--model', 'judge')['0']
    assert entry == bound(0, dict(REGEX, score=10, reason=entry['reason']))
    assert 'fallback' in entry['reason'].lower()
    output = capsys.readouterr()
    assert 'regex fallback' in (output.out + output.err).lower()


@pytest.mark.parametrize('flags', [('--concurrency', '2'), ('--model', ' '), ('--timeout', 'nan')])
def test_validation_precedes_cache_even_in_regex_mode(run, flags, monkeypatch, capsys):
    monkeypatch.setenv('SCOUT_OLLAMA_MODEL', 'judge')
    with pytest.raises(SystemExit) as error:
        run({'0': LEGACY}, '--regex-only', *flags)
    assert error.value.code == 2 and flags[0][2:] in capsys.readouterr().err.lower()
    run.load.assert_not_called()
    run.client.assert_not_called()


def test_dry_run_stops_even_when_enough_dialogues_pass(run):
    entries = {str(i): bound(i, dict(REGEX, score=10)) for i in range(50)}
    assert run(entries, '--top-pct', '1', n=50) == entries
    run.select.assert_called_once_with(list(range(50)))
    run.client.assert_not_called()


def test_interrupted_rescore_does_not_erase_old_scores(run):
    entries = {'0': OTHER, '1': LEGACY}
    run.chat.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run(entries, '--no-cache', '--model', 'judge')
    assert run.cache.read_text() == json.dumps(entries)


@pytest.mark.parametrize('score', [float('nan'), float('inf')])
def test_malformed_json_scores_never_overwritten(run, score):
    entries = {'0': dict(LEGACY, score=score)}
    with pytest.raises(SystemExit) as exc:
        run(entries, '--no-cache', '--model', 'judge')
    assert exc.value.code == 2 and run.cache.read_text() == json.dumps(entries)
    run.client.assert_not_called()


@pytest.mark.parametrize('flags', [(), ('--regex-only',), ('--model', 'judge')])
def test_unbound_complete_cache_requires_explicit_rescore(run, flags, capsys):
    entries = {'0': LEGACY, '1': REGEX, '2': MODEL}
    with pytest.raises(SystemExit) as exc:
        run(entries, *flags, n=3)
    assert exc.value.code == 2 and run.cache.read_text() == json.dumps(entries)
    error = capsys.readouterr().err
    assert '--no-cache' in error and '[0, 1, 2]' in error and 'I wonder' not in error
    run.client.assert_not_called()
    run.select.assert_not_called()
