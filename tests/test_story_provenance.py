"""#67: real TinyStories entry point, synthetic stories and offline client only."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from src.convert_dialogue_corpus import load_dialogues
from tests.test_ollama_generators import generator, DIALOGUE

pytestmark = pytest.mark.parametrize('generator', ['tinystories'], indirect=True)


def files(root, index=0):
    text = root / f'dialogue_{index:05d}.txt'
    return text, text.with_suffix('.provenance.json')


def snapshot(root):
    return {p.relative_to(root): p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else None
            for p in root.rglob('*')}


def count(n):
    sys.argv[sys.argv.index('-n') + 1] = str(n)


def reset(g):
    g.OllamaClient.return_value.chat.reset_mock()
    g.random.choices = Mock(return_value=[0.85])


def refuse(g, root, capsys):
    reset(g)
    before = snapshot(root)
    with pytest.raises(SystemExit) as exc:
        g.main()
    assert exc.value.code != 0
    err = capsys.readouterr().err
    assert 'fresh' in err.lower() and '[Scout]' not in err and 'private-data' not in err
    assert snapshot(root) == before
    g.random.choices.assert_not_called()
    g.OllamaClient.return_value.chat.assert_not_called()


def test_unchanged_control(generator, tmp_path):
    g = generator
    g.main()
    before = snapshot(tmp_path)
    reset(g)
    g.main()
    g.OllamaClient.return_value.chat.assert_not_called()
    g.random.choices.assert_not_called()
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize('override', [False, True])
def test_late_legacy_conflict(generator, tmp_path, capsys, override):
    files(tmp_path, 1)[0].write_text('private-data')
    if override:
        sys.argv.append('--no-skip')
    refuse(generator, tmp_path, capsys)


@pytest.mark.parametrize('change', ['reverse','source','model','prompt','system','output','orphan','legacy',
                                    'header','index','temperature','extra','corrupt','softlink','hardlink','duplicate'])
def test_conflicts(generator, tmp_path, capsys, change, monkeypatch):
    g = generator
    g.main()
    text, proof = files(tmp_path, 1)
    if change == 'reverse':
        g.load_from_disk.return_value.reverse()
    elif change == 'source':
        g.load_from_disk.return_value[1]['chunk'] += ' '
    elif change == 'model':
        sys.argv[sys.argv.index('--model') + 1] = 'different'
    elif change in ('prompt','system'):
        monkeypatch.setattr(g, 'SYSTEM_PROMPT' if change == 'system' else 'USER_PROMPT_TEMPLATE', 'other {story}')
    elif change == 'output':
        text.write_bytes(text.read_bytes() + b'private-data')
    elif change == 'orphan':
        text.unlink()
    elif change == 'legacy':
        proof.unlink()
    elif change == 'corrupt':
        proof.write_bytes(b'{private-data')
    elif change == 'duplicate':
        proof.write_bytes(b'{"index":1,' + proof.read_bytes()[1:])
    elif change == 'softlink':
        other = text.rename(tmp_path / 'other')
        text.symlink_to(other)
    elif change == 'hardlink':
        (tmp_path / 'other').hardlink_to(proof)
    else:
        data = json.loads(proof.read_bytes())
        if change == 'header':
            text.write_bytes(b'# temperature=0.123\n\n' + DIALOGUE.encode())
            data['output_sha256'] = sha256(text.read_bytes()).hexdigest()
        else:
            data[change] = 0 if change == 'index' else 0.123
        proof.write_text(json.dumps(data))
    refuse(g, tmp_path, capsys)
    sys.argv.append('--no-skip')
    refuse(g, tmp_path, capsys)


def test_growth_repeats_and_converter(generator, tmp_path):
    g = generator
    g.load_from_disk.return_value = [{'chunk': 'same'}, {'chunk': 'same'}]
    count(1)
    g.main()
    first = [p.read_bytes() for p in files(tmp_path)]
    count(2)
    reset(g)
    other = DIALOGUE.replace('She shared.', 'Second answer.')
    g.OllamaClient.return_value.chat.return_value = other
    g.main()
    assert g.OllamaClient.return_value.chat.call_count == 1
    assert [p.read_bytes() for p in files(tmp_path)] == first
    records = [json.loads(files(tmp_path, i)[1].read_bytes()) for i in range(2)]
    assert [r['index'] for r in records] == [0, 1]
    assert all(r['source_sha256'] == sha256(b'same').hexdigest() for r in records)
    assert list(load_dialogues(tmp_path)) == [{'text': DIALOGUE}, {'text': other}]
    second = [p.read_bytes() for p in files(tmp_path, 1)]
    sys.argv.append('--no-skip')
    count(1)
    g.main()
    assert [p.read_bytes() for p in files(tmp_path, 1)] == second
    assert list(load_dialogues(tmp_path)) == [{'text': other}, {'text': other}]
    backups = [p.read_bytes() for p in (tmp_path / '.dialogue-backups').rglob('*') if p.is_file()]
    assert sorted(backups) == sorted(first)


def test_no_prior_writes_on_late_conflict(generator, tmp_path, capsys):
    g = generator
    g.main()
    for p in files(tmp_path):
        p.unlink()
    g.load_from_disk.return_value[1]['chunk'] = 'changed'
    refuse(g, tmp_path, capsys)


@pytest.mark.parametrize('drift', ['source','output','evidence'])
def test_drift_during_call(generator, tmp_path, drift):
    g = generator
    def change(*args):
        if drift == 'source':
            g.load_from_disk.return_value[0]['chunk'] = 'different'
        else:
            files(tmp_path)[int(drift == 'evidence')].write_bytes(b'keep')
        return DIALOGUE
    g.OllamaClient.return_value.chat.side_effect = change
    with pytest.raises(SystemExit):
        g.main()
    assert g.OllamaClient.return_value.chat.call_count == 1
    assert list(snapshot(tmp_path).values()) == ([] if drift == 'source' else [b'keep'])


@pytest.mark.parametrize('override', [False, True])
def test_partial_pair_is_not_reused(generator, tmp_path, monkeypatch, capsys, override):
    g = generator
    storage = g.provenance
    if override:
        g.main()
        old = [p.read_bytes() for p in files(tmp_path, 1)]
        sys.argv.append('--no-skip')
        g.OllamaClient.return_value.chat.return_value = DIALOGUE.replace('She shared.', 'Changed.')
    module, attr = (storage.os, 'replace') if override else (storage, 'rename_noreplace')
    original = getattr(module, attr)
    def interrupt(src, dst):
        if dst == files(tmp_path, 1)[1]:
            raise OSError('private-data')
        original(src, dst)
    with monkeypatch.context() as patch:
        patch.setattr(module, attr, interrupt)
        with pytest.raises(SystemExit):
            g.main()
    error = capsys.readouterr().err
    assert 'position 1' in error and '1 verified' in error and 'private-data' not in error
    assert all(p.exists() for p in files(tmp_path))
    if override:
        backups = [p.read_bytes() for p in (tmp_path / '.dialogue-backups').rglob('*') if p.is_file()]
        assert all(data in backups for data in old)
    refuse(g, tmp_path, capsys)
    count(1)
    if override:
        sys.argv.remove('--no-skip')
    g.main()
    g.OllamaClient.return_value.chat.assert_not_called()


def test_corrupt_backup_refuses_override(generator, tmp_path, capsys):
    g = generator
    reset(g)
    g.main()
    sys.argv.append('--no-skip')
    g.main()
    next((tmp_path / '.dialogue-backups').rglob('*.txt')).write_bytes(b'private-data')
    refuse(g, tmp_path, capsys)


def test_staged_reorder_refused(generator, tmp_path, monkeypatch):
    original = Path.write_bytes
    def damaged(self, data):
        return original(self, b'bad' if self.suffix == '.json' else data)
    monkeypatch.setattr(Path, 'write_bytes', damaged)
    with pytest.raises(SystemExit):
        generator.main()
    assert not list(tmp_path.iterdir())


def test_changed_sampling_and_no_draw(generator, tmp_path):
    g = generator
    reset(g)
    g.main()
    reset(g)
    with pytest.raises(g.provenance.StoryConflict):
        g.generate_corpus(tmp_path, 2, temp_weights=(.1,.8,.1), model='fixture', client=g.OllamaClient.return_value)
    g.random.choices.assert_not_called()
    g.OllamaClient.return_value.chat.assert_not_called()


def test_unreadable_later_evidence(generator, tmp_path, monkeypatch, capsys):
    g = generator
    g.main()
    files(tmp_path)[0].unlink()
    files(tmp_path)[1].unlink()
    read = g.provenance._read
    def fail(path):
        if path == files(tmp_path, 1)[1]:
            raise PermissionError('private-data')
        return read(path)
    monkeypatch.setattr(g.provenance, '_read', fail)
    refuse(g, tmp_path, capsys)


def test_backup_ready_before_inference(generator, tmp_path):
    g = generator
    count(1)
    g.main()
    old = [p.read_bytes() for p in files(tmp_path)]
    sys.argv.append('--no-skip')
    def verify(*args):
        backups = [p.read_bytes() for p in (tmp_path / '.dialogue-backups').rglob('*') if p.is_file()]
        assert sorted(backups) == sorted(old)
        return ''
    g.OllamaClient.return_value.chat.side_effect = verify
    g.main()
    assert [p.read_bytes() for p in files(tmp_path)] == old
