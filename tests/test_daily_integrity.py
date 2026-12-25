"""#32 AC-1: synthetic conversations only, no downloads or tokenizer."""
import logging

import datasets as hf
import pytest

from corpus.models.dataset import Dataset
from corpus.normalizers.daily_dialog_normalizer import DailyDialogNormalizer
from scripts import sample_normalize as sample


def turn(key, text):
    return {'dialog_id': key, 'utterance': text}


def intact(key):
    return [turn(key, f'original turn {i} .') for i in range(5)]


@pytest.mark.parametrize('position', [0, 1, 4])
@pytest.mark.parametrize('bad', ['OK', 'word ' * 121, 'no >> thanks'])
def test_never_bridge_failed_turn(position, bad):
    rows = intact('id')
    rows[position]['utterance'] = bad
    assert list(DailyDialogNormalizer().iter_rows(rows)) == []


def test_typed_ids_and_exact_odd_pairs(monkeypatch):
    import config
    monkeypatch.setattr(config, 'USER_NAME', 'U')
    monkeypatch.setattr(config, 'MODEL_NAME', 'M')
    rows = [*intact(1), *intact('1'), turn(1, 'no'), *intact(2**80)]
    expected = {'source': 'DailyDialog', 'chunk': (
        '[U] original turn 0.\n[M] original turn 1.\n[U] original turn 2.\n'
        '[M] original turn 3.\n[U] original turn 4.\n</s>')}
    assert list(DailyDialogNormalizer().iter_rows(rows)) == [expected, expected]


@pytest.mark.parametrize('invalid', [
    {'utterance': 'OK'}, *(turn(key, 'OK') for key in (None, True, 1.0, ' ', [], {})),
    {'dialog_id': 1}, turn(1, None), turn(1, 3),
])
def test_invalid_row_fails_even_after_rejection(invalid):
    with pytest.raises(ValueError, match=r'train.*row 1.*(dialog_id|utterance)'):
        list(DailyDialogNormalizer().iter_rows([turn(1, 'OK'), invalid]))


def test_group_bound_still_applies_after_rejection():
    rows = [turn(7, 'OK'), turn(7, 'a b ' + 'x' * (2**20 - 4)), turn(7, 'a b c')]
    with pytest.raises(ValueError, match=r'train.*row 2.*1048581.*1048576'):
        list(DailyDialogNormalizer().iter_rows(rows))


def test_full_and_sample_complete_index(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    rows = [turn(i, f'group {i} turn {t}') for t in range(4) for i in range(53)]
    rows += [turn(0, 'PRIVATE >>'), turn(0, 'PRIVATE bad >> turn'),
             turn(2, 'PRIVATE bad >> turn'), turn(2, 'OK'), turn(53, 'only one turn')]
    train = hf.Dataset.from_list(rows)
    validation = hf.Dataset.from_list(intact(0))
    monkeypatch.setattr(Dataset, '_root', tmp_path)
    from corpus.dataset_repository import DatasetRepository
    registry = tmp_path / 'datasets.json'
    registry.write_text('{"talk":{"normalizer":"DailyDialogNormalizer"}}')
    monkeypatch.setattr(DatasetRepository, '_dataset_file', registry)
    ds = Dataset('talk', 'DailyDialogNormalizer')
    hf.DatasetDict(train=train, validation=validation).save_to_disk(ds.path / 'raw')
    n = DailyDialogNormalizer()
    ds.normalize(n)
    chunks = ds.get_normalized()['chunk']
    assert [chunk.splitlines()[0] for chunk in chunks] == [
        f'[Trey] group {i} turn 0' for i in range(53) if i not in (0, 2)]
    assert len(ds.get_normalized('validation')) == 1
    assert n.peak_active_groups == 1
    summary = 'DailyDialog train: total=54 accepted=51 rejected=3 length=1 garbage=1 too_few=1 old_eligible=53'
    assert summary in caplog.text
    assert 'DailyDialog validation: total=1 accepted=1 rejected=0' in caplog.text
    assert 'PRIVATE' not in caplog.text
    caplog.clear()
    monkeypatch.setattr(sample, 'OUT_DIR', tmp_path)
    monkeypatch.setattr(sample, 'DAILYDIALOG_RAW', ds.path / 'raw')
    assert sample.sample_daily_dialog() == 50
    assert (tmp_path / 'daily_dialog_sample.txt').read_text() == ''.join(
        f'# row {i}\n{chunk}\n\n' for i, chunk in enumerate(chunks[:50]))
    assert summary in caplog.text and 'PRIVATE' not in caplog.text


def test_late_schema_failure_preserves_sample(tmp_path, monkeypatch):
    path = tmp_path / 'daily_dialog_sample.txt'
    path.write_text('prior')
    monkeypatch.setattr(sample, 'OUT_DIR', tmp_path)
    rows = [row for i in range(51) for row in intact(i)] + [{'dialog_id': 0}]
    monkeypatch.setattr(hf, 'load_from_disk', lambda _: rows)
    with pytest.raises(ValueError, match='train.*row 255.*utterance'):
        sample.sample_daily_dialog()
    assert path.read_text() == 'prior'
    assert list(tmp_path.iterdir()) == [path]


def test_invalidated_groups_retain_counts_not_text(tmp_path):
    from contextlib import closing
    import sqlite3
    from corpus.normalizers.daily_dialog_normalizer import _index

    rows = [turn('id', text) for text in (
        'I saw Jim yesterday .', 'not enough', 'I heard that story .',
        'no >> thanks', 'Hey Jim , are you there ?', 'I am here .')]
    rows.append(turn('short', 'only one turn'))
    with closing(sqlite3.connect(tmp_path / 'index.db')) as db:
        _index(db, rows, 'train')
        assert db.execute('SELECT reason, survivors FROM dialogs ORDER BY first_row').fetchall() == [
            ('length', 4), ('too_few', 1)]
        assert db.execute('SELECT count(*) FROM utterances').fetchone() == (0,)
