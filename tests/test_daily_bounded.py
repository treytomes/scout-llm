"""#31: synthetic DailyDialog grouping, payload limits and sampling."""
from pathlib import Path

import datasets as hf
import pytest

from corpus.normalizers.daily_dialog_normalizer import DailyDialogNormalizer

LIMIT = 1 << 20


def turn(key, text):
    return {'dialog_id': key, 'utterance': text}


def interleaved(count):
    yield turn(0, 'too short')
    yield turn(-1, 'only one turn')
    for _ in range(100):
        for bad in ('', 'two words', 'a bad >> turn', 'word ' * 121):
            yield turn(0, bad)
    for step in range(4):
        for key in range(count - 1, -1, -1):
            yield turn(key, f'group {key} step {step} .')


def expected(key):
    lines = [f'[{speaker}] group {key} step {step}.'
             for step, speaker in enumerate(('Trey', 'Scout', 'Trey', 'Scout'))]
    return {'source': 'DailyDialog', 'chunk': '\n'.join(lines) + '\n</s>'}


def test_full_disk_result():
    result = DailyDialogNormalizer().normalize_dataset(hf.Dataset.from_list(list(interleaved(3))))
    assert list(result) == [expected(i) for i in (2, 1, 0)]
    assert result.cache_files and Path(result.cache_files[0]['filename']).is_file()


def test_group_overflow_before_min_turns():
    rows = [turn(7, 'é' * ((LIMIT - 4) // 2) + ' a b'), turn(7, 'a b c')]
    with pytest.raises(ValueError, match=r'7.*1048581.*1048576'):
        DailyDialogNormalizer().normalize_dataset(hf.Dataset.from_list(rows))


def test_raw_limit_before_filtering():
    normalizer = DailyDialogNormalizer()
    assert list(normalizer.iter_rows([turn(3, ' ' * LIMIT)])) == []
    assert normalizer.peak_active_groups == 0
    with pytest.raises(ValueError, match=r'row 0.*1048577.*1048576'):
        list(normalizer.iter_rows([turn(3, ' ' * (LIMIT + 1))]))


def test_rendered_payload_includes_source_tags_and_eos():
    rows = [turn(9, 'a b c')] * 4
    n = DailyDialogNormalizer()
    base = next(n.iter_rows(rows))
    padding = LIMIT - sum(len(s.encode()) for s in base.values())
    rows[0] = turn(9, 'a b c' + 'x' * padding)
    assert sum(len(s.encode()) for s in next(n.iter_rows(rows)).values()) == LIMIT
    rows[0]['utterance'] += 'x'
    with pytest.raises(ValueError, match=r'9.*1048577.*1048576'):
        list(n.iter_rows(rows))


@pytest.fixture
def sample(tmp_path, monkeypatch):
    from scripts import sample_normalize as script
    monkeypatch.setattr(script, 'OUT_DIR', tmp_path)
    return script


@pytest.mark.parametrize('count', [0, 3, 53])
def test_sample_first_surviving_order(count, sample, monkeypatch):
    monkeypatch.setattr(hf, 'load_from_disk', lambda _: interleaved(count))
    monkeypatch.setattr(DailyDialogNormalizer, 'normalize_dataset',
                        lambda *_: pytest.fail('sample built a full dataset'))
    rendered = []
    original = DailyDialogNormalizer.iter_rows

    def counted(self, data):
        for row in original(self, data):
            rendered.append(row)
            yield row
        assert self.peak_active_groups == int(count > 0)

    monkeypatch.setattr(DailyDialogNormalizer, 'iter_rows', counted)
    sample.sample_daily_dialog()
    wanted = [expected(i) for i in range(count - 1, -1, -1)][:50]
    assert rendered == wanted
    assert (sample.OUT_DIR / 'daily_dialog_sample.txt').read_text() == ''.join(
        f"# row {i}\n{row['chunk']}\n\n" for i, row in enumerate(wanted))


def test_failed_sample_preserves_previous_output(sample, monkeypatch):
    path = sample.OUT_DIR / 'daily_dialog_sample.txt'
    path.write_text('prior')
    rows = [*interleaved(1), turn(9, 'a b ' + 'x' * (LIMIT - 19)), *[turn(9, 'a b c')] * 3]
    monkeypatch.setattr(hf, 'load_from_disk', lambda _: iter(rows))
    with pytest.raises(ValueError, match='1048576'):
        sample.sample_daily_dialog()
    assert path.read_text() == 'prior'
    assert list(sample.OUT_DIR.iterdir()) == [path]


def test_late_vocative_applies_to_earlier_turns_and_rejects_do_not_count():
    rows = [turn('id', text) for text in (
        'I saw Jim yesterday .', 'not enough', 'I heard that story .',
        'no >> thanks', 'Hey Jim , are you there ?', 'I am here .')]
    assert list(DailyDialogNormalizer().iter_rows(rows)) == [{
        'source': 'DailyDialog',
        'chunk': ('[Trey] I saw Scout yesterday.\n[Scout] I heard that story.\n'
                  '[Trey] Hey Scout, are you there?\n[Scout] I am here.\n</s>'),
    }]


@pytest.mark.parametrize('count', [100, 1000])
def test_peak_single_active_group(count):
    normalizer = DailyDialogNormalizer()
    for row, key in zip(normalizer.iter_rows(interleaved(count)), range(count - 1, -1, -1), strict=True):
        assert row == expected(key)
    assert normalizer.peak_active_groups == 1
