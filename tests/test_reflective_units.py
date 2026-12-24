"""#31: complete units and one streamed outcome per source position."""
import hashlib
import io
import json

import pytest

from corpus.models.packed_chunk_dataset import IGNORE_INDEX, PackedChunkDataset
from corpus.normalizers.meditations_normalizer import MeditationsNormalizer
from corpus.normalizers.reflective_text_normalizer import ReflectiveTextNormalizer
from corpus.normalizers.seneca_letters_normalizer import SenecaLettersNormalizer


class Characters:
    eos_token_id = 0
    vocab_size = 0x110000

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord, text))


def prose(length):
    return 'A' + 'b' * (length - 2) + '.'


def records(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def normalize(*texts, normalizer=None, tokenizer=None, split='train'):
    report, deferred = io.StringIO(), io.StringIO()
    rows = (normalizer or ReflectiveTextNormalizer()).iter_units(
        ({'text': text} for text in texts), dataset_name='fixture', split=split,
        tokenizer=tokenizer or Characters(), report=report, deferred=deferred)
    return list(rows), records(report), records(deferred)


def test_stalled_window_is_one_encode_and_all_targets_once():
    text = 'Alpha beta. ' * 1100

    class Guard(Characters):
        calls = 0

        def encode(self, value, *, add_special_tokens):
            self.calls += 1
            assert self.calls == 1, 'normalization revisited the same unit'
            return super().encode(value, add_special_tokens=add_special_tokens)

    tokenizer = Guard()
    rows, report, deferred = normalize(text, tokenizer=tokenizer)
    assert tokenizer.calls == 1
    assert [row['chunk'] for row in rows] == [text.strip()]
    assert [item['outcome'] for item in report] == ['accepted'] and not deferred
    ids = list(map(ord, rows[0]['chunk']))
    windows = PackedChunkDataset([{'tokens': ids}], 2048, tokenizer=tokenizer)
    targets = [v for window in windows for v in window['labels'].tolist() if v != IGNORE_INDEX]
    assert targets == ids[1:] + [tokenizer.eos_token_id]


def test_subclass_limits_and_intact_deferral():
    short, minimum, letter, long, maximum, over = map(prose, (63, 64, 2048, 2049, 16384, 16385))
    letters = 'source: synthetic\nI.\n' + '\n---\n'.join([short, minimum, letter, long])
    rows, report, deferred = normalize(letters, normalizer=SenecaLettersNormalizer())
    assert [r['chunk'] for r in rows] == [minimum, letter]
    assert [r['chunk'] for r in deferred] == [short, long]
    assert [r['outcome'] for r in report] == ['deferred', 'accepted', 'accepted', 'deferred']
    assert 'short' in report[0]['reason'] and '2048' in report[3]['reason']
    book = f'Intro\nTHE FIRST BOOK\nI. {long}[1]\nII. {maximum}\nIII. {over}\nAPPENDIX\nNoise'
    rows, report, deferred = normalize(book, normalizer=MeditationsNormalizer())
    assert [r['chunk'] for r in rows] == [long, maximum]
    assert [r['chunk'] for r in deferred] == [over]
    assert '16384' in report[-1]['reason']


def test_quality_and_source_positions_across_rows_and_splits():
    valid = 'Élan ' * 16 + 'fin.'
    units = ['HEADING', 'Note.', 'A' + 'b' * 70, 'Project Gutenberg ' + valid,
             'A' + '1' * 80 + '.', 'lower ' + valid, 'Aa ' * 70 + '.',
             'Embedded </s> ' + valid, 'Encoded \0 ' + valid, valid]
    text = '\n\n\n'.join(units)
    for split in ('train', 'test'):
        rows, report, deferred = normalize(text, valid, split=split)
        assert [(r['source_row_index'], r['unit_index']) for r in report] == [
            *((0, i) for i in range(len(units))), (1, 0)]
        assert [r['outcome'] for r in report] == ['skipped', 'deferred'] + ['rejected'] * 7 + ['accepted'] * 2
        for entry, reason in zip(report, ['empty', 'short', 'sentence boundary', 'boilerplate',
                                         'alpha', 'capital', 'word length', 'EOS', 'EOS']):
            assert reason in entry['reason']
        assert [r['chunk'] for r in deferred] == ['Note.']
        expected = []
        for i, j in [(0, 9), (1, 0)]:
            payload = json.dumps(['fixture', split, i, j, valid], ensure_ascii=False, separators=(',', ':'))
            expected.append(dict(source='unknown', chunk=valid, boundary_version='reflective-unit-v1',
                                 unit_id=hashlib.sha256(payload.encode()).hexdigest()))
        assert rows == expected


def test_cleaned_utf8_limit_precedes_encoding():
    exact = 'A' + 'é' * (2**19 - 1) + '.'
    over = 'B' + exact

    class Compact:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens and text == exact
            return [1] * 64

    rows, report, deferred = normalize(exact, over, tokenizer=Compact())
    assert [r['chunk'] for r in rows] == [exact]
    assert [r['chunk'] for r in deferred] == [over]
    assert '1048576' in report[1]['reason']


def test_raw_utf8_limit_before_cleanup():
    text = 'é' * (2**23)

    class Probe(ReflectiveTextNormalizer):
        def strip_document_noise(self, value):
            assert value == text
            return prose(64)

    assert normalize(text, normalizer=Probe())[0][0]['chunk'] == prose(64)
    with pytest.raises(ValueError) as error:
        normalize(text + '.', normalizer=Probe())
    assert all(part in str(error.value) for part in ('fixture/train', 'row 0', '16777217', '16777216'))


def test_streaming_and_no_empty_success():
    report, deferred = io.StringIO(), io.StringIO()
    options = dict(dataset_name='fixture', split='train', tokenizer=Characters(),
                   report=report, deferred=deferred)
    normalizer = ReflectiveTextNormalizer()

    def source():
        yield {'text': prose(64)}
        assert len(records(report)) == 1
        yield {'text': '\n\n\n'.join(['Short.'] * 500)}

    rows = normalizer.iter_units(source(), **options)
    assert next(rows)['chunk'] == prose(64)
    assert not deferred.getvalue()
    assert list(rows) == []
    assert [r['unit_index'] for r in records(deferred)] == list(range(500))
    assert len(records(report)) == 501
    for source_rows in ([], [{'text': 'Short.'}]):
        with pytest.raises(ValueError, match='fixture/train'):
            list(normalizer.iter_units(source_rows, **options))


def test_old_entry_point_refuses_unstaged_normalization():
    with pytest.raises(ValueError, match='fresh normalization'):
        ReflectiveTextNormalizer().normalize_dataset([{'text': prose(64)}])
