from pathlib import Path

import datasets
import pytest

from src import convert_dialogue_corpus as conversion


LIMIT = 1024 * 1024


@pytest.fixture
def paths(tmp_path, monkeypatch):
    source = tmp_path / 'input'
    source.mkdir()
    destination = tmp_path / 'out' / 'raw'
    monkeypatch.setattr(conversion, 'CORPUS_DIR', source)
    monkeypatch.setattr(conversion, 'OUTPUT_DIR', destination)
    return source, destination


def test_train_text_roundtrip(paths):
    source, destination = paths
    for name, content in {
        'dialogue_2.txt': '\n# after blank\nHello!\n',
        'dialogue_10.txt': '# first\r\n# second\r\n\r\n  Héllo\r\n# inside\r\n',
        'dialogue_1.txt': '# only',
        'dialogue_11.txt': '',
        'dialogue_3.txt': '  \n\t',
        'dialogue_α.txt': '  # indented\nBye ',
        'other.txt': 'ignored',
    }.items():
        (source / name).write_bytes(content.encode())
    conversion.main()
    result = datasets.load_from_disk(str(destination))
    assert list(result) == ['train']
    assert result['train'].column_names == ['text']
    assert list(result['train']) == [
        {'text': 'Héllo\n# inside'},
        {'text': '# after blank\nHello!'},
        {'text': '# indented\nBye'},
    ]


def test_load_reads_one_file_at_a_time(tmp_path):
    (tmp_path / 'dialogue_b.txt').write_bytes(b'\xff')
    (tmp_path / 'dialogue_a.txt').write_bytes(b'\xc3\xa9' * (LIMIT // 2))
    rows = conversion.load_dialogues(tmp_path)
    assert next(rows) == {'text': 'é' * (LIMIT // 2)}
    with pytest.raises(UnicodeDecodeError):
        next(rows)


def test_no_eager_filename_sort(tmp_path, monkeypatch):
    for i in reversed(range(130)):
        (tmp_path / f'dialogue_{i:03}.txt').write_text(str(i))

    def forbidden(*args, **kwargs):
        pytest.fail('whole-directory materialization')

    monkeypatch.setattr(conversion, 'sorted', forbidden, raising=False)
    monkeypatch.setattr(Path, 'glob', forbidden)
    rows = conversion.load_dialogues(tmp_path)
    for i in range(130):
        assert next(rows) == {'text': str(i)}
    assert next(rows, None) is None


def test_oversize_including_header_and_crlf_aborts_publication(paths):
    source, destination = paths
    for i in range(65):
        (source / f'dialogue_{i:02}.txt').write_text('valid')
    bad = source / 'dialogue_last.txt'
    bad.write_bytes(b'#' + b'\xc3\xa9' * (LIMIT // 2 - 2) + b'\r\nok')
    with pytest.raises(ValueError) as error:
        conversion.main()
    for detail in (bad.name, str(LIMIT + 1), str(LIMIT)):
        assert detail in str(error.value)
    assert not destination.exists()
    assert not destination.parent.exists() or not any(destination.parent.iterdir())


def test_existing_output_untouched(paths):
    source, destination = paths
    (source / 'dialogue_a.txt').write_text('replacement')
    destination.mkdir(parents=True)
    prior = destination / 'dataset_dict.json'
    prior.write_bytes(b'prior')
    with pytest.raises(FileExistsError):
        conversion.main()
    assert list(destination.iterdir()) == [prior]
    assert prior.read_bytes() == b'prior'


def test_size_diagnostic_reports_whole_file_not_read_limit(tmp_path):
    bad = tmp_path / 'dialogue_large.txt'
    with bad.open('wb') as stream:
        stream.truncate(5 * LIMIT)
    with pytest.raises(ValueError, match=str(5 * LIMIT)):
        next(conversion.load_dialogues(tmp_path))


@pytest.mark.parametrize('count', [64, 640])
def test_batch_peaks_do_not_grow_with_file_count(paths, count):
    source, destination = paths
    for i in reversed(range(count)):
        (source / f'dialogue_{i:03}.txt').write_text(str(i))
    # The last two rows together fill the byte budget, but cannot share a
    # batch with any preceding row. The smaller rows hit the record ceiling.
    for suffix in ('a', 'b'):
        (source / f'dialogue_{suffix}.txt').write_text('é' * (LIMIT // 4), encoding='utf-8')
    features = datasets.Features({'text': datasets.Value('string')})
    with conversion.fresh_stage(destination) as stage:
        peaks = conversion.write_splits(stage, {'train': conversion.load_dialogues(source)}, features)
    assert (peaks.rows, peaks.max_records, peaks.max_bytes) == (count + 2, 64, LIMIT)
    train = datasets.load_from_disk(str(destination))['train']
    assert len(train) == count + 2
    for i, row in enumerate(train):
        assert row['text'] == (str(i) if i < count else 'é' * (LIMIT // 4))
