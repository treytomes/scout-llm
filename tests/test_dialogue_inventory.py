"""#32 R-3/R-4: synthetic local raw sources only."""
import hashlib
import json

import datasets as hf
import pytest

from corpus.dialogue_inventory import Inventory

CALM = 'scout_dialogue'
FRICTION = 'scout_dialogue_friction'
LIMIT = 1 << 20


def save(path, splits):
    hf.DatasetDict({name: hf.Dataset.from_dict(cols) for name, cols in splits.items()}).save_to_disk(path)
    return path


@pytest.fixture
def friction(tmp_path):
    path = tmp_path / 'friction'
    hf.Dataset.from_dict({'text': ['friction']}).save_to_disk(path)
    return path


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tree(path):
    return {p.relative_to(path): hashlib.sha256(p.read_bytes()).digest()
            for p in path.rglob('*') if p.is_file()}


def test_exact_order_repetitions_and_asymmetric_splits(tmp_path):
    text = '  café\n</s>\n'
    a = save(tmp_path / 'a', {'train': {'text': [text, text], 'id': [0, -2]},
                              'validation': {'text': ['holdout']},
                              'é': {'text': [str(i) for i in range(20)]}})
    b = save(tmp_path / 'b', {'train': {'text': ['other'], 'id': [' 9 ']},
                              'test': {'text': ['test only']}})
    before = tree(a), tree(b)
    for seed in (42, -5):
        with Inventory(tmp_path / f'{seed}.db', a, b, seed) as inv:
            assert inv.counts == {'train': 3, 'validation': 1, 'test': 1, 'é': 20}
            for split, entries in {
                'train': [(CALM, 0, 0, text), (CALM, 1, -2, text), (FRICTION, 0, ' 9 ', 'other')],
                'validation': [(CALM, 0, None, 'holdout')], 'test': [(FRICTION, 0, None, 'test only')],
                'é': [(CALM, i, None, str(i)) for i in range(20)],
            }.items():
                def order(entry):
                    source, ordinal, _, value = entry
                    return sha(json.dumps([seed, source, split, ordinal, sha(value)],
                                          separators=(',', ':'), ensure_ascii=False)), source, ordinal

                expected = [dict(source=s, ordinal=i, split=split, id=uid, text=v,
                                 text_digest=sha(v), position=j)
                            for j, (s, i, uid, v) in enumerate(sorted(entries, key=order))]
                assert list(inv.rows(split)) == expected == list(inv.rows(split))
    assert before == (tree(a), tree(b))


def test_input_identity_including_empty_splits(tmp_path, friction):
    def identity(n, texts=('a', 'b'), ids=(1, 2), empty=False, seed=42):
        splits = {'train': {'text': list(texts), 'id': list(ids)}}
        if empty:
            splits['test'] = hf.Dataset.from_dict({'text': ['x']}).select([])
        data = hf.DatasetDict({k: v if isinstance(v, hf.Dataset) else hf.Dataset.from_dict(v)
                               for k, v in splits.items()})
        path = tmp_path / str(n)
        data.save_to_disk(path, num_shards={name: 1 for name in data})
        with Inventory(tmp_path / f'{n}.db', path, friction, seed) as inv:
            if empty:
                assert inv.counts['test'] == 0 and not list(inv.rows('test'))
            return inv.digest

    assert identity(0) == identity(1, seed=99)
    assert len({identity(2), identity(3, ids=('1', '2')), identity(4, texts=('b', 'a')),
                identity(5, texts=('a', 'c')), identity(6, empty=True)}) == 5


@pytest.mark.parametrize('cols', [
    {'other': ['x']}, {'text': [None]}, {'text': [5]}, {'text': [' \t']},
    {'text': ['é' * (LIMIT // 2) + 'x']}, {'text': ['friction']},
    *({'text': ['a'], 'id': [uid]} for uid in (True, 1.5, None, ' ', [1], {'x': 1})),
])
def test_invalid_train(tmp_path, friction, cols):
    calm = save(tmp_path / 'a', {'train': cols})
    with pytest.raises(ValueError, match='scout_dialogue.*train.*0'):
        with Inventory(tmp_path / 'index', calm, friction, 42):
            pytest.fail('invalid train accepted')


@pytest.mark.parametrize('held', ['a', 'friction'])
def test_holdout_collision(tmp_path, friction, held):
    calm = save(tmp_path / 'a', {'train': {'text': ['a']}, 'test': {'text': [held]}})
    with pytest.raises(ValueError, match='split'):
        with Inventory(tmp_path / 'index', calm, friction, 42):
            pytest.fail('holdout leak')


@pytest.mark.parametrize('case', ['missing', 'no_train', 'empty_train'])
def test_both_train_sources_required(tmp_path, friction, case):
    path = tmp_path / 'bad'
    if case == 'no_train':
        save(path, {'test': {'text': ['test']}})
    if case == 'empty_train':
        hf.Dataset.from_dict({'text': ['x']}).select([]).save_to_disk(path, num_shards=1)
    with pytest.raises((ValueError, FileNotFoundError)):
        with Inventory(tmp_path / 'index', friction, path, 42):
            pytest.fail('missing training input')


def test_larger_disk_index_and_inclusive_byte_limit(tmp_path, friction):
    path = tmp_path / 'a'
    hf.Dataset.from_dict({'text': ['é' * (LIMIT // 2)] + ['same' * 512] * 4096}).save_to_disk(path)
    db = tmp_path / 'inventory.db'
    with Inventory(db, path, friction, 42) as inv:
        assert db.stat().st_size > LIMIT
        rows = inv.rows('train')
        assert iter(rows) is rows
        assert sum(1 for _ in rows) == 4098


def test_unreadable_source_identifies_failure(tmp_path, friction):
    path = tmp_path / 'broken'
    path.mkdir()
    (path / 'dataset_dict.json').write_text('{')
    with pytest.raises(ValueError, match=FRICTION) as error:
        with Inventory(tmp_path / 'index', friction, path, 42):
            pytest.fail('broken source accepted')
    assert error.value.__cause__ is not None
