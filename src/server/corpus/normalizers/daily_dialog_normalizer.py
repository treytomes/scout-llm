from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import weakref

import datasets as hf_datasets
import config
from corpus.bounded import MAX_BYTES, check_text, write_splits
from .dataset_normalizer import IDatasetNormalizer, EOS, fix_pretokenized_spacing, extract_vocative_names

MIN_TURNS = 4
MAX_WORDS_PER_TURN = 120
_SOURCE = 'DailyDialog'
_GARBAGE_RE = re.compile(r'[<>]{2,}')


def _index(db: sqlite3.Connection, data: Iterable[dict]) -> None:
    # The first surviving row is also the ordering key. Keep rejected turns
    # out of both tables and store each (possibly textual) dialogue ID once.
    db.executescript('''
        CREATE TABLE dialogs(first_row INTEGER PRIMARY KEY, dialog_id UNIQUE NOT NULL,
                             size INTEGER NOT NULL, turns INTEGER NOT NULL);
        CREATE TABLE utterances(first_row INTEGER, position INTEGER, text TEXT NOT NULL,
                                PRIMARY KEY(first_row, position)) WITHOUT ROWID;
    ''')
    for i, row in enumerate(data):
        raw = row.get('utterance', '')
        check_text(raw, f'DailyDialog row {i} utterance')
        text = fix_pretokenized_spacing(raw.strip())
        if not 3 <= len(text.split()) <= MAX_WORDS_PER_TURN or _GARBAGE_RE.search(text):
            continue
        key = row['dialog_id']
        group = db.execute('SELECT first_row, size FROM dialogs WHERE dialog_id = ?', (key,)).fetchone()
        first, previous = group if group else (i, 0)
        size = previous + len(text.encode('utf-8'))
        if size > MAX_BYTES:
            raise ValueError(f'DailyDialog row {i} group {key}: {size} bytes exceeds limit {MAX_BYTES}')
        if group:
            db.execute('UPDATE dialogs SET size = ?, turns = turns + 1 WHERE first_row = ?', (size, first))
        else:
            db.execute('INSERT INTO dialogs VALUES (?, ?, ?, 1)', (first, key, size))
        db.execute('INSERT INTO utterances VALUES (?, ?, ?)', (first, i, text))


def _render(db: sqlite3.Connection, first: int, key) -> dict[str, str]:
    turns = db.execute('SELECT text FROM utterances WHERE first_row = ? ORDER BY position', (first,))
    tagged = [(config.USER_NAME if i % 2 == 0 else config.MODEL_NAME, text)
              for i, (text,) in enumerate(turns)]
    name_map = extract_vocative_names(tagged)
    lines = []
    for tag, text in tagged:
        for char_name, tag_name in name_map.items():
            text = re.sub(rf'\b{re.escape(char_name)}\b', tag_name, text)
        lines.append(f'[{tag}] {text}')
    chunk = '\n'.join(lines) + f'\n{EOS}'
    check_text(_SOURCE + chunk, f'DailyDialog group {key} rendered output')
    return {'source': _SOURCE, 'chunk': chunk}


class DailyDialogNormalizer(IDatasetNormalizer):
    """`peak_active_groups` counts groups simultaneously loaded for rendering
    during the most recent iter_rows pass, excluding disk index and writer rows.
    """

    peak_active_groups = 0

    def iter_rows(self, data: Iterable[dict]) -> Iterator[dict[str, str]]:
        """Index a split once, then yield source/chunk rows in first-surviving order.

        Close the iterator on early exit to release the temporary SQLite index.
        """
        self.peak_active_groups = 0
        active = 0
        with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / 'groups.db')) as db:
            _index(db, data)
            groups = db.execute('SELECT first_row, dialog_id FROM dialogs WHERE turns >= ? ORDER BY first_row',
                                (MIN_TURNS,))
            for first, key in groups:
                active += 1
                self.peak_active_groups = max(self.peak_active_groups, active)
                row = _render(db, first, key)
                active -= 1
                yield row

    def normalize_dataset(self, data: hf_datasets.Dataset) -> hf_datasets.Dataset:
        """Compatibility API: keep temporary Arrow files alive with the returned dataset."""
        tmp = TemporaryDirectory()
        try:
            features = hf_datasets.Features({name: hf_datasets.Value('string') for name in ('source', 'chunk')})
            write_splits(Path(tmp.name), {'train': self.iter_rows(data)}, features)
            result = hf_datasets.load_from_disk(tmp.name, keep_in_memory=False)['train']
        except BaseException:
            tmp.cleanup()
            raise
        weakref.finalize(result, tmp.cleanup)
        return result
