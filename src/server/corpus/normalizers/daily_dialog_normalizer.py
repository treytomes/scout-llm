from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
import logging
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


def _index(db: sqlite3.Connection, data: Iterable[dict], split: str) -> None:
    db.executescript('''
        CREATE TABLE dialogs(first_row INTEGER PRIMARY KEY, dialog_id TEXT UNIQUE NOT NULL,
                             size INTEGER NOT NULL DEFAULT 0, survivors INTEGER NOT NULL DEFAULT 0,
                             reason TEXT);
        CREATE TABLE utterances(first_row INTEGER, position INTEGER, text TEXT NOT NULL,
                                PRIMARY KEY(first_row, position)) WITHOUT ROWID;
    ''')
    for i, row in enumerate(data):
        location = f'DailyDialog {split} row {i}'
        key = row.get('dialog_id')
        # Separate integer and string IDs without SQLite's signed 64-bit limit.
        if isinstance(key, int) and not isinstance(key, bool):
            identity = f'i:{key}'
        elif isinstance(key, str) and key.strip():
            identity = f's:{key}'
        else:
            raise ValueError(f'{location}: expected integer or nonblank string dialog_id')
        raw = row.get('utterance')
        check_text(raw, f'{location} utterance')
        text = fix_pretokenized_spacing(raw.strip())
        group = db.execute('SELECT first_row, size, reason FROM dialogs WHERE dialog_id = ?',
                           (identity,)).fetchone()
        if group is None:
            db.execute('INSERT INTO dialogs(first_row, dialog_id) VALUES (?, ?)', (i, identity))
            group = (i, 0, None)
        first, previous, reason = group
        failure = None
        if not 3 <= len(text.split()) <= MAX_WORDS_PER_TURN:
            failure = 'length'
        elif _GARBAGE_RE.search(text):
            failure = 'garbage'
        if failure:
            if reason is None:
                db.execute('UPDATE dialogs SET reason = ? WHERE first_row = ?', (failure, first))
                db.execute('DELETE FROM utterances WHERE first_row = ?', (first,))
            continue

        # Even after rejection, enforce the old survivor payload bound and
        # count survivors for the yield comparison, without retaining text.
        size = previous + len(text.encode('utf-8'))
        if size > MAX_BYTES:
            raise ValueError(f'{location} group {key}: {size} bytes exceeds limit {MAX_BYTES}')
        db.execute('UPDATE dialogs SET size = ?, survivors = survivors + 1 WHERE first_row = ?',
                   (size, first))
        if reason is None:
            db.execute('INSERT INTO utterances VALUES (?, ?, ?)', (first, i, text))

    db.execute("UPDATE dialogs SET reason = 'too_few' WHERE reason IS NULL AND survivors < ?",
               (MIN_TURNS,))
    db.execute('DELETE FROM utterances WHERE first_row IN '
               "(SELECT first_row FROM dialogs WHERE reason = 'too_few')")
    counts = dict(db.execute('SELECT reason, count(*) FROM dialogs GROUP BY reason'))
    total = sum(counts.values())
    accepted = counts.get(None, 0)
    old_eligible, = db.execute('SELECT count(*) FROM dialogs WHERE survivors >= ?', (MIN_TURNS,)).fetchone()
    logging.getLogger(__name__).info(
        'DailyDialog %s: total=%d accepted=%d rejected=%d length=%d garbage=%d too_few=%d old_eligible=%d',
        split, total, accepted, total - accepted, counts.get('length', 0), counts.get('garbage', 0),
        counts.get('too_few', 0), old_eligible)


def _render(db: sqlite3.Connection, first: int, key: str, split: str) -> dict[str, str]:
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
    check_text(_SOURCE + chunk, f'DailyDialog {split} row {first} group {key} rendered output')
    return {'source': _SOURCE, 'chunk': chunk}


class DailyDialogNormalizer(IDatasetNormalizer):
    """`peak_active_groups` counts groups simultaneously loaded for rendering
    during the most recent iter_rows pass, excluding disk index and writer rows.
    """

    peak_active_groups = 0

    def iter_rows(self, data: Iterable[dict], *, split: str = 'train') -> Iterator[dict[str, str]]:
        """Index a split once, then yield source/chunk rows in first-appearance order.

        Close the iterator on early exit to release the temporary SQLite index.
        """
        self.peak_active_groups = 0
        active = 0
        with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / 'groups.db')) as db:
            _index(db, data, split)
            groups = db.execute('SELECT first_row, dialog_id FROM dialogs '
                                'WHERE reason IS NULL ORDER BY first_row')
            for first, key in groups:
                active += 1
                self.peak_active_groups = max(self.peak_active_groups, active)
                row = _render(db, first, key[2:], split)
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
