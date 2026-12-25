"""Disk-backed inventory of the two original dialogue sources (#32)."""
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Iterator

import datasets

from corpus.bounded import check_text


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


class Inventory:
    """Index into a caller-owned scratch file. Input identity is independent of seed."""

    def __init__(self, db_path: Path, calm_raw: Path, friction_raw: Path, seed: int):
        self._path = db_path
        self._sources = (('scout_dialogue', calm_raw), ('scout_dialogue_friction', friction_raw))
        self._seed = seed

    def __enter__(self):
        self._db = sqlite3.connect(self._path)
        try:
            self._db.executescript('''
                PRAGMA cache_size=-1024;
                CREATE TABLE inventory (
                    source TEXT, split TEXT, ordinal INTEGER, id_json TEXT,
                    digest TEXT, text TEXT, rank TEXT
                );
                CREATE INDEX by_digest ON inventory(digest);
                CREATE INDEX by_position ON inventory(split, rank, source, ordinal);
            ''')
            self.counts = {}
            identity = hashlib.sha256()
            for source, path in self._sources:
                self._index(source, path, identity)
            self._db.commit()
            self.digest = identity.hexdigest()
            return self
        except BaseException:
            self._db.close()
            raise

    def __exit__(self, *exc):
        self._db.close()

    def _index(self, source, path, identity):
        try:
            data = datasets.load_from_disk(str(path), keep_in_memory=False)
        except (OSError, ValueError, LookupError, TypeError) as exc:
            raise ValueError(f'{source}: cannot load raw dataset at {path}: {exc}') from exc
        splits = {'train': data} if isinstance(data, datasets.Dataset) else data
        if 'train' not in splits or not len(splits['train']):
            raise ValueError(f'{source}: nonempty train split required')
        for split in sorted(splits):
            rows = splits[split]
            self.counts[split] = self.counts.get(split, 0) + len(rows)
            # Frame every source/split, even when it contributes no rows.
            identity.update(_canonical([source, split, len(rows)]) + b'\n')
            if not len(rows):
                continue
            if 'text' not in rows.column_names:
                raise ValueError(f'{source}/{split} row 0: missing text')
            columns = ['text', 'id'] if 'id' in rows.column_names else ['text']
            for ordinal, row in enumerate(rows.select_columns(columns).with_format(None)):
                location = f'{source}/{split} row {ordinal}'
                text = row['text']
                check_text(text, location)
                if not text.strip():
                    raise ValueError(f'{location}: blank text')
                uid = row.get('id')
                if 'id' in row and not (type(uid) is int or isinstance(uid, str) and uid.strip()):
                    raise ValueError(f'{location}: invalid id')
                digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
                self._check_overlap(source, split, location, digest, text)
                identity.update(_canonical([ordinal, uid, digest]) + b'\n')
                key = _canonical([self._seed, source, split, ordinal, digest])
                rank = hashlib.sha256(key).hexdigest()
                self._db.execute('INSERT INTO inventory VALUES (?, ?, ?, ?, ?, ?, ?)',
                                 (source, split, ordinal, json.dumps(uid), digest, text, rank))

    def _check_overlap(self, source, split, location, digest, text):
        # All previously accepted copies must share one source and split. Compare
        # exact text too; stop at the first match even for very frequent repeats.
        match = self._db.execute('''
            SELECT source, split FROM inventory WHERE digest=? AND text=? LIMIT 1
        ''', (digest, text)).fetchone()
        if match and match[1] != split:
            raise ValueError(f'{location}: text overlaps split {match[1]} in {match[0]}')
        if match and match[0] != source:
            raise ValueError(f'{location}: ambiguous text overlap with {match[0]}')

    def rows(self, split: str) -> Iterator[dict]:
        cursor = self._db.execute('''
            SELECT source, ordinal, id_json, digest, text FROM inventory
            WHERE split=? ORDER BY rank, source, ordinal
        ''', (split,))
        for position, (source, ordinal, uid, digest, text) in enumerate(cursor):
            yield dict(source=source, split=split, ordinal=ordinal, id=json.loads(uid),
                       text_digest=digest, text=text, position=position)
