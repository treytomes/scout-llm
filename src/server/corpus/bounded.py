"""Streaming output primitives for freshly prepared local corpora."""
import ctypes
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import datasets
from datasets.arrow_writer import ArrowWriter

MAX_BYTES = 1024 * 1024
MAX_RAW_BYTES = 16 * MAX_BYTES
MAX_RECORDS = 64


def check_text(text, location, limit=MAX_BYTES):
    if not isinstance(text, str):
        raise ValueError(f'{location}: expected UTF-8 text')
    size = len(text.encode('utf-8'))
    if size > limit:
        raise ValueError(f'{location}: {size} bytes exceeds limit {limit}')
    return size


@contextmanager
def fresh_stage(destination):
    """Linux renameat2 fails closed even when another writer creates an empty dir."""
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f'Choose a fresh destination; already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as stage:
        yield Path(stage)
        rename_noreplace(Path(stage), destination)


def rename_noreplace(stage, destination):
    """Install a verified sibling without replacing an existing destination."""
    rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    if rename is None:
        raise RuntimeError('Atomic no-replace publication requires renameat2')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    # AT_FDCWD and RENAME_NOREPLACE, respectively. No check-then-replace fallback.
    if rename(-100, os.fsencode(stage), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


class _Ids:
    def __init__(self, db):
        self.db = db
        db.execute('CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID')

    def __contains__(self, uid):
        return self.db.execute('SELECT 1 FROM ids WHERE id=?', (uid,)).fetchone() is not None

    def add(self, uid):
        self.db.execute('INSERT INTO ids VALUES (?)', (uid,))


@contextmanager
def unique_ids():
    with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / 'ids.db')) as db:
        db.execute('PRAGMA cache_size=-1024')
        yield _Ids(db)


@dataclass
class BatchPeaks:
    max_records: int = 0
    max_bytes: int = 0
    rows: int = 0


def _batches(rows, split, peaks, max_records=MAX_RECORDS):
    batch = []
    size = 0
    for i, row in enumerate(rows):
        payload = sum(len(v.encode('utf-8')) for v in row.values() if isinstance(v, str))
        if payload > MAX_BYTES:
            raise ValueError(f'{split} row {i}: {payload} bytes exceeds limit {MAX_BYTES}')
        if batch and (len(batch) == max_records or size + payload > MAX_BYTES):
            yield batch
            batch = []
            size = 0
        batch.append(row)
        size += payload
        peaks.max_records = max(peaks.max_records, len(batch))
        peaks.max_bytes = max(peaks.max_bytes, size)
        peaks.rows += 1
    if batch:
        yield batch


def write_splits(destination, splits, features, max_records=MAX_RECORDS):
    """Write an HF DatasetDict without a second, unconstrained save_to_disk pass.

    Let datasets create its own empty one-shard layout and metadata. Stream
    bounded batches to that staged shard and give the data a content fingerprint.
    """
    if not 1 <= max_records <= MAX_RECORDS:
        raise ValueError('Invalid batch limit')
    destination = Path(destination)
    peaks = BatchPeaks()
    for split, rows in splits.items():
        if not split or Path(split).name != split or split in ('.', '..'):
            raise ValueError(f'Invalid split: {split!r}')
        folder = destination / split
        folder.mkdir()
        empty = datasets.Dataset.from_dict({k: [] for k in features}, features=features)
        empty.save_to_disk(str(folder), num_shards=1)
        state_file = folder / datasets.config.DATASET_STATE_JSON_FILENAME
        state = json.loads(state_file.read_text())
        shard, = state['_data_files']
        path = folder / shard['filename']
        with ArrowWriter(features=features, path=str(path), writer_batch_size=MAX_RECORDS) as writer:
            for batch in _batches(rows, split, peaks, max_records):
                writer.write_batch({key: [row[key] for row in batch] for key in features})
            writer.finalize()
        with path.open('rb') as stream:
            state['_fingerprint'] = hashlib.file_digest(stream, 'sha256').hexdigest()[:16]
        state_file.write_text(json.dumps(state, indent=2))
    (destination / datasets.config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({'splits': list(splits)}))
    return peaks
