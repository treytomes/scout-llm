"""Convert tinystories_dialogue text files into a fresh train/text dataset."""

import os
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from fnmatch import fnmatchcase
from itertools import dropwhile
from pathlib import Path
from tempfile import TemporaryDirectory

import datasets as hf_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT / "src/server"))

from corpus.bounded import MAX_BYTES, fresh_stage, write_splits

CORPUS_DIR = PROJECT_ROOT / "data/corpus/tinystories_dialogue"
OUTPUT_DIR = PROJECT_ROOT / "data/datasets/tinystories_dialogue/raw"


def _sorted_paths(corpus_dir: Path) -> Iterator[Path]:
    # pathlib.glob may itself materialize directory entries. Feed scandir
    # directly into a disk B-tree and traverse it in filename order.
    with TemporaryDirectory() as scratch, closing(
        sqlite3.connect(Path(scratch) / "names.sqlite")
    ) as db:
        db.execute("PRAGMA cache_size = -1024")
        # UTF-8 byte order matches Python string order. Preserve surrogate-
        # escaped POSIX names that SQLite cannot bind as TEXT.
        db.execute("CREATE TABLE files (name BLOB PRIMARY KEY) WITHOUT ROWID")
        with os.scandir(corpus_dir) as entries:
            db.executemany(
                "INSERT INTO files VALUES (?)",
                (
                    (entry.name.encode("utf-8", "surrogatepass"),)
                    for entry in entries
                    if fnmatchcase(entry.name, "dialogue_*.txt")
                ),
            )
        db.commit()
        for (name,) in db.execute("SELECT name FROM files ORDER BY name"):
            yield corpus_dir / name.decode("utf-8", "surrogatepass")


def _read_dialogue(path: Path) -> str:
    # Count the original bytes, including headers and CRLF, before decoding.
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            size = max(len(data), os.fstat(stream.fileno()).st_size)
            raise ValueError(f"{path}: {size} bytes exceeds limit {MAX_BYTES}")
    # Even a blank line ends the header; subsequent comments are text.
    lines = data.decode("utf-8").splitlines()
    return "\n".join(dropwhile(lambda line: line.startswith("#"), lines)).strip()


def load_dialogues(corpus_dir: Path) -> Iterator[dict[str, str]]:
    with closing(_sorted_paths(corpus_dir)) as paths:
        for path in paths:
            text = _read_dialogue(path)
            if text:
                yield {"text": text}


def main():
    if not CORPUS_DIR.exists():
        print(f"Corpus directory not found: {CORPUS_DIR}")
        sys.exit(1)

    print(f"Loading dialogues from {CORPUS_DIR}...")
    features = hf_datasets.Features({"text": hf_datasets.Value("string")})
    with fresh_stage(OUTPUT_DIR) as stage, closing(load_dialogues(CORPUS_DIR)) as rows:
        write_splits(stage, {"train": rows}, features)
    print(f"Saved dialogues to {OUTPUT_DIR}.")


if __name__ == "__main__":
    main()
