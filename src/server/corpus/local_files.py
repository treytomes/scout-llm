"""Filesystem operations shared by generator and preparation publishers."""
import ctypes
from hashlib import file_digest, sha256
import os
from pathlib import Path
import stat


def tree_digest(root: Path) -> str:
    """Physical seal for one publication, separate from logical version identity."""
    digest = sha256()

    def visit(path):
        info = path.lstat()
        name = os.fsencode(path.relative_to(root))
        digest.update(len(name).to_bytes(8, 'big') + name)
        if stat.S_ISDIR(info.st_mode):
            digest.update(b'D')
            for child in sorted(path.iterdir()):
                visit(child)
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path != root:
            with path.open('rb') as stream:
                digest.update(b'F' + file_digest(stream, 'sha256').digest())
        else:
            raise ValueError(f'Invalid directory, link or special file: {path}')

    visit(root)
    return digest.hexdigest()


def exchange(candidate, path):
    rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    if rename is None:
        raise RuntimeError('Atomic replacement requires renameat2')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    # AT_FDCWD and RENAME_EXCHANGE. Never emulate with two separate renames.
    if rename(-100, os.fsencode(candidate), -100, os.fsencode(path), 2):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(path))
