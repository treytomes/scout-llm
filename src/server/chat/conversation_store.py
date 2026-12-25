"""
chat/conversation_store.py

Persists chat conversations as JSON files under data/conversations/.
Each conversation is a single JSON file with metadata and messages.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import config
from train.ownership import Writer, WriterBusy

CONVERSATIONS_DIR = config.DATA_PATH / "conversations"


class Conflict(RuntimeError):
    """A competing operation or a protected revision forbids this mutation."""


class MissingConversation(ValueError):
    """The target was removed before a message could be appended."""


_local = threading.local()


@contextmanager
def transaction():
    """Lock the stable store directory, never a replaceable conversation inode."""
    if getattr(_local, 'owner', None) == os.getpid():
        yield
        return
    CONVERSATIONS_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(CONVERSATIONS_DIR, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _local.owner = os.getpid()
        try:
            yield
        finally:
            if _local.owner == os.getpid():
                # A forked child may still have a duplicate of this descriptor.
                fcntl.flock(fd, fcntl.LOCK_UN)
            _local.owner = None
    finally:
        os.close(fd)


@contextmanager
def send_guard(cid):
    """Nonblocking, thread-transferable ownership shared by send and admission."""
    key = hashlib.sha256(cid.encode('utf-8')).hexdigest()
    try:
        owner = Writer(CONVERSATIONS_DIR / '.sends' / key)
    except WriterBusy as exc:
        raise Conflict('Conversation has a send in progress') from exc
    with owner:
        yield


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, data):
    """Publish private JSON durably, including the directory entry."""
    path = Path(path)
    if not path.parent.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _sync_directory(path.parent.parent)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8',
                                     prefix='.write-', delete=False) as tmp:
        scratch = Path(tmp.name)
        try:
            json.dump(data, tmp, ensure_ascii=False, allow_nan=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(scratch, path)
            _sync_directory(path.parent)
        except BaseException:
            scratch.unlink(missing_ok=True)
            raise


def save_conversation(conv):
    """Internal raw save; caller owns the transaction and validates the transition."""
    write_json(_conv_path(conv['id']), conv)


def revision_digest(conv):
    content = {'title': conv['title'], 'messages': conv['messages']}
    canonical = json.dumps(content, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def check_writable(conv):
    """Preflight for sends; always recheck under the transaction at mutation."""
    if conv.get('status') in ('training', 'locked'):
        raise Conflict('Conversation is reserved or locked')
    if 'dream' in conv:
        dream = conv['dream']
        if not isinstance(dream, dict) or dream.get('state') != 'retryable':
            raise Conflict('Conversation has a protected dream operation')


def _writable(cid):
    conv = get_conversation(cid)
    if conv is not None:
        if conv.get('id') != cid:
            raise Conflict('Conversation identity changed')
        check_writable(conv)
    return conv


def _save_content(conv):
    revision = conv.get('revision', 0)
    if type(revision) is not int or revision < 0:
        raise Conflict('Invalid conversation revision')
    conv['revision'] = revision + 1
    save_conversation(conv)


@contextmanager
def dream_transition(conv):
    """Supply a verified record for exactly one internal two-argument status call."""
    if getattr(_local, 'owner', None) != os.getpid():
        raise RuntimeError('Dream transition requires a transaction')
    _local.transition = conv
    try:
        yield
    finally:
        _local.transition = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conv_path(conversation_id: str) -> Path:
    return CONVERSATIONS_DIR / f"{conversation_id}.json"


def list_conversations() -> list[dict]:
    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
    convs = []
    for path in sorted(CONVERSATIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            convs.append({
                "id": data["id"],
                "title": data.get("title", "Untitled"),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "message_count": len(data.get("messages", [])),
                "status": data.get("status", "active"),
            })
        except Exception:
            continue
    return convs


@transaction()
def create_conversation() -> dict:
    conv_id = str(uuid.uuid4())
    now = _now()
    conv = {
        "id": conv_id,
        "revision": 0,
        "title": "New conversation",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    save_conversation(conv)
    return conv


def get_conversation(conversation_id: str) -> dict | None:
    path = _conv_path(conversation_id)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


@transaction()
def append_message(conversation_id: str, role: str, content: str,
                   checkpoint: str = None, active_modules: list = None,
                   generation: dict = None, user_name: str = None) -> dict:
    conv = _writable(conversation_id)
    if conv is None:
        raise MissingConversation(f"Conversation not found: {conversation_id}")

    message = {"role": role, "content": content, "timestamp": _now()}
    if role == "user" and user_name:
        message["user_name"] = user_name
    if checkpoint:
        message["checkpoint"] = checkpoint
    if active_modules is not None:
        message["active_modules"] = active_modules
    if generation:
        message["generation"] = generation

    conv["messages"].append(message)
    conv["updated_at"] = _now()

    # Auto-title from first user message
    if conv["title"] == "New conversation" and role == "user":
        conv["title"] = content[:60] + ("…" if len(content) > 60 else "")

    _save_content(conv)
    return message


@transaction()
def update_message(conversation_id: str, message_index: int, content: str) -> dict | None:
    conv = _writable(conversation_id)
    if conv is None:
        return None
    messages = conv.get("messages", [])
    if message_index < 0 or message_index >= len(messages):
        return None
    now = _now()
    msg = messages[message_index]
    edits = msg.get("edits", [])
    edits.append({"content": msg["content"], "replaced_at": now})
    msg["edits"] = edits
    msg["content"] = content
    msg["edited_at"] = now
    conv["updated_at"] = now
    _save_content(conv)
    return messages[message_index]


@transaction()
def patch_message(conversation_id: str, message_index: int, **fields) -> dict | None:
    """Merge arbitrary fields into a message without touching content."""
    conv = _writable(conversation_id)
    if conv is None:
        return None
    messages = conv.get("messages", [])
    if message_index < 0 or message_index >= len(messages):
        return None
    messages[message_index].update(fields)
    conv["updated_at"] = _now()
    _save_content(conv)
    return messages[message_index]


VALID_STATUSES = {"active", "full", "training", "locked"}


@transaction()
def set_conversation_status(conversation_id: str, status: str) -> dict | None:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {status}")
    conv = getattr(_local, 'transition', None)
    if conv is None:
        conv = _writable(conversation_id)
        if conv is None:
            return None
    else:
        _local.transition = None
        current = get_conversation(conversation_id)
        if current is None:
            return None
        if (conv.get('id') != conversation_id or current.get('id') != conversation_id
                or current.get('status') == 'locked'
                or current.get('revision', 0) != conv.get('revision', 0)
                or revision_digest(current) != revision_digest(conv)):
            raise Conflict('Conversation changed before transition')
    conv["status"] = status
    if status == "locked":
        conv["locked_at"] = _now()
    conv["updated_at"] = _now()
    save_conversation(conv)
    return conv


@transaction()
def rename_conversation(conversation_id: str, title: str) -> dict | None:
    conv = _writable(conversation_id)
    if conv is None:
        return None
    conv["title"] = title.strip() or "Untitled"
    conv["updated_at"] = _now()
    _save_content(conv)
    return conv


@transaction()
def delete_conversation(conversation_id: str) -> bool:
    if _writable(conversation_id) is None:
        return False
    _conv_path(conversation_id).unlink()
    _sync_directory(CONVERSATIONS_DIR)
    return True
