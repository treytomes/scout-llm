# routes/memory_search.py

import threading
import logging
from chat import conversation_store as store

import numpy as np
from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import config

logger = logging.getLogger(config.LOGGER_NAME)

api_router = APIRouter(prefix="/api/memory-search")
view_router = APIRouter(prefix="/memory-search")

# One snapshot owns both the fitted encoder and its vectors. Builds are serialized
# locally; the store lock is released before CPU work or model initialization.
_index = None
_index_lock = threading.RLock()
DETAIL = 'Memory retrieval unavailable. Retry or rebuild the index.'


class RetrievalUnavailable(RuntimeError):
    pass


def fit_tfidf(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not texts:
        return None
    encoder = TfidfVectorizer(max_features=8192, sublinear_tf=True, norm='l2', dtype=np.float32)
    try:
        encoder.fit(texts)
    except ValueError as exc:
        if 'empty vocabulary' in str(exc):
            return None
        raise
    return lambda batch: encoder.transform(batch).toarray()


def _get_embedder(texts):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
    except Exception:
        return fit_tfidf(texts), 'tfidf', 'tfidf-fallback'

    def embed(batch):
        return model.encode(batch, normalize_embeddings=True)
    return embed, 'minilm', 'sentence-transformers/all-MiniLM-L6-v2'


def _snapshot():
    locked = []
    identity = []
    with store.transaction():
        for path in sorted(store.CONVERSATIONS_DIR.iterdir()):
            if path.suffix != '.json':
                continue
            conv = store.get_conversation(path.stem)
            if not conv or conv.get('id') != path.stem:
                raise ValueError('Invalid conversation record')
            if conv.get('status', 'active') != 'locked':
                continue
            if 'dream' in conv and conv['dream'].get('state') != 'completed':
                continue
            revision = conv.get('revision', 0)
            if type(revision) is not int or revision < 0:
                raise ValueError('Invalid conversation revision')
            identity.append((conv['id'], revision, store.revision_digest(conv)))
            locked.append(conv)
    return tuple(identity), locked


def _vectors(embed, texts):
    values = np.asarray(embed(texts), dtype=np.float32)
    if (values.ndim != 2 or values.shape[0] != len(texts) or not values.shape[1]
            or not np.isfinite(values).all()):
        raise ValueError('Invalid embedding matrix')
    return values


def _build_index(identity, convs):
    turns, conversations = [], []
    for conv in convs:
        messages = conv['messages']
        answers = []
        for i, msg in enumerate(messages):
            if msg['role'] != 'assistant' or not msg['content'].strip():
                continue
            answers.append(msg['content'])
            prior = messages[i - 1] if i else {}
            question = prior.get('content', '')
            turns.append(dict(conv_id=conv['id'], conv_title=conv['title'], turn_index=i,
                              user_name=prior.get('user_name') or config.USER_NAME,
                              user_turn=question, assistant_turn=msg['content'],
                              pair_text=f"{question}\n{msg['content']}".strip()))
        if answers:
            conversations.append(dict(conv_id=conv['id'], conv_title=conv['title'],
                                      messages=messages, asst_text=' '.join(answers)))
    empty = dict(identity=identity, state='empty', backend=None, model=None, turn_records=[],
                 conv_records=[], conv_count=0, conv_embeddings=None, turn_embeddings=None, embed=None)
    if not turns:
        return empty
    texts = [row['pair_text'] for row in turns]
    embed, backend, model = _get_embedder(texts)
    if embed is None:
        return empty
    turn_vectors = _vectors(embed, texts)
    conv_vectors = _vectors(embed, [row['asst_text'] for row in conversations])
    if turn_vectors.shape[1] != conv_vectors.shape[1]:
        raise ValueError('Inconsistent embedding dimensions')
    return dict(identity=identity, state='ready', backend=backend, model=model, embed=embed,
                turn_records=turns, conv_records=conversations, conv_count=len(conversations),
                turn_embeddings=turn_vectors, conv_embeddings=conv_vectors)


def _get_index(*, force=False):
    global _index
    with _index_lock:
        try:
            for _ in range(2):
                identity, convs = _snapshot()
                if not force and _index is not None and _index['identity'] == identity:
                    return _index
                candidate = _build_index(identity, convs)
                if _snapshot()[0] == identity:
                    _index = candidate
                    return candidate
        except Exception:
            logger.warning('Memory snapshot unavailable; refusing stale results')
        _index = None
        raise RetrievalUnavailable(DETAIL)


def _extract_window(messages: list[dict], anchor_index: int, radius: int) -> list[dict]:
    """
    Return a slice of messages centered on anchor_index with at most `radius`
    turns on each side, snapped to clean user/assistant boundaries.
    The anchor_index is the assistant turn index in messages[].
    We start the window at the user turn just before it if one exists.
    """
    # Start from the user turn preceding the anchor if available
    start = max(0, anchor_index - 1)
    # Expand left by radius complete exchanges (2 messages each)
    start = max(0, start - radius * 2)
    end = min(len(messages), anchor_index + 1 + radius * 2)

    window = []
    for msg in messages[start:end]:
        window.append({
            "role": msg["role"],
            "content": msg["content"],
            "user_name": msg.get("user_name") or ("Scout" if msg["role"] == "assistant" else "User"),
        })
    return window


# ──────────────────────────────────────────────────────────────────────────────
# Two-stage search
# ──────────────────────────────────────────────────────────────────────────────

def _two_stage_search(query: str, top_k: int = 5, *, index=None) -> list[dict]:
    global _index
    idx = _get_index() if index is None else index
    if not query.strip() or idx['state'] == 'empty':
        return []
    try:
        q_vec = _vectors(idx['embed'], [query])[0]
        if len(q_vec) != idx['conv_embeddings'].shape[1]:
            raise ValueError('Inconsistent query dimensions')
    except Exception:
        with _index_lock:
            if _index is idx:
                _index = None
        raise RetrievalUnavailable(DETAIL) from None
    if not q_vec.any():
        return []

    # Stage 1 — conversation ranking
    conv_sims = idx["conv_embeddings"] @ q_vec
    top_conv_indices = np.argsort(conv_sims)[::-1][:top_k]

    results = []
    for ci in top_conv_indices:
        conv_rec = idx["conv_records"][ci]
        conv_score = float(conv_sims[ci])
        conv_id = conv_rec["conv_id"]

        # Stage 2 — best turn-pair within this conversation
        turn_indices = [
            j for j, r in enumerate(idx["turn_records"]) if r["conv_id"] == conv_id
        ]
        if not turn_indices:
            continue

        turn_embs = idx["turn_embeddings"][turn_indices]
        turn_sims = turn_embs @ q_vec
        best_local = int(np.argmax(turn_sims))
        best_global = turn_indices[best_local]
        turn_score = float(turn_sims[best_local])
        turn_rec = idx["turn_records"][best_global]

        # Extract window centered on the best turn-pair
        window = _extract_window(
            conv_rec["messages"],
            turn_rec["turn_index"],
            config.MEMORY_WINDOW_RADIUS,
        )

        results.append({
            "conv_score": conv_score,
            "turn_score": turn_score,
            "conv_id": conv_id,
            "conv_title": conv_rec["conv_title"],
            "anchor_turn_index": turn_rec["turn_index"],
            "anchor_user_turn": turn_rec["user_turn"],
            "anchor_user_name": turn_rec["user_name"],
            "anchor_assistant_turn": turn_rec["assistant_turn"],
            "window": window,
        })

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


@view_router.get("/")
def index():
    return FileResponse(config.WEB_DIR / "memory_search.html")


def _unavailable():
    return JSONResponse(status_code=503, content=dict(state='unavailable', backend=None,
                                                      model=None, detail=DETAIL))


def _status(force):
    try:
        idx = _get_index(force=force)
    except RetrievalUnavailable:
        return _unavailable()
    return dict(state=idx['state'], backend=idx['backend'], model=idx['model'],
                turn_pairs=len(idx['turn_records']), conversations=idx['conv_count'])


@api_router.get("/status")
def index_status():
    return _status(False)


@api_router.post("/rebuild")
def rebuild_index():
    return _status(True)


@api_router.post("/search")
def search(req: SearchRequest):
    try:
        idx = _get_index()
        results = _two_stage_search(req.query, top_k=max(1, min(req.top_k, 10)), index=idx)
    except RetrievalUnavailable:
        return _unavailable()
    return dict(results=results, query=req.query, state=idx['state'], backend=idx['backend'])
