# routes/memory_search.py

import json
import logging
from typing import Optional

import numpy as np
from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel

import config

logger = logging.getLogger(config.LOGGER_NAME)

api_router = APIRouter(prefix="/api/memory-search")
view_router = APIRouter(prefix="/memory-search")

# Module-level index — built once per server start, rebuilt on demand.
_index: Optional[dict] = None


# ──────────────────────────────────────────────────────────────────────────────
# Embedding backend — uses sentence-transformers if available, falls back to
# TF-IDF cosine similarity so the page works without GPU deps.
# ──────────────────────────────────────────────────────────────────────────────

def _get_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        def embed(texts: list[str]) -> np.ndarray:
            return model.encode(texts, normalize_embeddings=True)
        return embed, "sentence-transformers/all-MiniLM-L6-v2"
    except ImportError:
        pass

    from sklearn.feature_extraction.text import TfidfVectorizer

    _vectorizer = TfidfVectorizer(max_features=8192, sublinear_tf=True)
    _fitted = False

    def embed_tfidf(texts: list[str]) -> np.ndarray:
        nonlocal _fitted
        if not _fitted:
            mat = _vectorizer.fit_transform(texts)
            _fitted = True
        else:
            mat = _vectorizer.transform(texts)
        arr = mat.toarray().astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    return embed_tfidf, "tfidf-fallback"


# ──────────────────────────────────────────────────────────────────────────────
# Index construction
# ──────────────────────────────────────────────────────────────────────────────

def _load_locked_conversations() -> list[dict]:
    conv_dir = config.DATA_PATH / "conversations"
    if not conv_dir.exists():
        return []
    convs = []
    for path in sorted(conv_dir.glob("*.json")):
        try:
            with open(path) as f:
                c = json.load(f)
            if c.get("status") == "locked":
                convs.append(c)
        except Exception:
            pass
    return convs


def _build_index() -> dict:
    embed, model_name = _get_embedder()
    convs = _load_locked_conversations()

    # ── Turn-pair index ──────────────────────────────────────────────────────
    # One record per assistant turn, paired with the preceding user turn.
    turn_records = []
    for conv in convs:
        messages = conv.get("messages", [])
        title = conv.get("title", "")
        conv_id = conv.get("id", "")

        for i, msg in enumerate(messages):
            if msg["role"] != "assistant":
                continue

            prior_msg = messages[i - 1] if i > 0 else None
            prior = prior_msg["content"] if prior_msg else ""
            user_name = (prior_msg.get("user_name") or config.USER_NAME) if prior_msg else config.USER_NAME
            content = msg["content"]
            pair_text = f"{prior}\n{content}".strip() if prior else content

            turn_records.append({
                "conv_id": conv_id,
                "conv_title": title,
                "turn_index": i,        # index of the assistant turn in messages[]
                "user_name": user_name,
                "user_turn": prior,
                "assistant_turn": content,
                "pair_text": pair_text,
            })

    # ── Conversation-level index ─────────────────────────────────────────────
    # One record per conversation: concatenated assistant turns as the search
    # text, plus the full messages list for window extraction.
    conv_records = []
    for conv in convs:
        messages = conv.get("messages", [])
        asst_text = " ".join(
            m["content"] for m in messages if m["role"] == "assistant"
        )
        conv_records.append({
            "conv_id": conv.get("id", ""),
            "conv_title": conv.get("title", ""),
            "messages": messages,
            "asst_text": asst_text,
        })

    if not turn_records:
        return {
            "turn_records": [],
            "turn_embeddings": None,
            "conv_records": [],
            "conv_embeddings": None,
            "model": model_name,
            "conv_count": 0,
        }

    turn_embeddings = embed([r["pair_text"] for r in turn_records])
    conv_embeddings = embed([r["asst_text"] for r in conv_records])

    logger.info(
        f"Memory index built: {len(turn_records)} turn-pairs, "
        f"{len(conv_records)} conversations ({model_name})"
    )

    return {
        "turn_records": turn_records,
        "turn_embeddings": turn_embeddings,
        "conv_records": conv_records,
        "conv_embeddings": conv_embeddings,
        "model": model_name,
        "conv_count": len(conv_records),
    }


def _get_index() -> dict:
    global _index
    if _index is None:
        _index = _build_index()
    return _index


# ──────────────────────────────────────────────────────────────────────────────
# Window extraction
# ──────────────────────────────────────────────────────────────────────────────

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

def _two_stage_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Stage 1: rank conversations by cosine similarity of concatenated assistant turns.
    Stage 2: within each top conversation, find the best-scoring turn-pair and
             extract a window of turns around it.
    Returns up to top_k results, each with a window of turns.
    """
    idx = _get_index()
    if not idx["conv_records"] or idx["conv_embeddings"] is None:
        return []

    embed, _ = _get_embedder()
    q_vec = embed([query])[0]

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


@api_router.get("/status")
def index_status():
    idx = _get_index()
    return {
        "turn_pairs": len(idx["turn_records"]),
        "conversations": idx["conv_count"],
        "model": idx["model"],
    }


@api_router.post("/rebuild")
def rebuild_index():
    global _index
    _index = _build_index()
    return {
        "turn_pairs": len(_index["turn_records"]),
        "conversations": _index["conv_count"],
        "model": _index["model"],
    }


@api_router.post("/search")
def search(req: SearchRequest):
    results = _two_stage_search(req.query, top_k=max(1, min(req.top_k, 10)))
    return {"results": results, "query": req.query}
