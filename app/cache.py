# app/cache.py
"""
Tenant-Isolated Semantic Cache Engine.
Uses cosine similarity over pre-computed MiniLM vector embeddings.
Avoids duplicate transformer allocation in memory.
"""

import hashlib
import json
import numpy as np
import redis.asyncio as redis
from typing import Tuple, List, Optional, Union

from app.config import get_settings
from app.models import ComplexityTier
from app.cache_verification import arithmetic, verify
from app.cache_verification_v3 import verify as verify_v3

settings = get_settings()

threshold_map = {
    ComplexityTier.SIMPLE: settings.SIMILARITY_THRESHOLD_SIMPLE,
    ComplexityTier.MEDIUM: settings.SIMILARITY_THRESHOLD_MEDIUM,
    ComplexityTier.COMPLEX: settings.SIMILARITY_THRESHOLD_COMPLEX,
}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculates cosine similarity between two 1D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def get_embedding(text: str) -> np.ndarray:
    """
    Helper to access the singleton classifier's embedder to prevent loading
    duplicate 400MB SentenceTransformer models into RAM.
    """
    from app.classifier import get_classifier
    return get_classifier().encode(text)


# Versioned entries prevent unverifiable legacy records from being reused.
def entry_key(user_id, query):
    return f"user:{user_id}:cache:v2:" + hashlib.sha256(query.encode()).hexdigest()


async def _candidate_records(redis_client, pattern):
    # SCAN's count is a hint. Slice each page to bound MGET's payload.
    cursor = 0
    while True:
        cursor, keys = await redis_client.scan(cursor, match=pattern, count=128)
        for start in range(0, len(keys), 128):
            for record in await redis_client.mget(keys[start:start + 128]):
                yield record
        if cursor == 0:
            return


async def check_cache(query, tier, redis_client, user_id, query_embedding=None):
    return await _check_cache(query, tier, redis_client, user_id, query_embedding,
                              _candidate_records, verify_v3)


async def check_cache_v2(query, tier, redis_client, user_id, query_embedding=None):
    """Historical policy for reproducing the v2 experiments."""
    return await _check_cache(query, tier, redis_client, user_id, query_embedding,
                              _candidate_records, verify)


async def _check_cache(query, tier, redis_client, user_id, query_embedding, read_candidates,
                       verifier):
    raw = await redis_client.get(entry_key(user_id, query))
    if raw:
        try:
            entry = json.loads(raw)
            if entry["query"] == query:
                return entry["response"], 1.0
        except (ValueError, KeyError, TypeError):
            pass
    emb = get_embedding(query) if query_embedding is None else np.asarray(query_embedding)
    candidates = []
    canonical = arithmetic(query)
    async for raw in read_candidates(redis_client, f"user:{user_id}:cache:v2:*"):
        if not raw:
            continue
        try:
            entry = json.loads(raw)
            other = entry["query"]
            if canonical is not None and canonical == arithmetic(other):
                return entry["response"], 1.0
            score = cosine_similarity(emb, np.asarray(entry["embedding"], dtype=np.float32))
            candidates.append((score, other, entry["response"]))
        except (ValueError, KeyError, TypeError):
            continue
    candidates.sort(key=lambda x: x[0], reverse=True)
    for score, other, response in candidates:
        if score < threshold_map[tier]:
            break
        if verifier(query, other):
            return response, score
    return None, candidates[0][0] if candidates else 0.0


async def store_in_cache(query, response, tier, redis_client, user_id, query_embedding=None):
    emb = get_embedding(query) if query_embedding is None else np.asarray(query_embedding)
    ttl = {ComplexityTier.SIMPLE: settings.CACHE_TTL_SIMPLE,
           ComplexityTier.MEDIUM: settings.CACHE_TTL_MEDIUM,
           ComplexityTier.COMPLEX: settings.CACHE_TTL_COMPLEX}[tier]
    entry = {"query": query, "response": response, "embedding": emb.tolist(), "schema": 2}
    await redis_client.set(entry_key(user_id, query), json.dumps(entry), ex=ttl)
