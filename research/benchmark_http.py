"""Time POST /query through FastAPI with real Redis and an offline provider stub."""
import asyncio
from functools import wraps
from random import Random
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from redis.asyncio import Redis

from app import main as gateway, router
from app.cache import check_cache_v2 as check_cache, entry_key, store_in_cache
from research import legacy_cache
from research.benchmark_scalability import SEEDS, SEED, classifier, percentiles, save, seed

PROBES = [
    ('exact_hit', 'What is memoization?', 'What is memoization?'),
    ('exact_hit', 'Why does bread rise?', 'Why does bread rise?'),
    ('semantic_hit', 'Define API', 'What is an API?'),
    ('miss', 'Why do flamingos stand on one leg?', None),
    ('miss', 'How should I mend a torn coat lining?', None),
    ('miss', 'What are the stages of a lunar eclipse?', None),
]


def without_reuse(function):
    @wraps(function)
    async def lookup_or_store(**kwargs):
        kwargs.pop('query_embedding', None)
        return await function(**kwargs)
    return lookup_or_store


async def main():
    model = classifier()
    embeddings = {q: model.encode(q) for q in SEEDS}
    rng = Random(SEED)
    samples = []
    calls = 0
    encode = model.encode

    def counted_encode(query):
        nonlocal calls
        calls += 1
        return encode(query)

    user = SimpleNamespace(id=uuid4().int, daily_budget_usd=10)
    gateway.app.dependency_overrides.update({
        gateway.get_current_user: lambda: user,
        gateway.get_db: lambda: None,
    })
    modes = {
        'legacy_original': (legacy_cache.check_cache, legacy_cache.store_in_cache, False),
        'legacy_reuse': (legacy_cache.check_cache, legacy_cache.store_in_cache, True),
        'hybrid_no_reuse': (check_cache, store_in_cache, False),
        'hybrid_reuse': (check_cache, store_in_cache, True),
    }
    provider = AsyncMock(return_value=dict(response='offline response', tokens_used=12,
                                            cost_usd=0.001, latency_ms=0.0))
    async with Redis(host='127.0.0.1', port=16389) as redis, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gateway.app), base_url='http://benchmark.local',
    ) as client:
        legacy_keys = await seed(redis, user.id, SEEDS, embeddings)
        legacy_values = await redis.mget(legacy_keys)
        with (
            patch.object(gateway, 'redis_client', redis),
            patch.object(gateway, 'classifier_service', model),
            patch.object(model, 'encode', counted_encode),
            patch.object(router, '_get_user_tier_target', AsyncMock(return_value=('mock', 'offline'))),
            patch.object(router, '_get_decrypted_provider_key', AsyncMock(return_value='offline')),
            patch.object(router.llm_client, 'chat', provider),
            patch.object(gateway, 'log_request', AsyncMock()),
            patch.object(gateway, 'run_evaluation', AsyncMock()),
        ):
            trials = [(mode, probe) for mode in modes for probe in PROBES]
            for repeat in range(22):
                rng.shuffle(trials)
                for mode, (kind, query, expected) in trials:
                    lookup, store, reuse = modes[mode]
                    before_calls, before_provider = calls, provider.await_count
                    with (
                        patch.object(gateway, 'check_cache', lookup if reuse else without_reuse(lookup)),
                        patch.object(gateway, 'store_in_cache', store if reuse else without_reuse(store)),
                    ):
                        started = perf_counter()
                        response = await client.post('/query', json={'query': query})
                        elapsed = (perf_counter() - started) * 1000
                    response.raise_for_status()
                    body = response.json()
                    hit = expected is not None
                    assert (body['cache_hit'], body['response']) == (
                        hit, expected if hit else 'offline response'
                    ), (mode, query, body)
                    assert provider.await_count - before_provider == int(not hit)
                    if not hit:
                        if mode.startswith('legacy'):
                            for key, value in zip(legacy_keys, legacy_values):
                                await redis.set(key, value, ex=600)
                        else:
                            await redis.delete(entry_key(user.id, query))
                    if repeat >= 2:
                        samples.append(dict(mode=mode, kind=kind, query=query, hit=hit, ms=elapsed,
                                            embeddings=calls - before_calls, provider_calls=int(not hit)))
        keys = [key async for key in redis.scan_iter(match=f'user:{user.id}:cache:*')]
        await redis.delete(*keys)
    summary = {}
    for mode in modes:
        summary[mode] = {}
        for group in ('hit', 'exact_hit', 'semantic_hit', 'miss'):
            rows = [s for s in samples if s['mode'] == mode and
                    (s['kind'] == group or (group == 'hit' and s['hit']))]
            summary[mode][group] = dict(n=len(rows), ms=percentiles([s['ms'] for s in rows]),
                                        embeddings=sum(s['embeddings'] for s in rows),
                                        provider_calls=sum(s['provider_calls'] for s in rows))
    save('http_results', dict(summary=summary, samples=samples, seed=SEED, backend=model.backend))
    print(summary)


if __name__ == '__main__':
    asyncio.run(main())
