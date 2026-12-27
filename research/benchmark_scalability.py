"""Shared workloads and real Redis measurements using the cached MiniLM."""
import asyncio
import json
import random
from itertools import product
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from redis.asyncio import Redis

from app.cache import _check_cache, check_cache_v2 as check_cache, store_in_cache
from app.cache_verification import verify
from app.classifier import get_classifier
from app.models import ComplexityTier
from research.legacy_cache import check_cache as legacy

SEED = 48291
SEEDS = [
    'What is an API?', 'What is DNS?', '10-5', 'Convert 10 km to miles',
    'What is memoization?', 'What is a mutex?', 'How does a cache expire?',
    'Why does bread rise?', 'How do I clean a cast iron pan?', 'What causes tides?',
]
PROBES = [
    ('exact', 'What is memoization?', SEEDS[4]),
    ('exact', 'What is DNS?', SEEDS[1]),
    ('semantic', 'Define API', SEEDS[0]),
    ('semantic', 'Define DNS', SEEDS[1]),
    ('arithmetic', 'Calculate 10 minus 5', SEEDS[2]),
    ('hard_negative', '5-10', None),
    ('hard_negative', 'Convert 10 miles to km', None),
    ('miss', 'Why do flamingos stand on one leg?', None),
    ('miss', 'How should I mend a torn coat lining?', None),
]
TOPICS = """PostgreSQL|SQLite|Redis|Kafka|RabbitMQ|Docker|Kubernetes|Nginx|Linux|Windows|
macOS|Python|Rust|Go|Java|CSharp|TypeScript|JavaScript|React|Vue|Svelte|Django|
FastAPI|Flask|Spring Boot|Git|Subversion|Terraform|Ansible|Selenium|Playwright|
Pandas|NumPy|Scikit learn|PyTorch|TensorFlow|Parquet|Avro|Protobuf|GraphQL|
OpenAPI|gRPC|HTTP|DNS|WebSockets|Prometheus|Grafana|Elasticsearch|MongoDB|
Cassandra|DynamoDB|BigQuery|Snowflake|Spark|Hadoop|Airflow|Celery|IIS|Apache|
Cloudflare|Varnish|HAProxy|Jenkins|Gradle|Maven|CMake|Ninja|GCC|Clang|LLVM|
FFmpeg|ImageMagick|OpenCV|Blender|Godot|Unity|Unreal Engine|Figma|Inkscape|
Postman|VS Code|Vim|Emacs|Zsh|PowerShell|Bash|Fish|Jupyter|LaTeX|Markdown|
Deno|Node.js|Bun|Vite|Webpack|Rollup|Parcel|ESLint|Prettier|Pip|Poetry|Conda|
Homebrew|Nix|Flatpak|Ubuntu|Debian|Fedora|Alpine Linux|FreeBSD|OpenBSD"""
INTENTS = [
    'How do I troubleshoot a slow build in {}?',
    'How do I upgrade {} without downtime?',
    'What gets logged by default in {}?',
    'What should I back up before changing {}?',
    'How can I monitor memory usage in {}?',
    'How do I automate setup for {}?',
    'How do I find the current version of {}?',
    'How can I tell whether {} is running?',
    'How do I configure a proxy for {}?',
    'Where are configuration files stored in {}?',
]


def classifier():
    service = get_classifier()
    if service.backend == 'torch':
        service._torch.set_num_threads(1)
    return service


async def sequential_records(redis, pattern):
    async for key in redis.scan_iter(match=pattern):
        yield await redis.get(key)


async def original(query, tier, redis_client, user_id, query_embedding=None):
    return await _check_cache(query, tier, redis_client, user_id, query_embedding,
                              sequential_records, verify)


async def seed(redis, tenant, queries, embeddings):
    old_keys = [f'user:{tenant}:cache:{suffix}' for suffix in ('embeddings', 'responses')]
    await redis.set(old_keys[0], json.dumps([embeddings[q].tolist() for q in queries]), ex=600)
    await redis.set(old_keys[1], json.dumps(queries), ex=600)
    for query in queries:
        await store_in_cache(query, query, ComplexityTier.SIMPLE, redis, tenant, embeddings[query])
    return old_keys


def percentiles(values):
    return np.percentile(values, [50, 95, 99]).round(3).tolist()


def save(name, data):
    Path(f'research/{name}.json').write_text(json.dumps(data, indent=2), encoding='utf-8')


async def main():
    rng = random.Random(SEED)
    fillers = [intent.format(topic.strip()) for intent, topic in product(INTENTS, TOPICS.split('|'))]
    rng.shuffle(fillers)
    queries = SEEDS + fillers[:990]
    model = classifier()
    embeddings = {q: model.encode(q) for q in dict.fromkeys(queries + [p[1] for p in PROBES])}
    policies = {'legacy': legacy, 'original_hybrid': original, 'batched_hybrid': check_cache}
    samples = []
    async with Redis(host='127.0.0.1', port=16389) as redis:
        for size in (10, 100, 500, 1000):
            tenant = uuid4().int
            await seed(redis, tenant, queries[:size], embeddings)
            trials = [(name, probe) for name in policies for probe in PROBES]
            for repeat in range(9):
                rng.shuffle(trials)
                for name, (kind, query, expected) in trials:
                    vector = embeddings[query]
                    _, tier = model.classify_embedding(vector)
                    start = perf_counter()
                    response, score = await policies[name](query, tier, redis, tenant, vector)
                    elapsed = (perf_counter() - start) * 1000
                    if name != 'legacy':
                        assert response == expected, (name, query, response, score)
                    if repeat:
                        samples.append(dict(size=size, policy=name, kind=kind, query=query,
                                            expected=expected, response=response, score=score, ms=elapsed))
            keys = [key async for key in redis.scan_iter(match=f'user:{tenant}:cache:*')]
            await redis.delete(*keys)
            print(f'Completed size {size}', flush=True)
    summary = {size: {name: {kind: percentiles([
        s['ms'] for s in samples if s['size'] == size and s['policy'] == name
        and (kind == 'all' or s['kind'] == kind)
    ]) for kind in ['all', *dict.fromkeys(p[0] for p in PROBES)]} for name in policies}
               for size in (10, 100, 500, 1000)}
    save('scalability_results', dict(summary=summary, samples=samples, seed=SEED,
                                     embedding_calls=len(embeddings), backend=model.backend))


if __name__ == '__main__':
    asyncio.run(main())
