"""Evaluate the frozen v3 dataset and replay earlier scores for development."""
import asyncio
import hashlib
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter_ns

import numpy as np

from app.cache import _candidate_records, _check_cache, cosine_similarity, store_in_cache, threshold_map
from app.cache_verification import arithmetic, eligible, verify as verify_v2
from app.cache_verification_v3 import verify as verify_v3
from research.benchmark_scalability import classifier, save
from research.legacy_cache import check_cache as legacy_check
from research.test_cache import MemoryRedis

ROOT = Path('research')
VERIFIERS = {'hybrid_v2': verify_v2, 'hybrid_v3': verify_v3}


def metrics(rows, mode):
    tp = sum(r['expected'] and r[mode] for r in rows)
    fp = sum(not r['expected'] and r[mode] for r in rows)
    fn = sum(r['expected'] and not r[mode] for r in rows)
    return dict(tp=tp, fp=fp, fn=fn, tn=len(rows)-tp-fp-fn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn), estimated_cost_usd=(len(rows)-tp-fp)*0.001)


def unordered(left, right):
    # Development comparator only. Retain case and structured gating, but drop order.
    def words(text):
        return sorted(w for w in re.findall(r"[A-Za-z]+", text)
                      if w.lower() not in {'what', 'is', 'the', 'a', 'an', 'define', 'explain'})
    return eligible(left) and eligible(right) and bool(words(left)) and words(left) == words(right)


def development():
    rows = json.loads((ROOT / 'heldout_results.json').read_text())['rows']
    for row in rows:
        left, right = row['cached'], row['query']
        ast = arithmetic(left)
        bypass = left == right or (ast is not None and ast == arithmetic(right))
        row['hybrid_v2'] = row['hybrid']
        row['hybrid_v3'] = bypass or (row['legacy'] and verify_v3(left, right))
        row['unordered'] = bypass or (row['legacy'] and unordered(left, right))
    modes = ('legacy', 'hybrid_v2', 'hybrid_v3', 'unordered')
    directional_probe = ('Replace tabs with spaces.', 'Replace spaces with tabs.')
    return dict(summary={mode: metrics(rows, mode) for mode in modes},
                symmetric_token_probe=dict(queries=directional_probe,
                                           unordered_allows=unordered(*directional_probe),
                                           v3_allows=verify_v3(*directional_probe)),
                recovered=[row for row in rows if row['expected'] and row['hybrid_v3']
                           and not row['hybrid_v2']])


async def main():
    frozen = json.loads((ROOT / 'v3_freeze.json').read_text())
    for name, fingerprint in frozen.items():
        data = Path(name).read_text(encoding='utf-8').encode()
        if hashlib.sha256(data).hexdigest() != fingerprint:
            raise ValueError(f'Frozen input changed: {name}')
    model = classifier()
    vectors = {}
    rng = Random(6223)

    def embed(text):
        if text not in vectors:
            vectors[text] = model.encode(text)
        return vectors[text]

    rows = []
    timings = {name: [] for name in VERIFIERS}
    candidates = {name: 0 for name in VERIFIERS}
    for line in (ROOT / 'heldout_v3_pairs.txt').read_text().splitlines():
        if line.startswith('# '):
            category = line[2:]
            continue
        label, cached, query = line.split('|')
        a, b = embed(cached), embed(query)
        _, tier = model.classify_embedding(b)
        cosine = cosine_similarity(a, b)
        memory = MemoryRedis()
        await store_in_cache(cached, cached, tier, memory, 1, a)
        await memory.set('user:1:cache:embeddings', json.dumps([a.tolist()]))
        await memory.set('user:1:cache:responses', json.dumps([cached]))
        response, _ = await legacy_check(query, tier, memory, 1, b)
        row = dict(category=category, cached=cached, query=query, expected=label == '1',
                   cosine=cosine, threshold=threshold_map[tier], tier=tier.value,
                   legacy=response is not None)
        order = list(VERIFIERS)
        for repeat in range(31):
            rng.shuffle(order)
            for name in order:
                verifier = VERIFIERS[name]

                def timed(left, right):
                    start = perf_counter_ns()
                    result = verifier(left, right)
                    elapsed = (perf_counter_ns() - start) / 1000
                    if repeat:
                        timings[name].append(elapsed)
                    else:
                        candidates[name] += 1
                    return result

                response, _ = await _check_cache(query, tier, memory, 1, b,
                                                  _candidate_records, timed)
                hit = response is not None
                if repeat:
                    assert row[name] == hit
                else:
                    row[name] = hit
        rows.append(row)
    summary = {name: metrics(rows, name) for name in ('legacy', *VERIFIERS)}
    for name, samples in timings.items():
        summary[name]['verification_us'] = dict(
            calls=len(samples), candidates=candidates[name],
            p50_p95_p99=np.percentile(samples, [50, 95, 99]).tolist())
    output = dict(summary=summary, rows=rows, frozen=frozen, backend=model.backend,
                  embedding_calls=len(vectors), development=development())
    save('heldout_v3_results', output)
    print(json.dumps(summary, indent=2))
    print(json.dumps(output['development']['summary'], indent=2))


if __name__ == '__main__':
    asyncio.run(main())
