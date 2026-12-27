"""Evaluate frozen, author-labeled pairs with the existing model and verifier."""
import asyncio
import hashlib
from pathlib import Path

from app.cache import check_cache_v2 as check_cache, cosine_similarity, store_in_cache, threshold_map
from research.benchmark_scalability import classifier, save
from research.test_cache import MemoryRedis

DATASET = Path('research/heldout_pairs.txt')
VERIFIER = Path('app/cache_verification.py')
FROZEN = {
    str(DATASET): '6f56d3587f655a7a7a916d72babc64a942598c53ea80a07bdf6350c7bb33f254',
    str(VERIFIER): '84777a45e882e6f96aa1c0d93c069d6985182635529d9672c574890d6a847fb3',
}


async def main():
    for path, expected in FROZEN.items():
        actual = hashlib.sha256(Path(path).read_text(encoding='utf-8').encode()).hexdigest()
        if actual != expected:
            raise ValueError(f'Frozen input changed: {path}')
    model = classifier()
    vectors = {}

    def embed(query):
        if query not in vectors:
            vectors[query] = model.encode(query)
        return vectors[query]

    rows = []
    for line in DATASET.read_text(encoding='utf-8').splitlines():
        if line.startswith('# '):
            category = line[2:]
            continue
        label, cached, query = line.split('|')
        expected = label == '1'
        vector = embed(query)
        _, tier = model.classify_embedding(vector)
        cached_vector = embed(cached)
        cosine = cosine_similarity(vector, cached_vector)
        memory = MemoryRedis()
        await store_in_cache(cached, cached, tier, memory, 1, cached_vector)
        response, _ = await check_cache(query, tier, memory, 1, vector)
        rows.append(dict(category=category, cached=cached, query=query, expected=expected,
                         tier=tier.value, cosine=cosine, threshold=threshold_map[tier],
                         legacy=cosine >= threshold_map[tier], hybrid=response is not None))
    summary = {}
    for mode in ('legacy', 'hybrid'):
        tp = sum(row['expected'] and row[mode] for row in rows)
        fp = sum(not row['expected'] and row[mode] for row in rows)
        fn = sum(row['expected'] and not row[mode] for row in rows)
        summary[mode] = dict(tp=tp, fp=fp, fn=fn, tn=len(rows)-tp-fp-fn,
                             precision=tp/(tp+fp), recall=tp/(tp+fn),
                             estimated_cost_usd=(len(rows)-tp-fp)*0.001)
    save('heldout_results', dict(summary=summary, rows=rows, backend=model.backend,
                                 embedding_calls=len(vectors), frozen=FROZEN))
    print(summary)


if __name__ == '__main__':
    asyncio.run(main())
