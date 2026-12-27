"""Uses only the disposable localhost Redis started for this experiment."""
import asyncio
import json
import time
from pathlib import Path
import numpy as np
from redis.asyncio import Redis
from app.classifier import get_classifier
from app.cache import check_cache_v2 as check_cache, store_in_cache
from research.legacy_cache import check_cache as baseline

async def main():
    c=get_classifier(); r=Redis(host='127.0.0.1',port=16389)
    await r.ping()
    data=json.loads(Path('research/results.json').read_text())
    measurements=[]
    for i,row in enumerate(data['rows']):
        user_id=900000+i
        a=c.encode(row['cached_query']); start=time.perf_counter(); b=c.encode(row['query']); embedding_ms=(time.perf_counter()-start)*1000
        _,tier=c.classify_embedding(b)
        keys=[f'user:{user_id}:cache:embeddings',f'user:{user_id}:cache:responses']
        await r.set(keys[0],json.dumps([a.tolist()]),ex=600)
        await r.set(keys[1],json.dumps([f"CONTROLLED answer for {row['cached_query']}"]),ex=600)
        await store_in_cache(row['cached_query'],f"CONTROLLED answer for {row['cached_query']}",tier,r,user_id,a)
        record={'pair':i,'embedding_ms':embedding_ms}
        for mode,func in [('baseline',baseline),('hybrid',check_cache)]:
            samples=[]
            for repeat in range(5):
                t=time.perf_counter(); response,_=await func(row['query'],tier,r,user_id,b); samples.append((time.perf_counter()-t)*1000)
                assert (response is not None)==row['decisions'][mode]
            record[mode]=samples
        owned=[key async for key in r.scan_iter(match=f'user:{user_id}:cache:*')]
        if owned: await r.delete(*owned)
        measurements.append(record)
    await r.aclose()
    summary={mode:np.percentile([x for row in measurements for x in row[mode]],[50,95]).tolist() for mode in ['baseline','hybrid']}
    Path('research/redis_results.json').write_text(json.dumps({'summary_p50_p95_ms':summary,'samples':measurements,'scope':'localhost Docker Redis; one entry per tenant; precomputed embedding; five repeats; baseline always first'},indent=2))
    print(summary)

if __name__=='__main__': asyncio.run(main())
