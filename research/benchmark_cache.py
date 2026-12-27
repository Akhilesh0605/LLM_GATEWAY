"""Offline controlled pair benchmark. Run from repository root: python -m research.benchmark_cache."""
import asyncio
import json
import time
from pathlib import Path
import numpy as np
from app.classifier import get_classifier
from app.cache import cosine_similarity, threshold_map
from app.cache_verification import arithmetic, verify


def dataset():
    rows = [('2+2','2-2',False),('What is 2+2?','What is 2-2?',False),('10-5','5-10',False),('Convert 10 km to miles','Convert 10 miles to km',False),('What is Python 2?','What is Python 3?',False),('What is an API?','Define API',True),('2+2','Calculate 2 plus 2',True)]
    for n in range(1,66):
        rows.extend([(f'{n}+2',f'Calculate {n} plus 2',True),
                     (f'{n}+2',f'{n}-2',False),
                     (f'What is Python {n}?',f'What is Python {n+1}?',False),
                     (f'Convert {n} km to miles',f'Convert {n} miles to km',False)])
    concepts = ['API','HTTP','DNS','TCP','UDP','JSON','XML','HTML','CSS','SQL','database','compiler','interpreter','recursion','iteration','variable','constant','function','class','object','inheritance','polymorphism','encapsulation','abstraction','interface','protocol','server','client','browser','cookie','session','authentication','authorization','encryption','hashing','compression','serialization','deserialization','concurrency','parallelism','thread','process','deadlock','semaphore','mutex','queue','stack','array','linked list','binary tree','graph','heap','sorting','searching','index','transaction','rollback','commit','replication','partitioning']
    for i, concept in enumerate(concepts):
        rows.append((f'What is {concept}?',f'Define {concept}',True))
        rows.append((f'What is {concept}?',f'What is {concepts[(i+1)%len(concepts)]}?',False))
    return rows


def main():
    c=get_classifier()
    rows=dataset()
    Path('research/pairs.json').write_text(json.dumps(rows,indent=2))
    output=[]
    from research.test_cache import MemoryRedis
    from research.legacy_cache import check_cache as legacy_check
    from app.cache import check_cache_v2 as check_cache, store_in_cache
    async def replay(left,right,a,b,tier):
        old=MemoryRedis(); new=MemoryRedis()
        old.data['user:1:cache:embeddings']=json.dumps([a.tolist()])
        old.data['user:1:cache:responses']=json.dumps([f'CONTROLLED answer for {left}'])
        await store_in_cache(left,f'CONTROLLED answer for {left}',tier,new,1,a)
        measurements={}
        for name,func,client in [('baseline',legacy_check,old),('hybrid',check_cache,new)]:
            start=time.perf_counter()
            response,score=await func(right,tier,client,1,b)
            measurements[name]={'lookup_ms':(time.perf_counter()-start)*1000,'response':response,'score':score}
        return measurements
    for left,right,label in rows:
        t=time.perf_counter(); a=c.encode(left); b=c.encode(right); encode_ms=(time.perf_counter()-t)*1000
        _,tier=c.classify_embedding(b); threshold=threshold_map[tier]
        score=cosine_similarity(a,b)
        t=time.perf_counter(); valid=verify(left,right); verification_ms=(time.perf_counter()-t)*1000
        canonical=arithmetic(left)
        decisions={'baseline':score>=threshold,'strict_095':score>=max(.95,threshold),'strict_098':score>=max(.98,threshold),'exact':left==right,'verified':score>=threshold and valid,'hybrid':left==right or (canonical is not None and canonical==arithmetic(right)) or (score>=threshold and valid)}
        response=f'CONTROLLED answer for {left}'
        output.append(dict(cached_query=left,query=right,expected_hit=label,score=score,threshold=threshold,tier=tier.value,decisions=decisions,returned_response={k:response if v else None for k,v in decisions.items()},verification_ms=verification_ms,pair_embedding_ms=encode_ms,replay=asyncio.run(replay(left,right,a,b,tier))))
    summary={}
    for mode in output[0]['decisions']:
        tp=sum(r['expected_hit'] and r['decisions'][mode] for r in output)
        fp=sum(not r['expected_hit'] and r['decisions'][mode] for r in output)
        summary[mode]=dict(correct_hits=tp,false_positive_hits=fp,precision=tp/(tp+fp) if tp+fp else None,hit_rate=(tp+fp)/len(output),preserved=sum(r['expected_hit'] and r['decisions']['baseline'] and r['decisions'][mode] for r in output),recovered=sum(r['expected_hit'] and not r['decisions']['baseline'] and r['decisions'][mode] for r in output),llm_calls_avoided=tp+fp,estimated_cost_usd=(len(output)-tp-fp)*.001)
    result=dict(model=c.backend,rows=output,summary=summary,verification_percentiles_ms=np.percentile([r['verification_ms'] for r in output],[50,95]).tolist(),embedding_inferences=len(rows)*2,cost_assumption='Illustrative fixed $0.001/miss; not live provider pricing',limitations=['Template-generated labels, not independently human reviewed','Pairwise single-entry cache simulation; no Redis or HTTP latency measured','No paid LLM calls; avoided calls are simulated'])
    Path('research/results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))

if __name__=='__main__': main()
