import asyncio
import fnmatch
import json
import time
import unittest
from app.cache import check_cache, check_cache_v2, store_in_cache, entry_key
from app.models import ComplexityTier

class MemoryRedis:
    def __init__(self): self.data = {}; self.expires = {}
    async def get(self,key):
        if self.expires.get(key,float('inf')) <= time.monotonic(): return None
        return self.data.get(key)
    async def set(self,key,value,ex=None):
        self.data[key]=value
        if ex: self.expires[key]=time.monotonic()+ex
    async def scan_iter(self,match):
        for key in list(self.data):
            if fnmatch.fnmatchcase(key,match): yield key
    async def scan(self, cursor, match, count):
        keys = list(self.data)
        end = min(cursor + count, len(keys))
        return (end if end < len(keys) else 0,
                [key for key in keys[cursor:end] if fnmatch.fnmatchcase(key, match)])
    async def mget(self, keys):
        return [await self.get(key) for key in keys]

class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_isolation_expiry_and_ast(self):
        r=MemoryRedis(); tier=ComplexityTier.SIMPLE
        await store_in_cache('2+2','4',tier,r,1,[1.,0.])
        self.assertEqual((await check_cache('Calculate 2 plus 2',tier,r,1,[0.,1.]))[0],'4')
        self.assertIsNone((await check_cache('2-2',tier,r,1,[1.,0.]))[0])
        self.assertIsNone((await check_cache('2+2',tier,r,2,[1.,0.]))[0])
        r.expires[entry_key(1,'2+2')]=0
        self.assertIsNone((await check_cache('2+2',tier,r,1,[1.,0.]))[0])
        self.assertIsNone((await check_cache('Calculate 2 plus 2',tier,r,1,[1.,0.]))[0])
    async def test_rejected_top_candidate(self):
        r=MemoryRedis(); tier=ComplexityTier.SIMPLE
        await store_in_cache('What is Python 2?','wrong',tier,r,1,[1.,0.])
        await store_in_cache('What is an API?','right',tier,r,1,[.99,.01])
        self.assertEqual((await check_cache('Define API',tier,r,1,[1.,0.]))[0],'right')
    async def test_legacy_miss(self):
        r=MemoryRedis(); r.data['user:1:cache:embeddings']='[[1,0]]';r.data['user:1:cache:responses']='["unsafe"]'
        self.assertIsNone((await check_cache('Define API',ComplexityTier.SIMPLE,r,1,[1.,0.]))[0])

    async def test_scan_continues_after_empty_tenant_page(self):
        redis = MemoryRedis()
        tier = ComplexityTier.SIMPLE
        for index in range(128):
            await store_in_cache(f'Other tenant {index}', 'other', tier, redis, 2, [1., 0.])
        await store_in_cache('What is DNS?', 'local', tier, redis, 1, [1., 0.])
        result, _ = await check_cache('Define DNS', tier, redis, 1, [1., 0.])
        self.assertEqual(result, 'local')

    async def test_v3_rejects_case_collision_on_cache_path(self):
        redis = MemoryRedis()
        tier = ComplexityTier.SIMPLE
        await store_in_cache('What does USER contain?', 'uppercase', tier, redis, 1, [1., 0.])
        query = 'What does user contain?'
        old, _ = await check_cache_v2(query, tier, redis, 1, [1., 0.])
        new, _ = await check_cache(query, tier, redis, 1, [1., 0.])
        self.assertEqual(old, 'uppercase')
        self.assertIsNone(new)

if __name__=='__main__': unittest.main()
