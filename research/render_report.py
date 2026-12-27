import json
from pathlib import Path
r=json.loads(Path('research/results.json').read_text())
rows=r['rows']
def percentiles(values):
    values=sorted(values)
    return [values[round((len(values)-1)*p)] for p in [.5,.95]]
lines=['# Semantic cache experiment — preliminary findings','',
'## Scope and evidence','',
'Actual cached all-MiniLM-L6-v2 embeddings, Torch backend, and configured tier thresholds were used. No LLM or provider API was called. No production Redis keys were read or written. The original cache implementation is preserved in `legacy_cache.py`.',
'',f'The dataset contains {len(rows)} pairs. Labels are assigned from arithmetic meaning and definition identity independently of model scores. However, these are author-generated, heavily templated examples, not 250 independently reviewed research examples. They are a preliminary engineering benchmark and do not meet the requested independent-labeling standard. No held-out validation or confidence interval is claimed.',
'', '## Reproduction','', '| Cached query | Incoming query | Cosine | Threshold | Expected hit | Actual baseline hit | Baseline response |','|---|---|---:|---:|---|---|---|']
for x in rows[:7]: lines.append(f"| {x['cached_query']} | {x['query']} | {x['score']:.6f} | {x['threshold']} | {x['expected_hit']} | {x['decisions']['baseline']} | {x['returned_response']['baseline']} |")
lines += ['', '## Comparison','', '| Approach | Correct hits | False hits | Preserved | Recovered | Hit rate | Precision | Estimated cost |','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,s in r['summary'].items(): lines.append(f"| {k} | {s['correct_hits']} | {s['false_positive_hits']} | {s['preserved']} | {s['recovered']} | {s['hit_rate']:.3%} | {s['precision']} | ${s['estimated_cost_usd']:.3f} |")
lines += ['', 'All approaches receive the same single cached entry for each pair. Strict thresholds are max(configured threshold, 0.95/0.98). Controlled response strings identify the source query; they are not model-generated answers. There are no exact duplicates, so the exact-only baseline is disadvantaged. Avoided LLM calls equal total hits, including incorrect hits, and are simulated rather than actual provider traffic.', '',
'Cost uses a fixed illustrative $0.001 per miss for every approach, with no verifier API charge. This is a sensitivity assumption, not a provider quote or token measurement. Hybrid estimated cost is higher than the unsafe baseline because it correctly rejects false hits; zero additional verification calls does not imply unchanged total API cost.', '', '## Latency and inference','',f"Verifier P50/P95: {r['verification_percentiles_ms'][0]:.4f}/{r['verification_percentiles_ms'][1]:.4f} ms. One measurement per pair, without repeated randomized trials."]
for mode in ['baseline','hybrid']:
    p=percentiles([x['replay'][mode]['lookup_ms'] for x in rows]);lines.append(f'{mode} actual cache-function lookup P50/P95 with in-memory Redis substitute and supplied embeddings: {p[0]:.4f}/{p[1]:.4f} ms.')
lines += [f"Benchmark embedding calls: {r['embedding_inferences']} (two per pair, reused across policies).",'',
'These are NOT end-to-end Redis/network/HTTP latency results. The benchmark measures cache-function execution separately from embeddings. Pipeline inspection shows legacy inference count 2 per hit and 3 per miss; updated pipeline uses 1 per request. These pipeline counts are code-path analysis, not instrumented request measurements. Verification and reuse are separate code changes; all policy comparisons use identical precomputed embeddings, avoiding attribution of reuse speedups to verification.', '',
'## Implementation','',
'Exact query matching precedes AST matching. Arithmetic accepts a bounded whitelist of literal binary/unary expressions and preserves operand order and grouping, without evaluating code or normalizing commutative expressions. All candidates above threshold are checked, allowing lower-ranked valid matches. Original queries are retained in atomic per-entry Redis records under a tenant-specific v2 namespace, with per-entry expiry. Legacy entries without query metadata are intentionally cold misses. No old keys are deleted. Concurrent distinct inserts no longer overwrite a shared JSON array. Routing code is unchanged; the request handler reuses its embedding and measures elapsed cache-path time.', '',
'Unsupported digits, unit conversions, negation and structured syntax require exact matching. Eligible natural-language queries additionally require matching ordered content words after removing a small definition-oriented stopword set. This is a conservative lexical gate, not a general logical equivalence proof. It sacrifices synonyms and can still confuse case-sensitive entities or meaning carried by removed words. AST canonicalization supports syntax identity, not general algebraic equivalence. Inputs longer than the embedding truncation window remain a concern for future eligibility policy.', '',
'Baseline Redis uses two parallel JSON arrays and resets tenant-wide expiry on every insert. The new per-entry expiry prevents inserts extending unrelated entries. It uses SCAN plus sequential GETs: large-cache/network latency may increase significantly. A bounded indexed candidate store or pipelining needs further measurement before deployment. No production readiness claim is made.', '',
'Existing local configuration rejected unrelated .env keys; settings now ignore extras. The Torch checkpoint loader used fc-prefixed keys for an unprefixed Sequential module; that mapping was repaired to enable the actual classifier. No weights or thresholds were changed.', '',
'## Reproduce','',
'Use Python 3.12 with repository dependencies plus the existing development Torch/sentence-transformers environment and cached MiniLM model. Set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Run from the repository root:', '',
'```powershell',
'$env:PYTHONPATH="$PWD/llm-gateway/Lib/site-packages"',
'$env:HF_HUB_OFFLINE="1"',
'$env:TRANSFORMERS_OFFLINE="1"',
'py -3.12 -m research.benchmark_cache',
'py -3.12 -m unittest research.test_verification research.test_cache',
'python research/render_report.py',
'```', '',
'Eight regression tests passed. They cover operators, operand order, precedence, unsupported syntax, negation, versions, unit direction, paraphrases, tenant separation, expiry, legacy misses and multiple-candidate recovery. Bytecode compilation and diff whitespace checks passed.', '',
'## Remaining work before publication','',
'Obtain independent labels and diverse held-out natural-language positives, exact duplicates, units, negation, dates, named entities, argument reversal and ambiguity examples. Run a shared multi-entry retrieval benchmark at realistic cache sizes; current multi-candidate coverage is a regression test only. Measure real isolated Redis and HTTP latency, instrument embedding counts, randomize repeated trials, and evaluate reuse independently. Add explicit backend/model artifact hashes and confidence intervals. The current evidence supports improved correctness on this controlled dataset, but cannot establish unchanged production latency or API cost.'
]
if Path('research/redis_results.json').exists():
    rr=json.loads(Path('research/redis_results.json').read_text())
    lines += ['', '## Isolated Redis follow-up', '',
              'A disposable Redis 7 Alpine container bound to localhost:16389 was used. Each pair used a separate tenant ID and the same controlled cached entry in both implementations. All test keys were removed after each pair. Five lookup repetitions per policy used supplied embeddings; baseline ran first. Actual return decisions were asserted against the pair benchmark. These measurements include Redis round trips and deserialization but exclude encoding, classification, authentication and HTTP.']
    for mode, values in rr['summary_p50_p95_ms'].items():
        lines.append(f"{mode} Redis lookup P50/P95: {values[0]:.4f}/{values[1]:.4f} ms.")
    lines += ['', 'Hybrid adds about 0.71 ms at P50 and 0.98 ms at P95 in this single-entry local test. The relative increase is roughly 40%; it cannot be described as unchanged latency. Sequential candidate GETs can become expensive at scale. See benchmark_redis.py and redis_results.json. Start the disposable container with `docker run --detach --rm --name llm-cache-research-20261227 --publish 127.0.0.1:16389:6379 redis:7-alpine`, run `py -3.12 -m research.benchmark_redis`, then `docker stop llm-cache-research-20261227`. Do not point this script at production Redis.']
report_path = Path('research/REPORT.md')
marker = '## Follow-up experiments'
existing = report_path.read_text(encoding='utf-8') if report_path.exists() else ''
if marker in existing:
    lines += ['', marker + existing.split(marker, 1)[1].rstrip()]
report_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
