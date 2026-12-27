"""Update the follow-up section while preserving the preliminary report."""
import json
from pathlib import Path

ROOT = Path('research')
MARKER = '## Follow-up experiments'


def read(name):
    return json.loads((ROOT / f'{name}.json').read_text(encoding='utf-8'))


def times(values):
    return ' / '.join(f'{v:.3f}' for v in values)


def main():
    scale, http, heldout = [read(name) for name in
                             ('scalability_results', 'http_results', 'heldout_results')]
    lines = [
        MARKER, '', '### Shared Redis cache scalability', '',
        'Each cache size used the same entries under all three policies. The workload combined ten hand-written seed prompts with a seeded shuffle of technical support prompts across tools. The nine probes included exact and semantic hits, an AST hit, hard negatives, and unrelated misses. Each policy ran one warm-up round and eight measured randomized rounds, for 72 lookups per size and policy. MiniLM embeddings and classification were computed outside the timed region. The Redis operations ran against a disposable local Redis instance.', '',
        '| Entries per tenant | Legacy P50 / P95 / P99 (ms) | Sequential hybrid | Batched hybrid |',
        '|---:|---:|---:|---:|',
    ]
    for size, result in scale['summary'].items():
        lines.append('| ' + ' | '.join([size, *(times(p['all']) for p in result.values())]) + ' |')
    largest = scale['summary']['1000']
    legacy_p95 = largest['legacy']['all'][1]
    original_p95 = largest['original_hybrid']['all'][1]
    batched_p95 = largest['batched_hybrid']['all'][1]
    lines += ['', f'At 1,000 entries, batching cut hybrid P95 by '
              f'{1-batched_p95/original_p95:.1%} to {batched_p95:.1f} ms. '
              f'Legacy P95 was {legacy_p95:.1f} ms. The 500-entry run had a higher '
              'P95 than the 1,000-entry run under all three policies. These measurements '
              'do not establish a smooth growth curve. At all four sizes, legacy accepted '
              'both hard negatives and missed the equivalent arithmetic prompt.']
    lines += ['', '| Entries | Probe group | Legacy P95 (ms) | Sequential hybrid P95 | Batched hybrid P95 |',
              '|---:|---|---:|---:|---:|']
    for size, result in scale['summary'].items():
        for group in ('exact', 'semantic', 'arithmetic', 'hard_negative', 'miss'):
            lines.append('| ' + ' | '.join([size, group, *(f'{p[group][1]:.3f}' for p in result.values())]) + ' |')
    lines += ['', 'The optimized hybrid fetches each SCAN page with MGET in batches of at most 128 keys. It keeps the same versioned, tenant-scoped records and per-record TTL. An entry that expires before MGET yields no candidate. The original hybrid uses the same ranking and verification code with the prior SCAN and sequential GET reader. Both variants returned the expected answer for every probe at every size.', '',
              'MGET requires a compatible Redis deployment. The benchmark uses standalone Redis. The scan still walks the keyspace and decodes every matching record for semantic lookup, so the benchmark covers one populated tenant at a time. The pooled percentiles combine fast exact hits with full scans. Each per-group P95 has eight to sixteen samples and should be interpreted descriptively. P99 is sensitive to outliers at this sample size.', '',
              '### FastAPI request latency and instrumented embedding reuse', '',
              'The benchmark submits JSON to the real POST /query route through HTTPX ASGI transport and exercises validation, middleware, classification, Redis, routing and response serialization. Authentication, database access, analytics, evaluation and provider responses are stubbed. The router still reads the Redis budget and stores the successful response. The timer includes the ASGI client round trip and excludes network sockets and external services.', '',
              'The ten-entry workload used two exact hits, one semantic hit, and three complete misses. Each mode and probe ran twice for warm-up and 20 times in randomized order for measurement. Cache writes on misses were reverted outside the timer. The non-reuse variants perform the same classification but pass no embedding into lookup or storage. Counts come from wrapping the actual classifier encode method, with no model substitution.', '',
              '| Configuration | Outcome | Requests | P50 / P95 / P99 (ms) | Embeddings total | Embeddings per request | Stub provider calls |',
              '|---|---|---:|---:|---:|---:|---:|']
    for mode, result in http['summary'].items():
        for group, row in result.items():
            lines.append(f"| {mode} | {group} | {row['n']} | {times(row['ms'])} | {row['embeddings']} | {row['embeddings']/row['n']:.2f} | {row['provider_calls']} |")
    original = http['summary']['legacy_original']
    reused = http['summary']['hybrid_reuse']
    lines += ['', f"On this ten-entry workload, hybrid with reuse took "
              f"{reused['hit']['ms'][1]:.2f} ms at hit P95 and "
              f"{reused['miss']['ms'][1]:.2f} ms at miss P95, compared with "
              f"{original['hit']['ms'][1]:.2f} and {original['miss']['ms'][1]:.2f} ms "
              "for legacy without reuse. Avoiding redundant inference more than offset "
              "the measured hybrid lookup overhead in this workload. The hybrid's exact "
              "lookup already bypasses cache-side inference, so disabling reuse only "
              "adds a hit inference on the semantic path.", '',
              'Paired configuration comparisons use the same mix of requests. '
              'The semantic-hit measurement uses one distinct prompt, so it cannot establish '
              'the latency effect for natural-language traffic generally.']
    lines += ['', '### Frozen held-out pairs', '',
              'The dataset contains 100 author-labeled pairs spanning exact repeats, paraphrases, negation, argument order, dates and quantities, programming language versions, unit conversions, case-sensitive entities and related technical questions. Labels represent whether the same answer can serve both prompts. Labels and the unchanged verifier were hashed before scoring. The hashes are checked on every run. The labels were generated for this experiment and await human review. Each incoming prompt sees only its paired cached entry.', '',
              '| Policy | Correct hits | False hits | False negatives | True misses | Precision | Recall | Estimated cost |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode, row in heldout['summary'].items():
        lines.append(f"| {mode} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | {row['precision']:.1%} | {row['recall']:.1%} | ${row['estimated_cost_usd']:.3f} |")
    positives = [r for r in heldout['rows'] if r['expected']]
    preserved = sum(r['legacy'] and r['hybrid'] for r in positives)
    recovered = sum(not r['legacy'] and r['hybrid'] for r in positives)
    cost = heldout['summary']
    lines += ['', f"The hybrid preserved {preserved} of {cost['legacy']['tp']} correct legacy hits "
              f"and recovered {recovered} additional hits. All eight remaining false hits "
              "were case-sensitive pairs. MiniLM gave them cosine scores near 1, and the "
              "verifier lowercases their content words. Paraphrases can miss at either the "
              "similarity threshold or the ordered-word check. The Markdown bolding example "
              "passed the threshold and failed verification.", '',
              'Cost uses the earlier illustrative $0.001 per miss, including cases that miss because verification rejected an incorrect hit. The latency benchmark has 60 mocked misses per mode, equivalent to $0.060 per mode under the same assumption. Actual provider spend and additional LLM verification calls were both zero.', '',
              '| Held-out error | Cached prompt | Incoming prompt | Cosine / threshold |',
              '|---|---|---|---:|']
    for key, limit in [('false hit', 12), ('missed equivalent', 8)]:
        candidates = [r for r in heldout['rows'] if r['hybrid'] != r['expected']
                      and r['hybrid'] == (key == 'false hit')]
        for r in candidates[:limit]:
            lines.append(f"| {key} | {r['cached']} | {r['query']} | {r['cosine']:.4f} / {r['threshold']:.2f} |")
    lines += ['', 'The same analyst authored the dataset and ran the evaluation. A blind human review would strengthen the labels, especially for ambiguous questions. The held-out benchmark measures pairwise decisions. A larger multi-tenant workload with realistic traffic and cache churn remains unmeasured.', '',
              '### Reproduce the follow-up', '', '```powershell',
              '$env:PYTHONPATH="$PWD/llm-gateway/Lib/site-packages"',
              '$env:HF_HUB_OFFLINE="1"',
              '$env:TRANSFORMERS_OFFLINE="1"',
              'docker run --detach --rm --pull never --name llm-cache-followup --publish 127.0.0.1:16389:6379 redis:7-alpine',
              'py -3.12 -m research.benchmark_scalability',
              'py -3.12 -m research.benchmark_http',
              'py -3.12 -m research.benchmark_heldout',
              'py -3.12 -m unittest research.test_cache research.test_verification',
              'docker stop llm-cache-followup',
              'python -m research.render_followup',
              '```', '',
              'Raw results are in scalability_results.json, http_results.json and heldout_results.json. Use the dedicated disposable Redis endpoint for these commands.', '']
    report = ROOT / 'REPORT.md'
    existing = report.read_text(encoding='utf-8')
    previous = existing.split(MARKER, 1)[0]
    v3_marker = '## Verifier v3 experiment'
    if v3_marker in existing:
        lines += [v3_marker + existing.split(v3_marker, 1)[1]]
    report.write_text(previous.rstrip() + '\n\n' + '\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
