# Semantic cache experiment — preliminary findings

## Scope and evidence

Actual cached all-MiniLM-L6-v2 embeddings, Torch backend, and configured tier thresholds were used. No LLM or provider API was called. No production Redis keys were read or written. The original cache implementation is preserved in `legacy_cache.py`.

The dataset contains 387 pairs. Labels are assigned from arithmetic meaning and definition identity independently of model scores. However, these are author-generated, heavily templated examples, not 250 independently reviewed research examples. They are a preliminary engineering benchmark and do not meet the requested independent-labeling standard. No held-out validation or confidence interval is claimed.

## Reproduction

| Cached query | Incoming query | Cosine | Threshold | Expected hit | Actual baseline hit | Baseline response |
|---|---|---:|---:|---|---|---|
| 2+2 | 2-2 | 0.711727 | 0.9 | False | False | None |
| What is 2+2? | What is 2-2? | 0.821089 | 0.9 | False | False | None |
| 10-5 | 5-10 | 0.983100 | 0.9 | False | True | CONTROLLED answer for 10-5 |
| Convert 10 km to miles | Convert 10 miles to km | 0.986520 | 0.92 | False | True | CONTROLLED answer for Convert 10 km to miles |
| What is Python 2? | What is Python 3? | 0.764841 | 0.9 | False | False | None |
| What is an API? | Define API | 0.953960 | 0.9 | True | True | CONTROLLED answer for What is an API? |
| 2+2 | Calculate 2 plus 2 | 0.773802 | 0.92 | True | False | None |

## Comparison

| Approach | Correct hits | False hits | Preserved | Recovered | Hit rate | Precision | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 58 | 99 | 58 | 0 | 40.568% | 0.36942675159235666 | $0.230 |
| strict_095 | 13 | 70 | 13 | 0 | 21.447% | 0.1566265060240964 | $0.304 |
| strict_098 | 0 | 67 | 0 | 0 | 17.313% | 0.0 | $0.320 |
| exact | 0 | 0 | 0 | 0 | 0.000% | None | $0.387 |
| verified | 58 | 0 | 58 | 0 | 14.987% | 1.0 | $0.329 |
| hybrid | 124 | 0 | 58 | 66 | 32.041% | 1.0 | $0.263 |

All approaches receive the same single cached entry for each pair. Strict thresholds are max(configured threshold, 0.95/0.98). Controlled response strings identify the source query; they are not model-generated answers. There are no exact duplicates, so the exact-only baseline is disadvantaged. Avoided LLM calls equal total hits, including incorrect hits, and are simulated rather than actual provider traffic.

Cost uses a fixed illustrative $0.001 per miss for every approach, with no verifier API charge. This is a sensitivity assumption, not a provider quote or token measurement. Hybrid estimated cost is higher than the unsafe baseline because it correctly rejects false hits; zero additional verification calls does not imply unchanged total API cost.

## Latency and inference

Verifier P50/P95: 0.1053/0.4328 ms. One measurement per pair, without repeated randomized trials.
baseline actual cache-function lookup P50/P95 with in-memory Redis substitute and supplied embeddings: 0.3498/1.0653 ms.
hybrid actual cache-function lookup P50/P95 with in-memory Redis substitute and supplied embeddings: 0.4061/1.4575 ms.
Benchmark embedding calls: 774 (two per pair, reused across policies).

These are NOT end-to-end Redis/network/HTTP latency results. The benchmark measures cache-function execution separately from embeddings. Pipeline inspection shows legacy inference count 2 per hit and 3 per miss; updated pipeline uses 1 per request. These pipeline counts are code-path analysis, not instrumented request measurements. Verification and reuse are separate code changes; all policy comparisons use identical precomputed embeddings, avoiding attribution of reuse speedups to verification.

## Implementation

Exact query matching precedes AST matching. Arithmetic accepts a bounded whitelist of literal binary/unary expressions and preserves operand order and grouping, without evaluating code or normalizing commutative expressions. All candidates above threshold are checked, allowing lower-ranked valid matches. Original queries are retained in atomic per-entry Redis records under a tenant-specific v2 namespace, with per-entry expiry. Legacy entries without query metadata are intentionally cold misses. No old keys are deleted. Concurrent distinct inserts no longer overwrite a shared JSON array. Routing code is unchanged; the request handler reuses its embedding and measures elapsed cache-path time.

Unsupported digits, unit conversions, negation and structured syntax require exact matching. Eligible natural-language queries additionally require matching ordered content words after removing a small definition-oriented stopword set. This is a conservative lexical gate, not a general logical equivalence proof. It sacrifices synonyms and can still confuse case-sensitive entities or meaning carried by removed words. AST canonicalization supports syntax identity, not general algebraic equivalence. Inputs longer than the embedding truncation window remain a concern for future eligibility policy.

Baseline Redis uses two parallel JSON arrays and resets tenant-wide expiry on every insert. The new per-entry expiry prevents inserts extending unrelated entries. It uses SCAN plus sequential GETs: large-cache/network latency may increase significantly. A bounded indexed candidate store or pipelining needs further measurement before deployment. No production readiness claim is made.

Existing local configuration rejected unrelated .env keys; settings now ignore extras. The Torch checkpoint loader used fc-prefixed keys for an unprefixed Sequential module; that mapping was repaired to enable the actual classifier. No weights or thresholds were changed.

## Reproduce

Use Python 3.12 with repository dependencies plus the existing development Torch/sentence-transformers environment and cached MiniLM model. Set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Run from the repository root:

```powershell
$env:PYTHONPATH="$PWD/llm-gateway/Lib/site-packages"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
py -3.12 -m research.benchmark_cache
py -3.12 -m unittest research.test_verification research.test_cache
python research/render_report.py
```

Eight regression tests passed. They cover operators, operand order, precedence, unsupported syntax, negation, versions, unit direction, paraphrases, tenant separation, expiry, legacy misses and multiple-candidate recovery. Bytecode compilation and diff whitespace checks passed.

## Remaining work before publication

Obtain independent labels and diverse held-out natural-language positives, exact duplicates, units, negation, dates, named entities, argument reversal and ambiguity examples. Run a shared multi-entry retrieval benchmark at realistic cache sizes; current multi-candidate coverage is a regression test only. Measure real isolated Redis and HTTP latency, instrument embedding counts, randomize repeated trials, and evaluate reuse independently. Add explicit backend/model artifact hashes and confidence intervals. The current evidence supports improved correctness on this controlled dataset, but cannot establish unchanged production latency or API cost.

## Isolated Redis follow-up

A disposable Redis 7 Alpine container bound to localhost:16389 was used. Each pair used a separate tenant ID and the same controlled cached entry in both implementations. All test keys were removed after each pair. Five lookup repetitions per policy used supplied embeddings; baseline ran first. Actual return decisions were asserted against the pair benchmark. These measurements include Redis round trips and deserialization but exclude encoding, classification, authentication and HTTP.
baseline Redis lookup P50/P95: 1.7557/2.5405 ms.
hybrid Redis lookup P50/P95: 2.4607/3.5160 ms.

Hybrid adds about 0.71 ms at P50 and 0.98 ms at P95 in this single-entry local test. The relative increase is roughly 40%; it cannot be described as unchanged latency. Sequential candidate GETs can become expensive at scale. See benchmark_redis.py and redis_results.json. Start the disposable container with `docker run --detach --rm --name llm-cache-research-20261227 --publish 127.0.0.1:16389:6379 redis:7-alpine`, run `py -3.12 -m research.benchmark_redis`, then `docker stop llm-cache-research-20261227`. Do not point this script at production Redis.

## Follow-up experiments

### Shared Redis cache scalability

Each cache size used the same entries under all three policies. The workload combined ten hand-written seed prompts with a seeded shuffle of technical support prompts across tools. The nine probes included exact and semantic hits, an AST hit, hard negatives, and unrelated misses. Each policy ran one warm-up round and eight measured randomized rounds, for 72 lookups per size and policy. MiniLM embeddings and classification were computed outside the timed region. The Redis operations ran against a disposable local Redis instance.

| Entries per tenant | Legacy P50 / P95 / P99 (ms) | Sequential hybrid | Batched hybrid |
|---:|---:|---:|---:|
| 10 | 4.339 / 7.651 / 8.398 | 13.493 / 23.330 / 26.088 | 4.674 / 8.346 / 10.042 |
| 100 | 21.314 / 25.999 / 31.413 | 121.693 / 154.523 / 160.702 | 22.200 / 27.794 / 29.815 |
| 500 | 109.598 / 360.055 / 399.727 | 664.437 / 1842.972 / 2121.209 | 118.461 / 453.069 / 638.938 |
| 1000 | 226.344 / 268.271 / 293.265 | 1240.198 / 1619.016 / 2011.532 | 236.695 / 286.248 / 366.210 |

At 1,000 entries, batching cut hybrid P95 by 82.3% to 286.2 ms. Legacy P95 was 268.3 ms. The 500-entry run had a higher P95 than the 1,000-entry run under all three policies. These measurements do not establish a smooth growth curve. At all four sizes, legacy accepted both hard negatives and missed the equivalent arithmetic prompt.

| Entries | Probe group | Legacy P95 (ms) | Sequential hybrid P95 | Batched hybrid P95 |
|---:|---|---:|---:|---:|
| 10 | exact | 7.970 | 1.758 | 2.128 |
| 10 | semantic | 6.576 | 25.783 | 8.333 |
| 10 | arithmetic | 7.499 | 6.404 | 5.701 |
| 10 | hard_negative | 7.049 | 20.123 | 9.245 |
| 10 | miss | 5.274 | 22.626 | 7.353 |
| 100 | exact | 25.859 | 2.628 | 2.179 |
| 100 | semantic | 28.372 | 145.697 | 27.079 |
| 100 | arithmetic | 23.537 | 141.239 | 21.063 |
| 100 | hard_negative | 26.758 | 150.676 | 28.170 |
| 100 | miss | 21.849 | 158.572 | 28.241 |
| 500 | exact | 348.812 | 3.468 | 3.170 |
| 500 | semantic | 357.059 | 1839.479 | 411.218 |
| 500 | arithmetic | 250.740 | 1333.267 | 329.710 |
| 500 | hard_negative | 362.447 | 1936.443 | 544.932 |
| 500 | miss | 366.840 | 1849.564 | 485.255 |
| 1000 | exact | 251.225 | 2.291 | 2.203 |
| 1000 | semantic | 273.817 | 1742.571 | 288.256 |
| 1000 | arithmetic | 275.088 | 1124.172 | 212.012 |
| 1000 | hard_negative | 269.925 | 1799.934 | 279.453 |
| 1000 | miss | 237.587 | 1564.691 | 365.767 |

The optimized hybrid fetches each SCAN page with MGET in batches of at most 128 keys. It keeps the same versioned, tenant-scoped records and per-record TTL. An entry that expires before MGET yields no candidate. The original hybrid uses the same ranking and verification code with the prior SCAN and sequential GET reader. Both variants returned the expected answer for every probe at every size.

MGET requires a compatible Redis deployment. The benchmark uses standalone Redis. The scan still walks the keyspace and decodes every matching record for semantic lookup, so the benchmark covers one populated tenant at a time. The pooled percentiles combine fast exact hits with full scans. Each per-group P95 has eight to sixteen samples and should be interpreted descriptively. P99 is sensitive to outliers at this sample size.

### FastAPI request latency and instrumented embedding reuse

The benchmark submits JSON to the real POST /query route through HTTPX ASGI transport and exercises validation, middleware, classification, Redis, routing and response serialization. Authentication, database access, analytics, evaluation and provider responses are stubbed. The router still reads the Redis budget and stores the successful response. The timer includes the ASGI client round trip and excludes network sockets and external services.

The ten-entry workload used two exact hits, one semantic hit, and three complete misses. Each mode and probe ran twice for warm-up and 20 times in randomized order for measurement. Cache writes on misses were reverted outside the timer. The non-reuse variants perform the same classification but pass no embedding into lookup or storage. Counts come from wrapping the actual classifier encode method, with no model substitution.

| Configuration | Outcome | Requests | P50 / P95 / P99 (ms) | Embeddings total | Embeddings per request | Stub provider calls |
|---|---|---:|---:|---:|---:|---:|
| legacy_original | hit | 60 | 36.273 / 51.438 / 58.431 | 120 | 2.00 | 0 |
| legacy_original | exact_hit | 40 | 36.460 / 51.438 / 59.064 | 80 | 2.00 | 0 |
| legacy_original | semantic_hit | 20 | 34.673 / 45.994 / 54.468 | 40 | 2.00 | 0 |
| legacy_original | miss | 60 | 68.965 / 95.256 / 116.827 | 180 | 3.00 | 60 |
| legacy_reuse | hit | 60 | 22.448 / 29.060 / 31.734 | 60 | 1.00 | 0 |
| legacy_reuse | exact_hit | 40 | 22.539 / 28.332 / 30.010 | 40 | 1.00 | 0 |
| legacy_reuse | semantic_hit | 20 | 21.954 / 29.647 / 32.588 | 20 | 1.00 | 0 |
| legacy_reuse | miss | 60 | 37.027 / 51.743 / 59.230 | 60 | 1.00 | 60 |
| hybrid_no_reuse | hit | 60 | 22.768 / 46.342 / 53.804 | 80 | 1.33 | 0 |
| hybrid_no_reuse | exact_hit | 40 | 20.118 / 30.022 / 33.975 | 40 | 1.00 | 0 |
| hybrid_no_reuse | semantic_hit | 20 | 41.976 / 50.406 / 57.580 | 40 | 2.00 | 0 |
| hybrid_no_reuse | miss | 60 | 62.721 / 82.898 / 107.245 | 180 | 3.00 | 60 |
| hybrid_reuse | hit | 60 | 19.766 / 27.116 / 35.315 | 60 | 1.00 | 0 |
| hybrid_reuse | exact_hit | 40 | 17.985 / 27.169 / 38.249 | 40 | 1.00 | 0 |
| hybrid_reuse | semantic_hit | 20 | 23.285 / 25.963 / 27.791 | 20 | 1.00 | 0 |
| hybrid_reuse | miss | 60 | 27.665 / 42.004 / 57.833 | 60 | 1.00 | 60 |

On this ten-entry workload, hybrid with reuse took 27.12 ms at hit P95 and 42.00 ms at miss P95, compared with 51.44 and 95.26 ms for legacy without reuse. Avoiding redundant inference more than offset the measured hybrid lookup overhead in this workload. The hybrid's exact lookup already bypasses cache-side inference, so disabling reuse only adds a hit inference on the semantic path.

Paired configuration comparisons use the same mix of requests. The semantic-hit measurement uses one distinct prompt, so it cannot establish the latency effect for natural-language traffic generally.

### Frozen held-out pairs

The dataset contains 100 author-labeled pairs spanning exact repeats, paraphrases, negation, argument order, dates and quantities, programming language versions, unit conversions, case-sensitive entities and related technical questions. Labels represent whether the same answer can serve both prompts. Labels and the unchanged verifier were hashed before scoring. The hashes are checked on every run. The labels were generated for this experiment and await human review. Each incoming prompt sees only its paired cached entry.

| Policy | Correct hits | False hits | False negatives | True misses | Precision | Recall | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy | 22 | 42 | 20 | 16 | 34.4% | 52.4% | $0.036 |
| hybrid | 11 | 8 | 31 | 50 | 57.9% | 26.2% | $0.081 |

The hybrid preserved 11 of 22 correct legacy hits and recovered 0 additional hits. All eight remaining false hits were case-sensitive pairs. MiniLM gave them cosine scores near 1, and the verifier lowercases their content words. Paraphrases can miss at either the similarity threshold or the ordered-word check. The Markdown bolding example passed the threshold and failed verification.

Cost uses the earlier illustrative $0.001 per miss, including cases that miss because verification rejected an incorrect hit. The latency benchmark has 60 mocked misses per mode, equivalent to $0.060 per mode under the same assumption. Actual provider spend and additional LLM verification calls were both zero.

| Held-out error | Cached prompt | Incoming prompt | Cosine / threshold |
|---|---|---|---:|
| false hit | Explain the difference between MiB and MB. | Explain the difference between MiB and Mb. | 1.0000 / 0.90 |
| false hit | What does PATH contain on Linux? | What does path contain on Linux? | 1.0000 / 0.90 |
| false hit | What does make -C do? | What does make -c do? | 1.0000 / 0.90 |
| false hit | What does the Python name False mean? | What does the Python name false mean? | 1.0000 / 0.90 |
| false hit | Which shell variable is HOME? | Which shell variable is Home? | 1.0000 / 0.90 |
| false hit | Explain the Go method String. | Explain the Go method string. | 1.0000 / 0.90 |
| false hit | What is the name null in JavaScript? | What is the name Null in JavaScript? | 1.0000 / 0.90 |
| false hit | What does the Git option -B do? | What does the Git option -b do? | 1.0000 / 0.90 |
| missed equivalent | How can I shrink a PDF file? | How do I reduce the size of a PDF? | 0.8223 / 0.92 |
| missed equivalent | What's a good way to remove duplicates from a list in Python? | How do I deduplicate a Python list? | 0.7931 / 0.92 |
| missed equivalent | Why does ice float on water? | Why is ice buoyant in water? | 0.8936 / 0.90 |
| missed equivalent | Count the lines in a text file using Bash. | How can I get the number of lines in a text file with Bash? | 0.9146 / 0.92 |
| missed equivalent | What is a circuit breaker in software? | Explain the software circuit breaker pattern. | 0.8813 / 0.90 |
| missed equivalent | How can I make text bold in Markdown? | How do I bold text in Markdown? | 0.9808 / 0.90 |
| missed equivalent | How do I undo the last Git commit but keep my edits staged? | How can I reset the latest Git commit and retain staged changes? | 0.8316 / 0.90 |
| missed equivalent | What causes condensation on a cold glass? | Why do water droplets form outside a chilled glass? | 0.7217 / 0.90 |

The same analyst authored the dataset and ran the evaluation. A blind human review would strengthen the labels, especially for ambiguous questions. The held-out benchmark measures pairwise decisions. A larger multi-tenant workload with realistic traffic and cache churn remains unmeasured.

### Reproduce the follow-up

```powershell
$env:PYTHONPATH="$PWD/llm-gateway/Lib/site-packages"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
docker run --detach --rm --pull never --name llm-cache-followup --publish 127.0.0.1:16389:6379 redis:7-alpine
py -3.12 -m research.benchmark_scalability
py -3.12 -m research.benchmark_http
py -3.12 -m research.benchmark_heldout
py -3.12 -m unittest research.test_cache research.test_verification
docker stop llm-cache-followup
python -m research.render_followup
```

Raw results are in scalability_results.json, http_results.json and heldout_results.json. Use the dedicated disposable Redis endpoint for these commands.

## Verifier v3 experiment

### Development findings and design

The preceding 100-pair evaluation is now development data. Its saved cosine scores were replayed with v3. Eleven valid legacy hits had passed the similarity threshold and failed v2. The causes included reordered words, different instruction verbs, exact-only routing for numbers and punctuation, and different ways of stating exclusion or comparison.

V3 retains exact and arithmetic AST matching. It preserves casing in content, identifiers, flags, units and payloads. The generic prose path folds selected opening words and retains punctuation and word order. Typed forms align a few paraphrase families by argument role, including format, summarize, shorten and exclude. Only the supported comparison forms allow exchanging the two operands. Queries outside those forms receive conservative handling. The existing MiniLM model, score thresholds, storage schema, embedding reuse and Redis retrieval were used.

An unordered case-preserving word match was also tested on the development data. In a targeted role reversal check it accepted “Replace tabs with spaces” versus “Replace spaces with tabs” because their word counts agree. V3 rejected that reversal. The unordered alternative stayed out of the fresh evaluation and runtime.

| Policy | Correct hits | False hits | False negatives | Precision | Recall | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|
| legacy | 22 | 42 | 20 | 34.4% | 52.4% | $0.036 |
| hybrid_v2 | 11 | 8 | 31 | 57.9% | 26.2% | $0.081 |
| hybrid_v3 | 16 | 0 | 26 | 100.0% | 38.1% | $0.084 |
| unordered | 12 | 8 | 30 | 60.0% | 28.6% | $0.080 |

V3 recovered the following development pairs that v2 rejected at the same thresholds:

- How can I make text bold in Markdown? / How do I bold text in Markdown?
- Summarize this in Spanish: The build passed. / Give a Spanish summary of this: The build passed.
- Exclude archived rows from the report. / Leave archived rows out of the report.
- What is the difference between TCP and UDP? / How do UDP and TCP differ?
- Which is larger, Mars or Mercury? / Which is larger, Mercury or Mars?

### Fresh frozen evaluation

The 100 fresh pairs are in heldout_v3_pairs.txt. An AI authored the queries and assigned answer-equivalence labels before scoring, and the file and both verifier versions were hashed before execution. The labels have not been independently human-reviewed. No thresholds or verifier rules were tuned using these scores.

Each incoming query saw only its paired cached response. The benchmark used the actual cache decision functions with memory-backed Redis and shared MiniLM embeddings. This setup isolates decision quality and verifier CPU time. The cost estimate uses $0.001 per miss, as in the earlier experiments. No provider or LLM verifier was called.

| Policy | Correct hits | False hits | False negatives | Precision | Recall | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|
| legacy | 32 | 34 | 15 | 48.5% | 68.1% | $0.034 |
| hybrid_v2 | 24 | 10 | 23 | 70.6% | 51.1% | $0.066 |
| hybrid_v3 | 25 | 0 | 22 | 100.0% | 53.2% | $0.075 |

| Policy | Unique pair candidates verified | Timed calls | P50 / P95 / P99 (microseconds) |
|---|---:|---:|---:|
| Legacy | 0 | 0 | N/A |
| hybrid_v2 | 56 | 1680 | 22.80 / 65.51 / 116.06 |
| hybrid_v3 | 56 | 1680 | 24.85 / 76.75 / 139.49 |

The timer surrounds a verifier call after retrieval and thresholding. Each eligible pair received one warm-up and 30 measurements with v2 and v3 order randomized. Exact hits, AST shortcuts and below-threshold candidates bypass the timed gate. These figures exclude retrieval, embedding and HTTP.

| Category | Pairs | Legacy correct / false hits | V2 correct / false hits | V3 correct / false hits |
|---|---:|---:|---:|---:|
| exact | 10 | 10 / 0 | 10 / 0 | 10 / 0 |
| case_sensitive | 10 | 0 / 10 | 0 / 10 | 0 / 0 |
| ordinary_capitalization | 10 | 10 / 0 | 10 / 0 | 8 / 0 |
| paraphrase | 10 | 7 / 0 | 0 / 0 | 5 / 0 |
| role_direction | 10 | 0 / 7 | 0 / 0 | 0 / 0 |
| negation | 10 | 1 / 7 | 0 / 0 | 0 / 0 |
| dates_versions_quantities | 10 | 0 / 7 | 0 / 0 | 0 / 0 |
| arithmetic | 10 | 0 / 2 | 2 / 0 | 2 / 0 |
| technical | 10 | 3 / 1 | 2 / 0 | 0 / 0 |
| everyday | 10 | 1 / 0 | 0 / 0 | 0 / 0 |

Compared with v2, v3 recovered 5 valid hits and lost 4. The lost hits include ordinary title casing and definition forms that changed an article or contained a hyphen. All ten v2 false hits on this split were case-sensitive collisions. No v3 false hits were observed on this sample.

Selected fresh evaluation errors:

- Missed equivalent. How do I care for a peace lily? / How do I care for a Peace Lily? (cosine 1.0000, threshold 0.92).
- Missed equivalent. What is cloud seeding? / What is Cloud Seeding? (cosine 1.0000, threshold 0.90).
- Missed equivalent. How do I lower the background noise in a recording? / How can I reduce background noise in a recording? (cosine 0.9572, threshold 0.90).
- Missed equivalent. How can I remove candle wax from a table? / How do I get spilled candle wax off a table? (cosine 0.9378, threshold 0.90).
- Missed equivalent. Define a write-ahead log. / What is a write-ahead log? (cosine 0.9339, threshold 0.92).
- Missed equivalent. How do I stop videos from autoplaying? / How can I prevent videos from playing automatically? (cosine 0.9318, threshold 0.92).
- Missed equivalent. Define a mutex lock. / What is a mutex lock? (cosine 0.9285, threshold 0.90).
- Missed equivalent. Can I restore a deleted email in Outlook? / How do I recover a deleted email in Outlook? (cosine 0.9114, threshold 0.90).
- Missed equivalent. How can I add a column to a SQLite table? / How do I append a new column to a table in SQLite? (cosine 0.9112, threshold 0.90).
- Missed equivalent. How do I tell if a bicycle chain needs lubrication? / How can I know when to lubricate my bike chain? (cosine 0.8942, threshold 0.90).

The verifier still cannot recover a general paraphrase below the embedding threshold. Its inventory favors precision over broad paraphrase matching and makes no general equivalence guarantee. Casing is folded only in selected sentence frames. Title case and case-insensitive domains can still produce misses, while ambiguous unmarked identifiers need context that this verifier lacks.

### Reproduce v3

```powershell
$env:PYTHONPATH="$PWD/llm-gateway/Lib/site-packages"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
py -3.12 -m research.benchmark_v3
py -3.12 -m unittest research.test_cache research.test_verification research.test_verification_v3
python -m research.render_v3
```

The raw per-pair decisions, development replay and timing summary are in heldout_v3_results.json. Earlier data and benchmark results remain available above.
