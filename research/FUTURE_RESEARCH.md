# Future research: semantic cache correctness and freshness

Status: planned. Resume after the current RL-for-SLM research week. This document records questions and experimental plans, not completed results.

## Motivation and existing evidence

The published [Medium article](https://medium.com/@akhileshkovelakuntla/when-semantic-similarity-isnt-enough-fixing-false-cache-hits-in-my-llm-gateway-dc16998cafdc) received two technical responses. Shaarav Raghu emphasized fail-closed verification. Tim Urista suggested monitoring sampled cache hits and accounting for answers that become stale as the world changes.

The [existing experiment report](REPORT.md) is the starting point. On its final 100-pair frozen evaluation, the legacy cache returned 32 correct and 34 incorrect hits, while v3 returned 25 correct and zero incorrect hits. V3 precision was 100% and recall was 53.2% on that sample. Labels were AI-authored and not independently human-reviewed. Zero observed errors does not guarantee correctness. The verifier p95 was 76.75 microseconds, excluding retrieval, embeddings and HTTP.

## Original research direction (before the Medium responses)

The project began with the question: how can a semantic cache distinguish queries that look similar but require logically different answers, while preserving useful cache hits, minimizing latency and cost, and avoiding additional LLM verification calls?

### Failure reproduction with the actual MiniLM model

The following scores and decisions are from [REPORT.md](REPORT.md), using all-MiniLM-L6-v2 and the original configured thresholds. Controlled responses identify which cached query was reused.

| Cached query | Incoming query | Cosine | Threshold | Legacy outcome |
|---|---|---:|---:|---|
| `2+2` | `2-2` | 0.711727 | 0.90 | Correct rejection |
| `10-5` | `5-10` | 0.983100 | 0.90 | False hit |
| Convert 10 km to miles | Convert 10 miles to km | 0.986520 | 0.92 | False hit |
| What is an API? | Define API | 0.953960 | 0.90 | Valid hit |
| `2+2` | Calculate 2 plus 2 | 0.773802 | 0.92 | Missed valid hit |

The reversed-subtraction example is the main motivating counterexample: the answers are 5 and -5, but even a 0.98 similarity cutoff would accept the pair. The original `2+2` versus `2-2` hypothesis did not produce a false hit at the deployed threshold. Both findings matter.

On the 387-pair templated development suite, increasing the minimum threshold from the original settings to 0.98 reduced valid hits from 58 to zero while leaving 67 false hits. The first hybrid prototype produced 124 valid and zero false hits on that suite, but the first 100-pair held-out benchmark exposed eight case-sensitive false hits and lower recall. V3 reduced those failures on a fresh 100-pair sample (see the report and RQ1). These datasets are controlled, AI-assisted and not independently reviewed. The results do not establish a production guarantee.

### Related research investigated earlier

| Resource | Relevance and proposed use |
|---|---|
| [vCache: Verified Semantic Prompt Caching (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9559cd2116de7a8f5672eac3fcd232cc-Abstract-Conference.html) | Per-entry adaptive thresholds and error-rate control. Compare against static thresholds and an offline-calibrated local approach. Some response-equivalence feedback requires additional LLM inference, so report that cost separately. |
| [Revealing the Numeracy Gap (EACL 2026)](https://aclanthology.org/2026.findings-eacl.289/) | Numerical retrieval limitations, including MiniLM-L6 on EmbedNum-1K. Investigate numbers, operators, units and formatting without treating retrieval accuracy as cache accuracy. |
| [MinCache (2025)](https://doi.org/10.1016/j.future.2025.107822) | Hierarchical exact, resemblance and semantic matching. Compare a hybrid retrieval pipeline and test whether approximate resemblance introduces incorrect reuse. |
| [Methods for Numeracy-Preserving Word Embeddings (EMNLP 2020)](https://aclanthology.org/2020.emnlp-main.384/) | Numeric representation background and possible feature-based improvements. |
| [Semantic Caching for OLAP via LLM-Based Query Canonicalization](https://arxiv.org/abs/2602.19811) | Domain-specific canonical intent representations. Consider deterministic equivalents for bounded query families. |
| [TierCache (COLM 2026)](https://github.com/myeon9h/TierCache) | Structural reuse in SQL/Cypher; evaluate transferability carefully. |
| [Synchronous Verified Semantic Caching: An Empirical Study](https://arxiv.org/abs/2611.40702) | Preprint on lightweight verification and calibration. Local cross-encoder scoring is an optional comparison only; the main path should retain zero additional verification LLM calls and measure compute overhead. |

These were related works identified in the earlier literature search. They have not all been reproduced; published metrics use different datasets and settings. Start with the first three and verify details directly before citing new findings.

## RQ1. How can fail-closed semantic caching recover valid paraphrases?

**Question.** Can lightweight, deterministic equivalence checks preserve or improve valid cache recall while keeping false-positive reuse low, retaining argument roles and case-sensitive identifiers, and making no additional LLM verification calls?

**Why.** V3 rejects uncertain candidates, including harmless capitalization and ordinary synonyms. Retrieval thresholds can also prevent valid candidates from reaching verification.

**Hypotheses to test**
- Context-aware casing and typed paraphrase patterns can safely recover a subset of missed hits.
- Comparing several candidates and tuning retrieval separately from verification can improve recall, subject to a fixed error budget.
- Unordered token matching and broad normalization may introduce role-reversal or identifier errors.

**Experiment**
1. Freeze the existing v3 baseline and reproduce `research.benchmark_v3`. Review the prior development errors and independently review equivalence labels.
2. Separate candidate retrieval misses from verifier rejections. Test exact/AST, v3, contextual case handling, typed paraphrases and bounded top-k retrieval as distinct ablations.
3. Keep the inspected datasets for development. Evaluate frozen variants on new, independently reviewed pairs, including exact repeats, synonyms, case collisions, operand/argument reversals, negation, dates, quantities, output constraints, and competing candidates. Include an isolated multi-entry Redis stream.
4. Use conservative rejection for ambiguous cases. No unrestricted fallback from a rejected structured match to semantic reuse. Preserve tenant, request context and freshness scope.
5. Report correct and false hits, precision, valid recall, baseline hit retention and new valid hits, uncertainty intervals, p50/p95/p99 latency, actual verifier calls and estimated normal generation cost. Compare at matched error budgets.

**Initial engineering target (not a result):** recover more valid hits than v3 at comparable precision, with sub-millisecond p95 local verification overhead and zero additional LLM verification calls.

## RQ2. How can semantic caching handle changing facts and monitor correctness over time?

**Question.** Can freshness-aware eligibility and expiration, combined with budgeted asynchronous correctness auditing, prevent stale reuse while retaining useful cache hits and measuring the cost of monitoring?

**Why.** Even identical questions can need different answers when the underlying state changes. A definition or arithmetic result may remain stable, while a current price, software release status or active service incident may change. A high hit rate alone cannot reveal stale or logically invalid responses.

**Hypotheses to test**
- Explicit freshness requirements and context-aware TTLs or invalidation can reduce stale hits compared with complexity-based TTL alone.
- Stratified, randomly sampled cache-hit audits can reveal failure patterns missed by aggregate hit-rate analytics without blocking the request path.
- Model disagreement is an informative diagnostic but is not a verified correctness label.

**Experiment**
1. Build a controlled timestamped stream with known state changes and reference answers. Include stable definitions, arithmetic, changing prices/status, versioned data and requests containing historical dates. Use fixtures or recorded authorized snapshots rather than live paid calls for the first pass.
2. Compare the current TTL policy, bypassing time-sensitive requests, task-specific TTLs, and invalidation tied to available source or version changes. Keep ambiguity and insufficient freshness evidence as reasons to miss.
3. Store applicable cache metadata such as creation time, expiry, context/source version and freshness policy. Test expiration, source changes and tenant isolation in a disposable Redis instance.
4. Simulate random sampling within task/risk categories, with a fixed budget and logged sample probabilities. Audit asynchronously where possible. Start with deterministic checks for verifiable tasks; for eventual model-based recomputation, obtain an explicit budget and compare against a reliable reference or human review. Track disagreement separately from confirmed false hits and stale hits. Never silently treat model agreement as ground truth.
5. Report valid hit rate, stale-hit rate, logical false-hit rate, time-to-detection, sample coverage, uncertainty, lookup and request latency, normal generation cost and separate audit overhead. Distinguish simulated costs from actual provider spend.

**Initial engineering target (not a result):** demonstrate fewer stale hits at a stated freshness and cost budget, while preserving stable-query reuse. Compare no-LLM audit and optional budgeted recomputation as separate policies.

## RQ3. Can indexed retrieval retain recall at realistic cache scale?

The earlier scalability work found a p95 of about 1,619 ms for sequential Redis reads and 286 ms after batched reads at 1,000 entries per tenant (legacy about 268 ms). Batched retrieval still scans the cache. A separate ten-entry FastAPI benchmark with mocked LLM providers reduced cache-hit p95 from 51.44 to 27.12 ms and miss p95 from 95.26 to 42.00 ms using the optimized hybrid pipeline and embedding reuse. These are controlled benchmarks.

- Compare binary float32 vectors and indexed exact/approximate vector retrieval (FLAT and HNSW where supported), using tenant and context filtering. Compare bounded top-k verification with the full-scan oracle; measure valid candidates lost.
- Evaluate 10, 100, 1,000 and 10,000 entries per tenant, multi-tenant traffic, concurrent requests, churn, expiry, cold and warm caches, and memory/index size. Report throughput, p95/p99 latency, correctness, recall, and costs.
- Test whether exact/AST checks can run before embedding generation with equivalent request scope. Measure existing single-embedding reuse separately from new retrieval improvements.
- A provisional target is p95 semantic lookup below 20 ms at 10,000 entries per tenant, subject to accuracy and hardware constraints. It is not a measured result.

## RQ4. Can we improve cost per correct response and validate generalization?

The final 100-pair experiment's simulated provider cost rose from $0.034 (legacy) to $0.075 (v3) at $0.001 per cache miss. Correctness improved but some valid hits were lost. Zero additional LLM verification calls does not mean zero additional normal generation calls.

- Build independently reviewed, diverse held-out datasets and realistic replay streams. Group paraphrase families before splitting. Track answer applicability, including system prompts, context, output constraints, freshness and case distinctions.
- Compare legacy, exact-only, stricter threshold sweeps, AST and deterministic verification separately, v3, and new variants. Test candidate retrieval and verification as independent stages. Add confidence intervals and matched-error-budget comparisons.
- Report valid hits per request, retained and newly recovered valid hits, false hits, stale hits, false negatives, latency, memory and cost per correct response. Estimate ordinary generation and any optional audits separately. Use mocked providers first and actual budget-controlled measurement only if later authorized.
- Compare static thresholds with offline calibration and adaptive policies on held-out queries. Test whether any gains hold across workloads and embeddings, rather than relying on the original hard-negative templates.
- Reuse the results to inform a separate, later classifier/routing study: evaluate the cheapest capable model using reference answers or reviewed outcomes, rather than assigning difficulty solely from prompt wording. Keep this work distinct from semantic cache evaluation.

## Priority order after the RL week

1. Reproduce and review the original numerical and case-sensitive failures; finish the paper reading and label audit.
2. Improve fail-closed recall (RQ1) while benchmarking correct-response costs (RQ4).
3. Implement and test freshness and monitoring policies (RQ2), with audited costs and no mandatory extra LLM calls.
4. Evaluate indexed retrieval and realistic workloads (RQ3), then decide whether the evidence supports an article follow-up or a more formal research submission.

## Shared research workflow

- Finish the current RL-for-SLM week before starting this work.
- Read the existing report, vCache and relevant literature on cache equivalence, TTL/invalidation and sampling-based audits. Record sources and hypotheses before changing the prototype.
- Keep the research branch and prior measurements intact. Use reproducible scripts, pinned artifacts, separated development/test families, and human label review.
- Publish the trade-offs and negative results as well as any improvements. No production changes or paid provider calls are required to begin the research.
