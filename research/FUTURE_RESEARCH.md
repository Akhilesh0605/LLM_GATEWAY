# Future research: semantic cache correctness and freshness

Status: planned. Resume after the current RL-for-SLM research week. This document records questions and experimental plans, not completed results.

## Motivation and existing evidence

The published [Medium article](https://medium.com/@akhileshkovelakuntla/when-semantic-similarity-isnt-enough-fixing-false-cache-hits-in-my-llm-gateway-dc16998cafdc) received two technical responses. Shaarav Raghu emphasized fail-closed verification. Tim Urista suggested monitoring sampled cache hits and accounting for answers that become stale as the world changes.

The [existing experiment report](REPORT.md) is the starting point. On its final 100-pair frozen evaluation, the legacy cache returned 32 correct and 34 incorrect hits, while v3 returned 25 correct and zero incorrect hits. V3 precision was 100% and recall was 53.2% on that sample. Labels were AI-authored and not independently human-reviewed. Zero observed errors does not guarantee correctness. The verifier p95 was 76.75 microseconds, excluding retrieval, embeddings and HTTP.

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

## Shared research workflow

- Finish the current RL-for-SLM week before starting this work.
- Read the existing report, vCache and relevant literature on cache equivalence, TTL/invalidation and sampling-based audits. Record sources and hypotheses before changing the prototype.
- Keep the research branch and prior measurements intact. Use reproducible scripts, pinned artifacts, separated development/test families, and human label review.
- Publish the trade-offs and negative results as well as any improvements. No production changes or paid provider calls are required to begin the research.
