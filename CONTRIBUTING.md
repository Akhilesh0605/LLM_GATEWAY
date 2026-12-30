# Contributing to LLM Gateway

Thanks for your interest in LLM Gateway. The project explores cost-aware LLM routing, semantic response caching and reliable multi-tenant inference. Contributions from developers and researchers are welcome, including bug reports, tests, benchmark reproductions and documentation.

## Where to start

- Read the [project README](Readme.md) for the architecture and API.
- For semantic cache research, use the [experimental branch](https://github.com/Akhilesh0605/LLM_GATEWAY/tree/experiment/verified-semantic-cache).
- Read the [experiment report](https://github.com/Akhilesh0605/LLM_GATEWAY/blob/experiment/verified-semantic-cache/research/REPORT.md) and [future research questions](https://github.com/Akhilesh0605/LLM_GATEWAY/blob/experiment/verified-semantic-cache/research/FUTURE_RESEARCH.md) before proposing a new caching policy.

Current areas of interest include:

- Logical equivalence, numerical sensitivity, case-sensitive identifiers and valid paraphrase recovery.
- Freshness-aware cache expiration and correctness monitoring.
- Indexed retrieval, Redis performance, embedding reuse and concurrent workloads.
- Classifier evaluation, cost-aware routing and provider resilience.
- Reproducible benchmarks, regression tests and independently reviewed evaluation examples.

The research branch is experimental. Its findings do not guarantee production correctness.

## Local development

The Docker setup is the recommended starting point. The runtime uses Python 3.12, FastAPI, ONNX Runtime, Redis and PostgreSQL.

1. Fork and clone the repository.
2. Create a short-lived branch from the appropriate base.

   ```bash
   git clone https://github.com/<your-username>/LLM_GATEWAY.git
   cd LLM_GATEWAY
   git switch -c fix/short-description
   ```

   Use `experiment/verified-semantic-cache` as the base for changes to the research implementation.

3. Copy env.example` to `.env` and generate a local Fernet key:

   ```bash
   cp .env.example .env
   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```

   Set the generated value as `ENCRYPTION_KEY` in your local `.env`. If needed, install the development dependencies or generate the key in an environment with `cryptography` installed. Keep the key stable for the lifetime of that local database. Docker Compose supplies internal Redis and PostgreSQL connection strings.

4. Start the local services:

   ```bash
   docker compose up --build
   ```

   Open the dashboard at `http://localhost:8000` and the API docs at `http://localhost:8000/docs`. The first Docker build may download the embedding model and build dependencies.

5. Confirm the local service is healthy:

   ```bash
   curl http://localhost:8000/health
   ```

See the README for native Python setup, classifier training and provider configuration. Never use production database or Redis credentials for development.

## Testing changes

- Add focused regression tests for behavior you change. Include both valid and invalid cache matches when modifying retrieval or verification.
- Use the research branch's offline tests for cache changes. Follow the environment setup and reproduction commands in its research report.

  ```bash
  python -m unittest research.test_cache research.test_verification research.test_verification_v3
  ```

- Run `python test_e2e.py` and `python benchmark.py` only against a local or explicitly isolated gateway. These scripts can require working provider credentials and make paid requests. Prefer mocked providers or offline tests where practical. If running against a real provider, use your own credentials and a fixed spending budget.
- Document the checks you ran and note any tests you could not run. Keep model artifacts and legacy benchmarks intact unless the change specifically concerns them.

## Research and benchmark contributions

Make experimental claims reproducible. Include the model/backend, configuration, dataset provenance and labeling method, hardware, cache size, workload, and benchmark commands.

Report correct hits, false hits, precision, recall and valid hit retention alongside raw cache hit rate. For latency, distinguish verifier execution, cache lookup, and full request latency. Record p50 and p95 (and p99 where useful). Separate estimated provider costs, measured provider spend and evaluation overhead.

When testing cache correctness:

- Retain difficult negatives, such as reversed operands, negation, unit direction and identifiers that differ only in case.
- Use fresh test data after tuning on development examples. Keep label limitations explicit.
- Treat uncertain matches conservatively. Distinguish logical mismatch from stale data and request-context mismatch.
- Preserve tenant isolation and never let approximate matching override a rejected structured candidate.
- Use disposable Redis instances and controlled responses for initial experiments. Keep any additional LLM verification or audit calls separate and report their cost.

Negative results and honest limitations are useful contributions.

## Pull requests

1. For larger architectural changes, open an issue first to discuss the scope. Small fixes, reproduction reports and documentation changes can be proposed directly.
2. Keep each PR focused. Explain the problem, the approach, and any trade-offs.
3. Include test output, relevant before/after measurements or steps to reproduce the issue.
4. Preserve existing interfaces unless the change requires a documented migration.
5. Use clear commit messages and avoid mixing generated artifacts or unrelated formatting changes with functional changes.
6. Target `main` for general application and documentation changes. Target `experiment/verified-semantic-cache` for experimental cache work.

## Security and privacy

- Never commit API keys, Fernet keys, database URLs, `.env` files with real values, private prompts or tenant data.
- Use synthetic, public or appropriately authorized evaluation data. Document the source and license before redistributing a dataset.
- If you discover a vulnerability involving tenant isolation, credentials or private data, contact the maintainer privately before publishing reproduction details. Use GitHub's private vulnerability reporting if enabled.
- Review changes to cache scope, authorization, spend enforcement and provider fallback with particular care.

Be respectful in discussions and reviews. Critique ideas and measurements constructively.

By contributing, you agree that your contributions are made available under the project's [MIT License](LICENSE).
