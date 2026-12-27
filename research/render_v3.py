"""Append the v3 experiment from its own results file."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path('research')
MARKER = '## Verifier v3 experiment'


def table(summary):
    lines = [
        '| Policy | Correct hits | False hits | False negatives | Precision | Recall | Estimated cost |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for mode, row in summary.items():
        precision = f"{row['precision']:.1%}" if row['precision'] is not None else 'N/A'
        lines.append(f"| {mode} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{precision} | {row['recall']:.1%} | ${row['estimated_cost_usd']:.3f} |")
    return lines


def main():
    result = json.loads((ROOT / 'heldout_v3_results.json').read_text())
    dev = result['development']
    rows = result['rows']
    lines = [
        MARKER, '', '### Development findings and design', '',
        'The preceding 100-pair evaluation is now development data. Its saved cosine scores were replayed with v3. Eleven valid legacy hits had passed the similarity threshold and failed v2. The causes included reordered words, different instruction verbs, exact-only routing for numbers and punctuation, and different ways of stating exclusion or comparison.',
        '', 'V3 retains exact and arithmetic AST matching. It preserves casing in content, identifiers, flags, units and payloads. The generic prose path folds selected opening words and retains punctuation and word order. Typed forms align a few paraphrase families by argument role, including format, summarize, shorten and exclude. Only the supported comparison forms allow exchanging the two operands. Queries outside those forms receive conservative handling. The existing MiniLM model, score thresholds, storage schema, embedding reuse and Redis retrieval were used.', '',
        'An unordered case-preserving word match was also tested on the development data. In a targeted role reversal check it accepted “Replace tabs with spaces” versus “Replace spaces with tabs” because their word counts agree. V3 rejected that reversal. The unordered alternative stayed out of the fresh evaluation and runtime.', '',
        *table(dev['summary']), '',
        'V3 recovered the following development pairs that v2 rejected at the same thresholds:', '',
        *[f"- {row['cached']} / {row['query']}" for row in dev['recovered']], '',
        '### Fresh frozen evaluation', '',
        'The 100 fresh pairs are in heldout_v3_pairs.txt. An AI authored the queries and assigned answer-equivalence labels before scoring, and the file and both verifier versions were hashed before execution. The labels have not been independently human-reviewed. No thresholds or verifier rules were tuned using these scores.', '',
        'Each incoming query saw only its paired cached response. The benchmark used the actual cache decision functions with memory-backed Redis and shared MiniLM embeddings. This setup isolates decision quality and verifier CPU time. The cost estimate uses $0.001 per miss, as in the earlier experiments. No provider or LLM verifier was called.', '',
        *table(result['summary']), '',
        '| Policy | Unique pair candidates verified | Timed calls | P50 / P95 / P99 (microseconds) |',
        '|---|---:|---:|---:|',
        '| Legacy | 0 | 0 | N/A |',
    ]
    recovered = sum(r['expected'] and r['hybrid_v3'] and not r['hybrid_v2'] for r in rows)
    lost = sum(r['expected'] and r['hybrid_v2'] and not r['hybrid_v3'] for r in rows)
    for name in ('hybrid_v2', 'hybrid_v3'):
        latency = result['summary'][name]['verification_us']
        times = ' / '.join(f'{value:.2f}' for value in latency['p50_p95_p99'])
        lines.append(f"| {name} | {latency['candidates']} | {latency['calls']} | {times} |")
    lines += ['', 'The timer surrounds a verifier call after retrieval and thresholding. Each eligible pair received one warm-up and 30 measurements with v2 and v3 order randomized. Exact hits, AST shortcuts and below-threshold candidates bypass the timed gate. These figures exclude retrieval, embedding and HTTP.', '',
              '| Category | Pairs | Legacy correct / false hits | V2 correct / false hits | V3 correct / false hits |',
              '|---|---:|---:|---:|---:|']
    for category, count in Counter(row['category'] for row in rows).items():
        group = [row for row in rows if row['category'] == category]
        counts = [(sum(r[mode] and r['expected'] for r in group),
                   sum(r[mode] and not r['expected'] for r in group))
                  for mode in ('legacy', 'hybrid_v2', 'hybrid_v3')]
        lines.append(f"| {category} | {count} | " +
                     ' | '.join(f"{tp} / {fp}" for tp, fp in counts) + ' |')
    lines += ['', f'Compared with v2, v3 recovered {recovered} valid hits and lost {lost}. '
              'The lost hits include ordinary title casing and definition forms that changed '
              'an article or contained a hyphen. All ten v2 false hits on this split were '
              'case-sensitive collisions. No v3 false hits were observed on this sample.', '',
              'Selected fresh evaluation errors:', '']
    errors = [row for row in rows if row['expected'] != row['hybrid_v3']]
    ranked = sorted(errors, key=lambda row: (row['hybrid_v3'], row['legacy'], row['cosine']), reverse=True)
    for r in ranked[:10]:
        outcome = 'False hit' if r['hybrid_v3'] else 'Missed equivalent'
        lines.append(f"- {outcome}. {r['cached']} / {r['query']} "
                     f"(cosine {r['cosine']:.4f}, threshold {r['threshold']:.2f}).")
    lines += ['', 'The verifier still cannot recover a general paraphrase below the embedding threshold. Its inventory favors precision over broad paraphrase matching and makes no general equivalence guarantee. Casing is folded only in selected sentence frames. Title case and case-insensitive domains can still produce misses, while ambiguous unmarked identifiers need context that this verifier lacks.', '',
              '### Reproduce v3', '', '```powershell',
              '$env:PYTHONPATH="$PWD/llm-gateway/Lib/site-packages"',
              '$env:HF_HUB_OFFLINE="1"',
              '$env:TRANSFORMERS_OFFLINE="1"',
              'py -3.12 -m research.benchmark_v3',
              'py -3.12 -m unittest research.test_cache research.test_verification research.test_verification_v3',
              'python -m research.render_v3', '```', '',
              'The raw per-pair decisions, development replay and timing summary are in heldout_v3_results.json. Earlier data and benchmark results remain available above.', '']
    report = ROOT / 'REPORT.md'
    previous = report.read_text(encoding='utf-8').split(MARKER, 1)[0].rstrip()
    report.write_text(previous + '\n\n' + '\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
