"""Add equally query-weighted candidate runtime means to presentation CSVs.

Reads evaluation candidate_scores.csv files, never averages fold means or
assumes thirteen candidates after hint deduplication/filtering. Runtime labels
(including any timeout caps in training data) are retained unchanged.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def query_key(row):
    return tuple(int(row[k]) for k in ('template_id', 'original_query_id'))


def collect(summary, results, source, prefix):
    expected = {}
    for row in summary:
        if row.get(prefix + '_oracle_runtime_ms', ''):
            key = (int(row['fold_id']), *query_key(row))
            if key in expected:
                raise ValueError(f'Duplicate summary query: {key}')
            expected[key] = row
    if not expected:
        raise ValueError(f'No evaluation queries for {source}')
    grouped = defaultdict(list)
    for fold in sorted({key[0] for key in expected}):
        path = results / source / f'fold_{fold}' / f'reqo_fold_{fold}_candidate_scores.csv'
        _, rows = read_csv(path)
        seen = set()
        for row in rows:
            if int(row.get('eval_fold_id') or row['fold_id']) != fold:
                raise ValueError(f'Wrong evaluation fold in {path}')
            if row.get('runtime_metric') != 'execution_time':
                raise ValueError(f'Expected execution_time labels in {path}')
            key = (fold, *query_key(row))
            identity = (key, int(row['candidate_idx']))
            if identity in seen:
                raise ValueError(f'Duplicate candidate: {identity} in {path}')
            seen.add(identity)
            value = float(row['actual_runtime_ms'])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid runtime: {row}')
            grouped[key].append((value, row))
    if grouped.keys() != expected.keys():
        raise ValueError(f'{source}: candidate/summary query mismatch; '
                         f'missing={len(expected.keys() - grouped.keys())}, '
                         f'extra={len(grouped.keys() - expected.keys())}')
    details = []
    for key, candidates in sorted(grouped.items()):
        values = [v for v, _ in candidates]
        checks = {'oracle': min(values)}
        for name, flag in [('min_cost', 'is_postgres_choice'), ('reqo', 'is_model_choice')]:
            chosen = [v for v, row in candidates if row[flag].lower() in ('true', '1')]
            if len(chosen) != 1:
                raise ValueError(f'{source} {key}: expected one {flag}')
            checks[name] = chosen[0]
        for name, value in checks.items():
            reference = float(expected[key][prefix + '_' + name + '_runtime_ms'])
            if not math.isclose(value, reference, rel_tol=1e-7, abs_tol=1e-5):
                raise ValueError(f'{source} {key}: {name} differs from summary; '
                                 'use candidate files from the same training run')
        details.append(dict(candidate_source=source, fold_id=key[0],
                            template_id=key[1], original_query_id=key[2],
                            candidate_count=len(values), candidate_mean_ms=mean(values)))
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-dir', required=True, type=Path)
    parser.add_argument('--train-results-root', required=True, type=Path)
    parser.add_argument('--groups', required=True, nargs='+')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.summary_dir
    filename = 'presentation_oracle_min_cost_reqo.csv'
    fields, table = read_csv(args.summary_dir / filename)
    sources = []
    for i, group in enumerate(args.groups):
        group = group.replace('/', '__')
        _, summary = read_csv(args.summary_dir / group / 'fold_query_summary.csv')
        if i == 0:
            sources.append(('Original Reqo-GUC', 'reqo_guc', 'reqo_guc', summary))
        sources.append((group.replace('__', '/') + ' RobDP Last-Level',
                        'robdp_last_level_' + group, 'robdp_last_level', summary))
    details, audit = [], []
    for label, source, prefix, summary in sources:
        matches = [row for row in table if row['candidate_set'] == label]
        if len(matches) != 1:
            raise ValueError(f'Expected one presentation row for {label}')
        items = collect(summary, args.train_results_root, source, prefix)
        details.extend(items)
        folds = sorted({row['fold_id'] for row in items})
        for fold in [*folds, None]:
            scope = 'overall' if fold is None else f'fold_{fold}'
            subset = [row for row in items if fold is None or row['fold_id'] == fold]
            column = scope + '_candidate_mean_avg_ms'
            if column not in fields:
                fields.append(column)
            value = mean(row['candidate_mean_ms'] for row in subset)
            matches[0][column] = f'{value:.6f}'
            counts = [row['candidate_count'] for row in subset]
            audit.append(dict(candidate_source=source, scope=scope,
                              query_count=len(subset), candidate_count_min=min(counts),
                              candidate_count_max=max(counts),
                              queries_with_13_candidates=counts.count(13),
                              candidate_mean_avg_ms=value))
            print(f'{source} {scope}: {value:.6f} ms, queries={len(subset)}, '
                  f'candidates/query={min(counts)}..{max(counts)}')
    # Validate all inputs before overwriting the presentation table.
    write_csv(output / 'candidate_mean_per_query.csv', list(details[0]), details)
    write_csv(output / 'candidate_mean_checks.csv', list(audit[0]), audit)
    write_csv(output / filename, fields, table)


if __name__ == '__main__':
    main()
