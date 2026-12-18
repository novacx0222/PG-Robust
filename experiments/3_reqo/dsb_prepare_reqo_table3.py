"""Prepare DSB Gaussian JSON inputs and collect the original Reqo 13 GUC plans.

Preserves the supplied SQL, including aggregates and subqueries. Does not
convert queries to SPJ or combine them with another workload.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from prepare_reqo_table3 import collect, prepare as prepare_common, sql_normalized


def load_queries(root, workload, split, limit, templates=None, source_files=None):
    directories = []
    for directory in root.glob(f'*_{workload}'):
        match = re.fullmatch(rf'(\d+)_{re.escape(workload)}', directory.name)
        if directory.is_dir() and match:
            directories.append((int(match[1]), directory))
    directories.sort()
    ids = [template for template, _ in directories]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate numeric template IDs in input directories')
    if templates is not None:
        missing = set(templates) - set(ids)
        if missing:
            raise ValueError(f'Missing templates under {root}: {sorted(missing)}')
        directories = [(t, d) for t, d in directories if t in templates]
    if not directories:
        raise ValueError(f'No DSB {workload} templates under {root}')

    queries = []
    suffix = 'training_50' if split == 'train' else 'testing_200'
    for template, directory in directories:
        label = directory.name.rsplit('_', 1)[0]  # Keep 013 in filenames/keys.
        path = directory / 'raw_data' / f'{label}_{suffix}.json'
        content = path.read_bytes()
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError(f'{path}: expected a mapping of query IDs to SQL')
        parsed = []
        for key, sql in data.items():
            match = re.fullmatch(rf'{re.escape(label)}_{suffix}_(\d+)', key)
            if not match or not isinstance(sql, str) or not sql_normalized(sql):
                raise ValueError(f'{path}: invalid query entry {key!r}')
            parsed.append((int(match[1]), sql_normalized(sql)))
        parsed.sort()
        query_ids = [q for q, _ in parsed]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError(f'{path}: duplicate numeric query IDs')
        expected = 50 if split == 'train' else 200
        if len(parsed) != expected:
            raise ValueError(f'{path}: expected {expected} queries, got {len(parsed)}')
        if source_files is not None:
            source_files.append({'split': split, 'template_id': template,
                                 'path': str(path.resolve()), 'queries_available': len(parsed),
                                 'queries_selected': limit,
                                 'file_sha256': hashlib.sha256(content).hexdigest()})
        queries.extend((template, q, sql) for q, sql in parsed[:limit])
    return queries


def prepare(args):
    sources = []

    def loader(root, workload, split, limit):
        return load_queries(root, workload, split, limit, args.templates, sources)

    prepare_common(args, query_loader=loader)
    path = args.output_dir / 'input_manifest.json'
    report = json.loads(path.read_text())
    report.update(database='dsb', data_root=str(args.data_root.resolve()),
                  selection='train: all 50; test: numeric query ID order, first test_limit',
                  source_files=sources)
    path.write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--workload', choices=['gaussian'], default='gaussian')
    p.add_argument('--templates', type=int, nargs='+', help='Optional numeric IDs, e.g. 13 18; default: all.')
    p.add_argument('--test-limit', type=int, choices=[100, 200], default=100)
    p.add_argument('--output-dir', type=Path, required=True)
    p = commands.add_parser('collect')
    p.add_argument('--sql-file', type=Path, required=True)
    p.add_argument('--cache-output', type=Path, required=True)
    p.add_argument('--dbname', choices=['dsb'], default='dsb')
    p.add_argument('--host', default='/tmp')
    p.add_argument('--user', default='hx68')
    p.add_argument('--port', type=int, default=5432)
    p.add_argument('--dry-run', action='store_true', help='Validate cache and report remaining candidates without running SQL.')
    p.add_argument('--timeout-ms', type=int, default=20000)
    args = parser.parse_args()
    if args.command == 'collect' and args.timeout_ms < 0:
        parser.error('--timeout-ms must be nonnegative; 0 disables timeout')
    (prepare if args.command == 'prepare' else collect)(args)


if __name__ == '__main__':
    main()
