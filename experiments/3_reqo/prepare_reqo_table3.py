"""Prepare fixed PAR2QO train/test inputs and collect original Reqo GUC plans.

No RobDP or hint reconstruction. Each SQL is executed under all 13 GUCs;
duplicate physical plans are retained as separate configuration candidates.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from run_imdb_with_reqo_guc import REQO_GUC_CANDIDATES, REQO_GUC_DEFAULTS


def sql_normalized(sql):
    return sql.replace('\\r\\n', '\n').replace('\\n', '\n').strip().rstrip(';')


def load_queries(root, workload, split, limit):
    suffix = 'training_50' if split == 'train' else 'testing'
    dirs = sorted(root.glob(f'*-0_{workload}'), key=lambda p: int(p.name.split('-')[0]))
    if not dirs:
        raise ValueError(f'No templates for {workload} under {root}')
    queries = []
    for directory in dirs:
        template = int(directory.name.split('-')[0])
        data = json.loads((directory / 'raw_data' / f'{template}-0_{suffix}.json').read_text())
        parsed = []
        for key, sql in data.items():
            match = re.fullmatch(rf'{template}-0_{suffix}_(\d+)', key)
            if not match or not isinstance(sql, str):
                raise ValueError(f'Invalid query entry: {key}')
            parsed.append((int(match[1]), sql_normalized(sql)))
        parsed.sort()
        if len(parsed) < limit:
            raise ValueError(f'{directory}: only {len(parsed)} queries, requested {limit}')
        for query_id, sql in parsed[:limit]:
            queries.append((template, query_id, sql))
    return queries


def prepare(args, query_loader=load_queries):
    splits = {s: query_loader(args.data_root, args.workload, s, n)
              for s, n in [('train', 50), ('test', args.test_limit)]}
    fingerprints = {s: {hashlib.sha256(sql.encode()).hexdigest() for _, _, sql in rows}
                    for s, rows in splits.items()}
    overlap = fingerprints['train'] & fingerprints['test']
    if overlap:
        print(f'WARNING: {len(overlap)} identical SQL strings occur in train and test. '
              'Preserving the requested original split; see input_manifest.json.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = ['query_group_id', 'template_id', 'original_query_id', 'candidate_id', 'sql_text']
    report = {'workload': args.workload, 'test_limit': args.test_limit,
              'train_test_exact_sql_overlap': len(overlap),
              'test_queries_seen_in_train': sum(hashlib.sha256(sql.encode()).hexdigest() in fingerprints['train']
                                                for _, _, sql in splits['test']),
              'splits': {}}
    for split in splits:
        if (args.output_dir / f'{split}.csv').exists():
            raise FileExistsError(f'{args.output_dir}/{split}.csv: use a fresh run directory')
    for split, queries in splits.items():
        path = args.output_dir / f'{split}.csv'
        if path.exists():
            raise FileExistsError(f'{path}: use a fresh run directory')
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for group, (template, query_id, sql) in enumerate(queries):
                for candidate in range(len(REQO_GUC_CANDIDATES)):
                    writer.writerow(dict(zip(fields, [group, template, query_id, candidate, sql])))
        templates = sorted({t for t, _, _ in queries})
        report['splits'][split] = dict(templates=templates, queries=len(queries),
                                       candidates=len(queries) * 13,
                                       sql_sha256=hashlib.sha256(json.dumps(queries).encode()).hexdigest())
    (args.output_dir / 'input_manifest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


ID_FIELDS = ('query_group_id', 'template_id', 'original_query_id', 'candidate_id')


def candidate_key(row):
    return tuple(int(row[k]) for k in ID_FIELDS)


def candidate_settings(args, candidate):
    if not 0 <= candidate < len(REQO_GUC_CANDIDATES):
        raise ValueError(f'Invalid candidate ID: {candidate}')
    return {**REQO_GUC_DEFAULTS, **REQO_GUC_CANDIDATES[candidate],
            'statement_timeout': str(args.timeout_ms)}


def cached_records(path, allow_incomplete_tail=False):
    """Stream this collector's one-record-per-line JSON, including old partials."""
    with path.open() as source:
        if source.readline().strip() != '[':
            raise ValueError(f'{path}: missing JSON array opening')
        for line in source:
            text = line.strip().rstrip(',')
            if not text:
                continue
            if text == ']':
                if source.read().strip():
                    raise ValueError(f'{path}: data after JSON array closing')
                return
            try:
                item = json.loads(text)
            except json.JSONDecodeError:
                if allow_incomplete_tail and not source.read().strip():
                    print(f'Incomplete final record in {path}; preserving a backup before resuming', flush=True)
                    return
                raise ValueError(f'{path}: corrupt cache record; refusing to resume')
            yield item
        if not allow_incomplete_tail:
            raise ValueError(f'{path}: complete cache has no closing bracket')


def validate_cached(item, expected, args):
    from Utils.plan_runtime import plan_timing_metadata
    key = candidate_key(item)
    if key not in expected:
        raise ValueError(f'Cached candidate not in current input: {key}')
    if item.get('sql_text', item.get('sql')) != expected[key]['sql_text']:
        raise ValueError(f'SQL changed for cached candidate {key}; use a fresh run')
    if item.get('guc_settings') != candidate_settings(args, key[-1]):
        raise ValueError(f'GUCs/timeout changed for cached candidate {key}; use a fresh run')
    if not isinstance(item.get('plan'), dict):
        raise ValueError(f'Missing cached plan: {key}')
    if item.get('timed_out') and item.get('timeout_runtime_ms') != args.timeout_ms:
        raise ValueError(f'Timeout label changed for cached candidate {key}')
    plan_timing_metadata(item, require_label=True)
    return key


def collect(args):
    from Utils.plan_runtime import cache_timing_fields
    import shutil
    import time
    path = args.cache_output
    partial = path.with_suffix('.partial.json')
    if path.exists() and partial.exists():
        raise ValueError('Both complete and partial caches exist; resolve them explicitly')
    with args.sql_file.open(newline='') as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError('Empty input CSV')
    expected = {candidate_key(row): row for row in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate candidate IDs in input CSV')
    for key in expected:
        candidate_settings(args, key[-1])
    existing = path if path.exists() else partial if partial.exists() else None
    completed = set()
    timeouts = 0
    if existing:
        for item in cached_records(existing, allow_incomplete_tail=existing == partial):
            key = validate_cached(item, expected, args)
            if key in completed:
                raise ValueError(f'Duplicate cached candidate: {key}')
            completed.add(key)
            timeouts += bool(item.get('timed_out'))
    print(f'Expected {len(rows)} candidates; saved={len(completed)} '
          f'(timeouts={timeouts}); remaining={len(rows)-len(completed)}', flush=True)
    if getattr(args, 'dry_run', False):
        return
    if existing == path:
        if len(completed) != len(rows):
            raise ValueError('Complete cache is missing candidates; refusing to overwrite it')
        print(f'Already complete: {path}; no queries executed', flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if existing:
        # Preserve the old bytes, including any torn last record. Build a new
        # appendable file from complete records before touching the working partial.
        backup = partial.with_name(partial.name + f'.resume-backup-{time.time_ns()}')
        shutil.copy2(partial, backup)
        staging = partial.with_name(partial.name + f'.resume-tmp-{time.time_ns()}')
        try:
            with staging.open('x') as out:
                out.write('[\n')
                for n, item in enumerate(cached_records(backup, allow_incomplete_tail=True)):
                    if n:
                        out.write(',\n')
                    json.dump(item, out)
            staging.replace(partial)
        finally:
            if staging.exists():
                staging.unlink()
        print(f'Original partial backed up: {backup}', flush=True)
    else:
        with partial.open('x') as out:
            out.write('[\n')
    count = len(completed)
    connection = None
    try:
        with partial.open('a') as stream:
            if count < len(rows):
                import psycopg2
                connection = psycopg2.connect(dbname=args.dbname, host=args.host, port=args.port,
                                             user=args.user, options='-c statement_timeout=0')
                connection.autocommit = True
                with connection.cursor() as cur:
                    def disable_timeout():
                        # A pending cancellation at the previous query boundary
                        # can cancel the first reset; retry only the idempotent reset.
                        for attempt in range(3):
                            try:
                                cur.execute("SELECT set_config('statement_timeout', '0', false)")
                                return
                            except psycopg2.errors.QueryCanceled:
                                if attempt == 2:
                                    raise

                    for row in rows:
                        key = candidate_key(row)
                        if key in completed:
                            continue
                        settings = candidate_settings(args, key[-1])
                        disable_timeout()
                        for name, value in settings.items():
                            if name != 'statement_timeout':
                                cur.execute('SELECT set_config(%s, %s, false)', (name, value))
                        item = {k: int(row[k]) for k in ID_FIELDS}
                        item.update(sql=row['sql_text'], sql_text=row['sql_text'], guc_settings=settings)
                        try:
                            cur.execute('SELECT set_config(%s, %s, false)',
                                        ('statement_timeout', settings['statement_timeout']))
                            try:
                                cur.execute('EXPLAIN (ANALYZE, FORMAT JSON) ' + row['sql_text'])
                                doc = cur.fetchone()[0][0]
                                item.update(plan=doc['Plan'], **cache_timing_fields(doc, True))
                            except psycopg2.errors.QueryCanceled:
                                if args.timeout_ms <= 0:
                                    raise
                                disable_timeout()
                                cur.execute('EXPLAIN (FORMAT JSON) ' + row['sql_text'])
                                item.update(plan=cur.fetchone()[0][0]['Plan'], timed_out=True,
                                            timeout_runtime_ms=args.timeout_ms)
                                timeouts += 1
                        finally:
                            disable_timeout()
                        # Serialize before appending, then flush each completed candidate.
                        payload = json.dumps(item)
                        if count:
                            stream.write(',\n')
                        stream.write(payload)
                        stream.flush()
                        completed.add(key)
                        count += 1
                        if count % 130 == 0:
                            print(f'Collected {count}/{len(rows)} candidates; timeouts={timeouts}', flush=True)
            stream.write('\n]\n')
        partial.rename(path)
    finally:
        if connection is not None:
            connection.close()
    path.with_suffix('.counts.json').write_text(json.dumps(dict(candidates=count, timeouts=timeouts,
                                                               runtime_metric='execution_time',
                                                               timeout_ms=args.timeout_ms), indent=2))
    print(f'Complete: {path}; candidates={count}; timeouts={timeouts}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--workload', choices=['cardinality', 'csv', 'kepler'], required=True)
    p.add_argument('--test-limit', type=int, choices=[100, 200], required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p = commands.add_parser('collect')
    p.add_argument('--sql-file', type=Path, required=True)
    p.add_argument('--cache-output', type=Path, required=True)
    for arg in ['dbname', 'host', 'user']:
        p.add_argument('--' + arg, required=True)
    p.add_argument('--port', type=int, default=5432)
    p.add_argument('--dry-run', action='store_true', help='Validate saved results and report remaining candidates without writing or querying PG.')
    p.add_argument('--timeout-ms', type=int, default=20000,
                   help='Per-candidate statement timeout in ms (default: 20000); 0 disables timeout.')
    args = parser.parse_args()
    if args.command == 'collect' and args.timeout_ms < 0:
        parser.error('--timeout-ms must be nonnegative; 0 disables timeout')
    (prepare if args.command == 'prepare' else collect)(args)


if __name__ == '__main__':
    main()
