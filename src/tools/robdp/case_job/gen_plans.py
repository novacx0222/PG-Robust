"""Collect the plans of one planner (m0 / m1 / m4) under the paper's postgresql.conf
(PostgreSQL-16-inject), as JSON plus the pg_hint_plan hints that pin them.

    python3 gen_plans.py --pg m0|m1|m4|m5 --conf PAPER.conf --out DIR
        [--profiles DIR] [--workload cardinality] [--templates 1,2,...] [--skip 29]
        [--per 100] [--leak_filter] [--configs cost0,pen8] [--parallel 4]
        [--set shared_buffers=2GB,...] [--analyze] [--bin DIR] [--dry_run]
        [--no_scores | --scores_only]

Server: the server on --pgdata is (re)started with the --pg binary and
-c config_file=DIR/conf/<pg>.conf, a file that includes a copy of --conf and then
overrides:
  - max_parallel_workers_per_gather, max_parallel_workers,
    max_parallel_maintenance_workers = --parallel (the paper: 8; a 4-core server: 4);
    max_worker_processes keeps the paper's 8 (a cap on slots only: the logical
    replication launcher takes one, so 4 would leave 3 parallel workers);
  - --set k=v,... (default shared_buffers=2GB: the paper's 8GB is more than this
    server's memory; it does not enter plan costs);
  - shared_preload_libraries = '' for a binary without pg_hint_plan (m1, m4:
    planning only, the plans run later on m0 with pg_hint_plan).
Every statement also sets max_parallel_workers_per_gather = --parallel (as bench.py) and
--base_gucs (default log_min_messages = fatal: no LOG lines of the robust planners in
the server log, which v20's ProbNoPenalty writes by the gigabyte).
The settings in effect (pg_settings) go to notes.md.

Queries: per template the first --per test queries of <template>_testing.json
(testing_0..per-1; --leak_filter: without those whose SQL occurs in training_50 or repeats), the
templates of --templates without --skip.  m0 plans tag pg (stock), m1 / m4 the
robust configurations --configs on the error profiles --profiles/<workload>/<t>/
(the same profiles for m1 and m4).

Output, DIR/<pg>/ (plan_hints.py): hints.jsonl, plans/<template>/<query>.<tag>.json,
meta.jsonl, notes.md.  Resumable: a rerun skips the queries already in hints.jsonl,
except those with an error (a server restart, an OOM): it plans them again.
Scores: binaries with score_filename (m1, m4 built after 2026-11-30) also write the
plan's score per EXPLAIN to scores/<template>/<query>.<tag>.jsonl, and hints.jsonl
gets it per tag (score, score_stable).  --scores_only adds the scores of the plans
already collected (one EXPLAIN each, score_shape_match checks it is the same plan).
"""
import argparse
import copy
import hashlib
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import m1m3  # noqa: E402
import plan_hints  # noqa: E402
from m1m3 import CONFIGS, Server  # noqa: E402

PAPER_URL = 'https://raw.githubusercontent.com/Hap-Hugh/PostgreSQL-16-inject/refs/heads/master/postgresql.conf'
SHOW = ('server_version', 'shared_buffers', 'work_mem', 'hash_mem_multiplier', 'temp_buffers', 'effective_cache_size',
        'max_worker_processes', 'max_parallel_workers', 'max_parallel_workers_per_gather',
        'max_parallel_maintenance_workers', 'parallel_setup_cost', 'parallel_tuple_cost', 'random_page_cost',
        'seq_page_cost', 'enable_bitmapscan', 'enable_tidscan', 'enable_material', 'enable_memoize',
        'enable_hashagg', 'enable_nestloop', 'enable_hashjoin', 'enable_mergejoin', 'geqo', 'jit',
        'shared_preload_libraries', 'default_statistics_target', 'config_file')


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def run_conf(args, mode):
    """DIR/conf/<mode>.conf: include the paper's conf, then the overrides; returns (path, overrides)"""
    d = os.path.join(args.out_root, 'conf')
    os.makedirs(d, exist_ok=True)
    paper = os.path.join(d, 'postgresql.paper.conf')
    if not os.path.exists(paper):
        shutil.copyfile(args.conf, paper)
    elif md5(paper) != md5(args.conf):
        sys.exit(f'{paper} differs from --conf {args.conf}: another conf for the same output directory?')
    kv = {k: str(args.parallel) for k in ('max_parallel_workers_per_gather', 'max_parallel_workers',
                                          'max_parallel_maintenance_workers')}
    for x in args.set.split(','):
        if x:
            k, v = x.split('=', 1)
            kv[k.strip()] = v.strip()
    lib = os.path.join(os.path.dirname(m1m3.INSTALL[mode]), 'lib', 'postgresql', 'pg_hint_plan.so')
    if not os.path.exists(lib) and 'shared_preload_libraries' not in kv:
        kv['shared_preload_libraries'] = ''
    path = os.path.join(d, f'{mode}.conf')
    with open(path, 'w') as f:
        f.write(f"# written by gen_plans.py for {mode}: the paper's postgresql.conf, then overrides\n"
                f"include '{paper}'\n\n")
        for k, v in kv.items():
            f.write(f"{k} = '{v}'\n")
    return path, kv


def add_args(ap, out=True):
    """gen_plans.py's settings (shared by env_collect.py / plan_collect.py, out=False: they derive the
    directories from --exp)"""
    bench.add_common_args(ap, out=out)
    ap.add_argument('--pg', required=True, help='planner(s): ' + ', '.join(m1m3.MODES) +
                    ' (comma-separated: one after the other)')
    ap.add_argument('--conf', required=True, help=f'the paper\'s postgresql.conf ({PAPER_URL})')
    ap.add_argument('--parallel', type=int, default=4, help='max_parallel_workers(_per_gather), '
                    'max_parallel_maintenance_workers')
    ap.add_argument('--set', default='shared_buffers=2GB', help='more overrides of the conf, k=v,...')
    ap.add_argument('--bin', help='binaries of --pg (default <ROBDP_HOME>/install/<pg>/bin)')
    ap.add_argument('--leak_filter', action='store_true', help='drop test queries whose SQL occurs in training_50 or repeats')
    # --configs (bench.add_common_args) also takes 'grid': ec,ep,wc,wp,rc and 4*/8* (m1m3.GRID)
    # log_min_messages = fatal for the planning sessions: v20's ProbNoPenalty (robust_cover) logs every greedy
    # step at LOG, with the statement, gigabytes on the JOB; plans do not depend on it
    ap.set_defaults(skip='29', warmup=0, base_gucs='log_min_messages=fatal', modes=None)


def finish_args(args, out_root):
    """normalize the parsed settings; the modes of --pg (checked), configurations checked"""
    args.from_plans = None
    args.keep_leaked = not args.leak_filter
    args.par = str(args.parallel)
    args.out_root = os.path.abspath(os.path.expanduser(out_root))
    args.conf = os.path.abspath(os.path.expanduser(args.conf))
    args.profiles = os.path.abspath(os.path.expanduser(args.profiles))
    if not os.path.exists(args.conf):
        sys.exit(f'--conf {args.conf}: no such file')
    m1m3.INSTALL.update({m: getattr(args, f'{m}_bin') for m in m1m3.MODES})
    modes = args.pg.split(',')
    for m in modes:
        if m not in m1m3.MODES:
            sys.exit(f'unknown --pg {m}; known: {", ".join(m1m3.MODES)}')
    if args.bin:
        if len(modes) > 1:
            sys.exit('--bin with one --pg only')
        m1m3.INSTALL[modes[0]] = args.bin
    for m in modes:
        if not os.path.exists(f'{m1m3.INSTALL[m]}/postgres'):
            sys.exit(f'no {m} binaries in {m1m3.INSTALL[m]} (--{m}_bin or --bin)')
    # 'grid': the 15 configurations of m1m3.GRID (ec ... 8rc)
    # 'paper': the paper's Table 1 grid (m1m3.PAPER: <m>, <m>_off, <m>_8<d>, <m>_8<d>_off); 'paper_all': with
    # <m> for every main objective (m1m3.PAPER_ALL)
    args.configs = ','.join(m1m3.CONFIG_SETS.get(c, c) for c in args.configs.split(',') if c)
    for c in args.configs.split(','):
        if c not in CONFIGS:
            sys.exit(f'unknown configuration {c}; known: {", ".join(CONFIGS)}')
    return modes


def start(args, mode):
    """the server on --pgdata (re)started with mode's binaries and DIR/conf/<mode>.conf; returns (a copy of
    args for this mode, with server_opts and notes_extra; the Server; the settings in effect)"""
    conf, kv = run_conf(args, mode)
    a = copy.copy(args)
    a.modes = mode
    a.server_opts = f'-c config_file={conf}'
    srv = Server(a)
    srv.use(mode)
    r = srv.psql('SELECT name, setting, coalesce(unit, \'\') FROM pg_settings WHERE name IN (%s) ORDER BY name;'
                 % ', '.join(f"'{x}'" for x in SHOW))
    if r.returncode != 0:
        sys.exit(r.stderr)
    show = [line.split('|') for line in r.stdout.splitlines() if line]
    print(f'== {mode}: {m1m3.INSTALL[mode]}, config {conf}')
    for k, v, u in show:
        print(f'   {k} = {v}{" " + u if u else ""}')
    a.notes_extra = (
        "- server configuration: the paper's postgresql.conf "
        f"([PostgreSQL-16-inject]({PAPER_URL})), copy `{os.path.join(args.out_root, 'conf', 'postgresql.paper.conf')}` "
        f"(md5 {md5(args.conf)}), included by `{conf}` with the overrides "
        + ', '.join(f"{k} = '{v}'" for k, v in kv.items())
        + f"; server started as `postgres -D {args.pgdata} -p {args.port} -c config_file={conf}`\n"
        "- in effect (pg_settings): " + '; '.join(f'{k} = {v}{" " + u if u else ""}' for k, v, u in show) + '\n')
    return a, srv, show


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument('--plan_repeat', type=int, default=3, help='EXPLAIN runs per tag; planning time = their median')
    ap.add_argument('--analyze', action='store_true', help='the first run is EXPLAIN ANALYZE (records exec_ms)')
    ap.add_argument('--keep_errors', action='store_true', help='a rerun skips queries with tag errors too '
                    '(default: plans them again)')
    ap.add_argument('--dry_run', action='store_true', help='write the conf, start the server, print settings; no plans')
    plan_hints.add_score_args(ap)
    args = ap.parse_args()
    modes = finish_args(args, args.out)
    skip = set(args.skip.split(',')) - {''}
    plan_hints.check_profiles(args, modes, [f'{q}-0' for q in args.templates.split(',') if q and q not in skip])
    for mode in modes:
        a, srv, _ = start(args, mode)
        a.out = os.path.join(args.out_root, '{mode}')
        if args.dry_run:
            continue
        plan_hints.collect(a)


if __name__ == '__main__':
    main()
