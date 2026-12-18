"""Step 3 of 3: run the library's distinct plans (EXP/library.json, plan_collect.py) on
stock PostgreSQL with pg_hint_plan, each once.

    python3 plan_run.py --exp EXP [--members m0.pg,m5.pen0,m5.pen8] [--templates ...]
        [--skip 29] [--per 200] [--repeat 3] [--warmup 1] [--timeout 60s] [--native]
        [--check_only] [--status]
    python3 plan_run.py --exp EXP --report [--csv FILE]

--workload: default the experiment's (EXP/workload.json, written by plan_collect.py / env_collect.py);
another one stops (the queries' SQL is read by name from --queries/<q>-0_<workload>/).

Tasks: per template the first --per queries of the library (by number), every plan of a
query that one of --members picked (default: all members), with all its members.  The run
is run_unique.py's (see there): per task a hinted EXPLAIN until the plan comes out as
picked (run_hinted.fit), then --warmup untimed and --repeat EXPLAIN ANALYZE runs (median);
a plan whose executed hint already ran for the query reuses those times.  Output in
EXP/runs/ (or --out): tasks.jsonl, results.jsonl, plans/<template>.jsonl.gz, notes.md.
The server: --pgdata with --exec_bin (default install/m0, which has pg_hint_plan), the
config file EXP/conf/m0.conf (plan_collect.py --pg m0 writes it).

Resumable: a rerun of the same command runs only the tasks without a result, failed ones
too (--keep_errors: not those); new members or queries in the library add tasks, and a task
that already ran keeps its result.  Before: the library, the conf and pg_hint_plan are
there; how many tasks, how many to run, which asked members the library lacks.  After:
results / tasks, errors, plans that did not come out as picked.  --status: only the
counts, no server.  --report: run_unique.py's report (match rates, exec and total
speedups against m0.pg; total = plan_ms, the planning with the envelope, + exec_ms), on
the queries that every member (--members, default all) has an exec time for, so that a
run stopped midway compares them on the same queries (--all_queries: every result);
--csv FILE: the per-query table.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m1m3  # noqa: E402
import run_unique  # noqa: E402


def qnum(name):
    m = re.search(r'_(\d+)$', name)
    return int(m.group(1)) if m else 0


def build_tasks(args, lib):
    """run_unique.py's tasks from the library, and the asked members it lacks"""
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    every = sorted({k for q in lib['queries'].values() for p in q['plans'].values() for k in p['members']})
    want = args.members.split(',') if args.members else every
    tasks, problems = [], []
    for t in temps:
        names = sorted((n for n, q in lib['queries'].items() if q['template'] == t), key=qnum)[:args.per]
        for name in names:
            q = lib['queries'][name]
            have = set()
            for pid, p in q['plans'].items():
                ms = [dict(mode=k.split('.', 1)[0], tag=k.split('.', 1)[1], plan_ms=v['plan_ms'])
                      for k, v in sorted(p['members'].items()) if k in want]
                have |= {f"{m['mode']}.{m['tag']}" for m in ms}
                if ms:
                    tasks.append(dict(id=pid, query=name, template=t, hint=p['hint'], hint_rows=p.get('hint_rows'),
                                      hint_rows_div=p.get('hint_rows_div'), core=p['core'], shape=p['shape'],
                                      members=ms))
            for k in want:
                if k not in have:
                    problems.append(dict(mode=k.split('.', 1)[0], tag=k.split('.', 1)[1], query=name, template=t,
                                         error='not in the library'))
            if args.native:
                pg = [p for p in q['plans'].values() if 'm0.pg' in p['members']]
                if pg:
                    p = pg[0]
                    tasks.append(dict(query=name, template=t, hint='', native=True, core=p['core'],
                                      shape=p['shape'], id=run_unique.hashlib.sha1(
                                          f"{name}\n\n{p['shape']}\nTrue".encode()).hexdigest()[:16],
                                      members=[dict(mode='m0', tag='native', plan_ms=p['members']['m0.pg']['plan_ms'])]))
    return tasks, problems, want


def counts(args, tasks):
    done = run_unique.load_results(args.out) if os.path.exists(f'{args.out}/results.jsonl') else {}
    ids = {x['id'] for x in tasks}
    res = [r for k, r in done.items() if k in ids]
    return dict(tasks=len(tasks), results=len(res), errors=sum(1 for r in res if 'error' in r),
                core_mismatch=sum(1 for r in res if r.get('core_match') is False),
                executed=sum(1 for r in res if 'exec_ms' in r and not r.get('reused_from')),
                reused=sum(1 for r in res if r.get('reused_from')),
                timeouts=sum(1 for r in res if r.get('timeout')))


def print_counts(c, title):
    print(f"{title}: {c['results']}/{c['tasks']} tasks with a result ({c['executed']} executed, {c['reused']} "
          f"reused, {c['timeouts']} timeouts), {c['errors']} errors, {c['core_mismatch']} plans not as picked")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True, help='experiment directory with library.json')
    ap.add_argument('--out', help='results directory (default EXP/runs)')
    ap.add_argument('--library', help='default EXP/library.json')
    ap.add_argument('--members', default='', help='(pg).(tag)s whose plans run, e.g. m0.pg,m5.pen8 (default: all)')
    ap.add_argument('--status', action='store_true', help='print the counts, no server')
    ap.add_argument('--all_queries', action='store_true', help='--report: every result, not only the queries '
                    'that every member (--members, default all) has an exec time for')
    run_unique.add_run_args(ap)
    ap.set_defaults(per=200, skip='29', templates=','.join(str(t) for t in range(1, 34)), workload=None)
    args = ap.parse_args()
    args.exp = os.path.abspath(os.path.expanduser(args.exp))
    # the SQL comes from --queries/<q>-0_<workload>/ by query name: the experiment's workload (EXP/workload.json),
    # which --workload, if given, must be
    args.workload = m1m3.exp_workload(args.exp, args.workload, write=False) or 'cardinality'
    print(f'workload: {args.workload}')
    args.out = os.path.abspath(os.path.expanduser(args.out or f'{args.exp}/runs'))
    m1m3.INSTALL['m0'] = args.exec_bin
    args.repair_k = [float(x) for x in args.repair_k.split(',') if x]
    args.shape_repair = [float(x) for x in args.shape_repair.split(',') if x]
    if args.report:
        args.common = not args.all_queries
        run_unique.report(args)
        return
    lib_path = os.path.abspath(os.path.expanduser(args.library or f'{args.exp}/library.json'))
    if not os.path.exists(lib_path):
        sys.exit(f'no {lib_path}: run plan_collect.py first')
    lib = json.load(open(lib_path))
    args.plans = lib_path          # for the notes
    args.modes = 'library'
    tasks, problems, want = build_tasks(args, lib)
    args.tags = ','.join(want)
    if not tasks:
        sys.exit('no tasks: check --members / --templates against the library (plan_collect.py --status)')
    print(f'library {lib_path} ({lib["created"]}): members {", ".join(want)}')
    print_counts(counts(args, tasks), '== before')
    if problems:
        print(f'   {len(problems)} asked (pg, tag) plans are not in the library (failed or not collected): '
              + ', '.join(f'{k} {n}' for k, n in run_unique.collections.Counter(
                  f"{p['mode']}.{p['tag']}" for p in problems).most_common()))
    if args.status:
        return
    if not args.conf and not args.server_opts:
        args.conf = f'{args.exp}/conf/m0.conf'
        if not os.path.exists(args.conf):
            sys.exit(f'no {args.conf}: run plan_collect.py --pg m0 first, or pass --conf / --server_opts')
    if args.conf:
        args.conf = os.path.abspath(os.path.expanduser(args.conf))
    if not args.server_opts:
        args.server_opts = f'-c config_file={args.conf}'
    so = f"{os.path.dirname(args.exec_bin)}/lib/postgresql/pg_hint_plan.so"
    if not args.tasks_only and not os.path.exists(so):
        sys.exit(f'no {so}: the executing binary (--exec_bin) needs pg_hint_plan')
    run_unique.run(args, tasks, problems)
    if not args.tasks_only:
        c = counts(args, tasks)
        print_counts(c, '== after')
        if c['results'] != c['tasks'] or c['errors']:
            print('   not complete: rerun the same command (it runs the failed and missing tasks)')


if __name__ == '__main__':
    main()
