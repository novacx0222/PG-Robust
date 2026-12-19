"""Main experiments, step 2: execute the plans of the experiment's plan dict (EXP/library.json, step
1) on stock PostgreSQL (m0) with pg_hint_plan, and report.

    python3 execute_plans.py --workload carver                         # every plan in the dict
    python3 execute_plans.py --workload carver --members m0.pg         # only the plans m0 picked
    python3 execute_plans.py --workload carver --status                # counts, no server
    python3 execute_plans.py --workload carver --report [--csv FILE]   # exec and total times

Each distinct plan of a query runs once, whichever planners picked it: a hinted EXPLAIN until it
comes out as picked, then 1 untimed run and the median of 5 timed EXPLAIN ANALYZE runs
(settings.py: EXEC_WARMUP, EXEC_REPEAT; EXEC_TIMEOUT per run).  The server runs EXP/conf/m0.conf
(written by step 1 for m0), and every statement gets the same max_parallel_workers_per_gather
as that conf.  --native also runs m0 without hints (tag m0.native).

Writes EXP/runs/: tasks.jsonl, results.jsonl (one line per plan: exec_ms = median, runs, timeout,
core_match), plans/<template>.jsonl.gz (every executed plan), notes.md.
Resumable: a rerun executes only the plans without a result (failed ones again).  Other options are
passed to case_job/plan_run.py, which does the work.
"""
import argparse
import os
import re
import sys

import settings
import stats_check


def conf_parallel(exp):
    """max_parallel_workers_per_gather of EXP/conf/m0.conf (step 1 writes it)"""
    path = os.path.join(exp, 'conf', 'm0.conf')
    if not os.path.exists(path):
        sys.exit(f'no {path}: run collect_plans.py --pg m0 first')
    for line in open(path):
        m = re.match(r"\s*max_parallel_workers_per_gather\s*=\s*'?(\d+)", line)
        if m:
            return m.group(1)
    return str(settings.PARALLEL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workload', required=True, help=', '.join(settings.WORKLOADS))
    ap.add_argument('--members', default='', help='(pg).(tag)s whose plans run, e.g. m0.pg (default: all)')
    ap.add_argument('--per', type=int, default=settings.PER, help='queries per template: the first per of the dict')
    ap.add_argument('--templates', default=settings.TEMPLATES)
    ap.add_argument('--skip', default=settings.SKIP)
    ap.add_argument('--warmup', type=int, default=settings.EXEC_WARMUP)
    ap.add_argument('--repeat', type=int, default=settings.EXEC_REPEAT)
    ap.add_argument('--timeout', default=settings.EXEC_TIMEOUT)
    ap.add_argument('--exec_bin', default=settings.install_bin('m0'), help='stock PostgreSQL with pg_hint_plan')
    ap.add_argument('--exp', help='experiment directory (default settings.exp_dir)')
    ap.add_argument('--status', action='store_true', help='print the counts, no server')
    ap.add_argument('--report', action='store_true', help='exec and total times per member')
    ap.add_argument('--skip_stats_check', action='store_true', help='do not compare the database statistics')
    args, extra = ap.parse_known_args()
    _, par2qo = settings.workload(args.workload)
    exp = os.path.abspath(os.path.expanduser(args.exp or settings.exp_dir(args.workload)))
    print(f'== execute plans: {args.workload} ({par2qo}) in {exp}')
    if not args.report and not os.path.exists(os.path.join(exp, 'library.json')):
        sys.exit(f'no {exp}/library.json: run collect_plans.py --workload {args.workload} first')
    run = not (args.status or args.report)
    if run and not args.skip_stats_check:
        stats_check.check(args.workload, exp, args.exec_bin)
    argv = ['plan_run.py', '--exp', exp, '--workload', par2qo, '--queries', settings.QUERIES,
            '--pgdata', settings.PGDATA, '--pglog', settings.PGDATA + '.log', '--port', str(settings.PORT),
            '--per', str(args.per), '--templates', args.templates, '--skip', args.skip,
            '--warmup', str(args.warmup), '--repeat', str(args.repeat), '--timeout', args.timeout,
            '--exec_bin', args.exec_bin]
    if args.members:
        argv += ['--members', args.members]
    if args.status:
        argv.append('--status')
    if args.report:
        argv.append('--report')
    if run:
        argv += ['--par', conf_parallel(exp)]
    argv += extra
    settings.use_case_job()
    import plan_run  # noqa: E402 (case_job, after use_case_job)
    sys.argv = argv
    plan_run.main()


if __name__ == '__main__':
    main()
