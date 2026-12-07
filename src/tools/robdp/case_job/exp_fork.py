"""A new experiment directory that starts from a finished one: its plans, scores, planning times,
envelopes and execution times, so that new planners / configurations add to them, and every plan
that already ran keeps its times.

    python3 exp_fork.py --from OLD_EXP --to NEW_EXP [--dry_run]

What NEW_EXP gets (OLD_EXP itself is never written):
  conf/                   copied (the server configurations of OLD's runs; plan_collect.py writes the
                          new modes' ones next to them)
  envelopes/<pg>/         symbolic links to OLD's (read-only: plan_collect.py loads them; m6 loads
                          m5's, env_collect.ENV_SOURCE)
  plans/<pg>/             symbolic links to OLD's (read-only: hints, plans, scores, planning times of
                          OLD's planners); plan_collect.py and env_collect.py refuse to write into a
                          linked directory, so a new planner goes to its own plans/<pg>/
  runs/                   copied (tasks, results with the execution times, executed plans, notes):
                          plan_run.py appends the new tasks' results; a plan that already ran (same
                          query, hint and shape) keeps its result, and a new plan whose executed hint
                          already ran for that query reuses its times (run_unique.py)
  library.json            rebuilt from plans/*/hints.jsonl (OLD's planners and, later, the new ones)
  workload.json           OLD's workload (m1m3.exp_workload: every later step must have it)
  FORK.md                 where each part comes from: the source, the time, what is linked or copied,
                          the counts at fork time (per planner and configuration: plans; envelopes;
                          results), and runs/results.jsonl's line count then: the lines after it are
                          the new runs'
"""
import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import plan_collect  # noqa: E402
import plan_hints  # noqa: E402


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) \
        if os.path.isdir(path) else os.path.getsize(path)


def inventory(old):
    """counts of OLD's parts, for FORK.md"""
    out = dict(envelopes={}, plans={}, runs={})
    for m in sorted(os.listdir(f'{old}/envelopes')) if os.path.isdir(f'{old}/envelopes') else []:
        idx = f'{old}/envelopes/{m}/index.jsonl'
        last = {r['query']: r for r in bench.jsonl(idx)} if os.path.exists(idx) else {}
        out['envelopes'][m] = dict(queries=len(last), ok=sum(1 for r in last.values() if r.get('status') == 'ok'))
    for m in sorted(os.listdir(f'{old}/plans')) if os.path.isdir(f'{old}/plans') else []:
        if not os.path.exists(f'{old}/plans/{m}/hints.jsonl'):
            continue
        tags = collections.Counter()
        errors = collections.Counter()
        rows = plan_hints.load_last(f'{old}/plans/{m}')
        for row in rows.values():
            for tag, h in row.items():
                if isinstance(h, dict):
                    (errors if 'error' in h else tags)[tag] += 1
        out['plans'][m] = dict(queries=len(rows), tags=dict(sorted(tags.items())), errors=dict(errors))
    res = f'{old}/runs/results.jsonl'
    if os.path.exists(res):
        rs = list(bench.jsonl(res))
        last = {r['id']: r for r in rs}
        out['runs'] = dict(lines=sum(1 for _ in open(res)), tasks=len(last),
                           executed=sum(1 for r in last.values() if 'exec_ms' in r and not r.get('reused_from')),
                           reused=sum(1 for r in last.values() if r.get('reused_from')),
                           errors=sum(1 for r in last.values() if 'error' in r),
                           timeouts=sum(1 for r in last.values() if r.get('timeout')))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='old', required=True, help='the finished experiment directory')
    ap.add_argument('--to', dest='new', required=True, help='the new experiment directory (must not exist)')
    ap.add_argument('--dry_run', action='store_true', help='print what would be done')
    args = ap.parse_args()
    old = os.path.realpath(os.path.expanduser(args.old))
    new = os.path.abspath(os.path.expanduser(args.new))
    for part in ('conf', 'plans', 'library.json'):
        if not os.path.exists(f'{old}/{part}'):
            sys.exit(f'{old}/{part} missing: not an experiment directory of plan_collect.py')
    if os.path.exists(new) and os.listdir(new):
        sys.exit(f'{new} exists and is not empty: give a new directory')
    if new == old or new.startswith(old + os.sep):
        sys.exit('--to must lie outside --from')

    inv = inventory(old)
    workload = bench.m1m3.exp_workload(old, write=False)
    print(f'workload: {workload} (NEW/workload.json)')
    links = [f'envelopes/{m}' for m in inv['envelopes']] + [f'plans/{m}' for m in inv['plans']]
    copies = ['conf'] + (['runs'] if os.path.isdir(f'{old}/runs') else [])
    print(f'fork {old} -> {new}')
    for p in links:
        print(f'   link  {p} -> {old}/{p}')
    for p in copies:
        print(f'   copy  {p} ({size(f"{old}/{p}") / 1e6:.1f} MB)')
    if args.dry_run:
        print(json.dumps(inv, indent=1))
        return

    bench.m1m3.exp_workload(new, workload)   # NEW/workload.json, first: NEW is empty
    os.makedirs(f'{new}/envelopes', exist_ok=True)
    os.makedirs(f'{new}/plans', exist_ok=True)
    for p in links:
        os.symlink(f'{old}/{p}', f'{new}/{p}')
    for p in copies:
        shutil.copytree(f'{old}/{p}', f'{new}/{p}', symlinks=True)
    res = f'{new}/runs/results.jsonl'
    res_md5 = md5_file(res) if os.path.exists(res) else None
    lib = plan_collect.build_library(new)

    with open(f'{new}/FORK.md', 'w') as f:
        f.write(f"# Forked from `{old}` ({time.strftime('%F %T')})\n\n"
                "Written by exp_fork.py (PG-Robust-v2/src/tools/robdp/case_job).  Everything below *from the "
                "source* is the source experiment's result as it was at fork time; the new planners and "
                "configurations add their own parts next to it.\n\n"
                f"Workload: **{workload}** (workload.json).\n\n"
                "## Parts\n\n"
                "| path | kind | content |\n|---|---|---|\n")
        for m, c in inv['envelopes'].items():
            f.write(f"| `envelopes/{m}` | **link, read-only, from the source** | envelope files: {c['ok']} ok of "
                    f"{c['queries']} queries (index.jsonl: env_ms per query) |\n")
        for m, c in inv['plans'].items():
            f.write(f"| `plans/{m}` | **link, read-only, from the source** | {m}'s plans, hints, scores, planning "
                    f"times: {c['queries']} queries; tags {', '.join(f'{t} {n}' for t, n in c['tags'].items())}"
                    + (f"; errors {c['errors']}" if c['errors'] else '') + " |\n")
        f.write("| `conf/` | copy of the source's | server configurations; new modes add theirs |\n")
        if inv['runs']:
            r = inv['runs']
            f.write(f"| `runs/` | copy of the source's, then appended | execution: at fork time "
                    f"results.jsonl had **{r['lines']} lines** (md5 {res_md5}): {r['tasks']} tasks, "
                    f"{r['executed']} executed, {r['reused']} reused, {r['errors']} errors, {r['timeouts']} "
                    "timeouts.  Lines after those are the new runs' |\n")
        f.write("| `library.json` | rebuilt | the distinct plans of every planner (source and new ones) |\n\n"
                "## Rules\n\n"
                "- The linked directories are read-only: plan_collect.py and env_collect.py refuse to write "
                "into them.  Do not plan the source's planners (e.g. --pg m5) in this directory.\n"
                "- New planners go to their own `plans/<pg>/` (e.g. m6, which loads m5's envelopes).\n"
                "- plan_run.py runs only plans without a result; a plan whose (query, executed hint) already "
                "ran reuses those times (`reused_from` in results.jsonl).\n\n"
                f"## Library at fork time\n\n- {lib['summary']['queries']} queries, {lib['summary']['members']} "
                f"(pg, tag) plans, {lib['summary']['plans']} distinct\n")
    with open(f'{new}/fork.json', 'w') as f:
        json.dump(dict(source=old, at=time.strftime('%F %T'), links=links, copies=copies,
                       results_lines=(inv['runs'] or {}).get('lines'), results_md5=res_md5, inventory=inv), f,
                  indent=1)
    plan_collect.print_library(lib, new)
    print(f'wrote {new}/FORK.md')


if __name__ == '__main__':
    main()
