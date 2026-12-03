"""Run every distinct (query, hint) once: the plans of m0 / m1 / m4 (gen_plans.py) on
stock PostgreSQL 16.2 with pg_hint_plan, under the paper's postgresql.conf.

    python3 run_unique.py --plans DIR --out OUT [--modes m0,m1,m4] [--tags pg,cost0,pen8]
        [--templates ...] [--skip 29] [--per 50] [--native] [--check_only]
        [--repeat 3] [--warmup 1] [--timeout 60s] [--conf FILE] [--exec_bin DIR]
    python3 run_unique.py --plans DIR --out OUT --tasks_only     # only write OUT/tasks.jsonl, print counts
    python3 run_unique.py --out OUT --report [--csv FILE]

1. Tasks.  From DIR/<mode>/hints.jsonl, per template the first --per test queries
   (by their number, <template>_testing_<i>), every (mode, tag) plan of a query.
   Plans of one query with the same hint (the plain one, without Rows) and the same
   plan shape are one task: the same plan, run once for all of its members.
   OUT/tasks.jsonl: id, query, template, hint variants, core, shape, members
   [{mode, tag, plan_ms}].  With --native one more task per query: m0 without hint.
2. Run, query by query (all tasks of a query back to back), on the server on
   --pgdata with --exec_bin, -c config_file=--conf (default DIR/conf/m0.conf, the
   conf gen_plans.py wrote: the paper's settings with parallel 4):
   - check: run_hinted.fit, a hinted EXPLAIN until the plan comes out as picked
     (hint variants with / without Rows, Memoize repair, parallel_tuple_cost
     ladder); core_match / shape_match against the members' plan;
   - the hint that came out (fit's) may equal one that an earlier task of the same
     query ran: then that task's times are reused (reused_from), so every distinct
     (query, executed hint) runs once;
   - else --warmup untimed runs and --repeat EXPLAIN ANALYZE runs, median, a
     timeout counts as --timeout and ends the repeats.
   OUT/results.jsonl, one line per task.  Resumable: a rerun of the same command
   skips the tasks already there (task ids hash query, hint and shape), except
   failed ones (--keep_errors: those too); a task cut off midway runs again.
   OUT/plans/<template>.jsonl.gz:
   the check and executed plans; OUT/notes.md.
   New --tags later: their plans join the tasks of the same (query, hint, shape),
   which do not run again, or become new tasks; a new task whose executed hint
   ran before for the query reuses those times.  Only the plans never run, run.
3. --report: every member (of the latest tasks.jsonl) gets its task's result, plan_ms from its collection
   (the picking planner's planning time), total_ms = plan_ms + exec_ms; then
   run_hinted.py's report against m0's tag pg: match rates, exec and total speedups
   (geomean, > 1 = faster), sums, per template; plus how many plans were shared.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import m1m3  # noqa: E402
import run_hinted  # noqa: E402
from m1m3 import ROOT, shape  # noqa: E402
from plan_hints import build_info, core_shape  # noqa: E402
from run_hinted import HintServer, fit, hint_report, query_sql  # noqa: E402


def qnum(name):
    m = re.search(r'_(\d+)$', name)
    return int(m.group(1)) if m else 0


def mode_dir(args, mode):
    p = os.path.expanduser(args.plans)
    return p.replace('{mode}', mode) if '{mode}' in p else os.path.join(p, mode)


def build_tasks(args):
    """tasks in run order and per-(mode, tag) problems of the collection"""
    modes = args.modes.split(',')
    tags = set(args.tags.split(','))
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    hints = {m: run_hinted.load_hints(f'{mode_dir(args, m)}/hints.jsonl') for m in modes}
    tasks, problems = [], []
    for t in temps:
        names = sorted({q for m in modes for q, r in hints[m].items() if r['template'] == t}, key=qnum)[:args.per]
        for q in names:
            groups = collections.OrderedDict()
            for m in modes:
                r = hints[m].get(q)
                if r is None:
                    problems.append(dict(mode=m, query=q, template=t, error='not collected'))
                    continue
                for tag in [g for g in r if g in tags and isinstance(r[g], dict)]:
                    h = r[tag]
                    if 'error' in h:
                        problems.append(dict(mode=m, tag=tag, query=q, template=t, error=h['error'][-300:]))
                        continue
                    key = (h['hint'], h['shape'])
                    if key not in groups:
                        groups[key] = dict(query=q, template=t, hint=h['hint'], hint_rows=h.get('hint_rows'),
                                           hint_rows_div=h.get('hint_rows_div'), core=h['core'], shape=h['shape'],
                                           members=[])
                    groups[key]['members'].append(dict(mode=m, tag=tag, plan_ms=h.get('plan_ms')))
            if args.native and 'm0' in hints and q in hints['m0'] and isinstance(hints['m0'][q].get('pg'), dict) \
                    and 'error' not in hints['m0'][q]['pg']:
                pg = hints['m0'][q]['pg']
                groups[('', 'native')] = dict(query=q, template=t, hint='', native=True, core=pg['core'],
                                              shape=pg['shape'],
                                              members=[dict(mode='m0', tag='native', plan_ms=pg.get('plan_ms'))])
            for g in groups.values():
                g['id'] = hashlib.sha1(f"{q}\n{g['hint']}\n{g['shape']}\n{g.get('native', False)}".encode()).hexdigest()[:16]
                tasks.append(g)
    return tasks, problems


def summary(tasks, problems):
    pairs = sum(len(x['members']) for x in tasks if not x.get('native'))
    uniq = sum(1 for x in tasks if not x.get('native'))
    share = collections.Counter('+'.join(sorted(f"{m['mode']}.{m['tag']}" for m in x['members']))
                                for x in tasks if not x.get('native') and len(x['members']) > 1)
    lines = [f"{len({x['query'] for x in tasks})} queries, {pairs} (mode, tag) plans, {uniq} distinct plans to run "
             f"({pairs - uniq} shared){'; plus ' + str(sum(1 for x in tasks if x.get('native'))) + ' native' if any(x.get('native') for x in tasks) else ''}"]
    if problems:
        lines.append(f'{len(problems)} (mode, tag) plans missing or failed in the collection: '
                     + ', '.join(f'{k} {n}' for k, n in collections.Counter(
                         f"{p['mode']}.{p.get('tag', '*')}" for p in problems).most_common()))
    if share:
        lines.append('most shared: ' + ', '.join(f'{k} {n}' for k, n in share.most_common(8)))
    per_t = collections.defaultdict(lambda: [0, 0])
    for x in tasks:
        if not x.get('native'):
            per_t[x['template']][0] += len(x['members'])
            per_t[x['template']][1] += 1
    lines.append('per template plans/distinct: ' + ', '.join(f"{t.split('-')[0]}: {a}/{b}" for t, (a, b) in per_t.items()))
    return lines


def write_notes(args, tasks, problems, todo):
    path = f'{args.out}/notes.md'
    first = not os.path.exists(path)
    with open(path, 'a') as f:
        if first:
            b = build_info(m1m3.INSTALL['m0'])
            so = f"{os.path.dirname(m1m3.INSTALL['m0'])}/lib/postgresql/pg_hint_plan.so"
            f.write(f"# Distinct (query, hint) runs ({time.strftime('%Y-%m-%d')})\n\n"
                    "The plans that gen_plans.py collected for each planner, run as pg_hint_plan hints on one binary; "
                    "a plan that several (mode, tag) share runs once.  Written by run_unique.py "
                    "(PG-Robust-v2/src/tools/robdp/case_job).\n\n"
                    f"## Executing binary\n\n- bin: `{b['bin']}`, {b.get('version')}\n"
                    f"- configure: `{b.get('configure', '?')}`\n"
                    f"- pg_hint_plan: `{so}` (md5 "
                    f"{hashlib.md5(open(so, 'rb').read()).hexdigest() if os.path.exists(so) else 'not found'})\n"
                    f"- server: `postgres -D {args.pgdata} -p {args.port} {args.server_opts}`\n"
                    + (f"- config file `{args.conf}` (md5 {hashlib.md5(open(args.conf, 'rb').read()).hexdigest()}):\n\n"
                       "```\n" + open(args.conf).read().strip() + "\n```\n" if args.conf else '')
                    + f"\n## Plans\n\n- `{os.path.expanduser(args.plans)}`, modes {args.modes}, tags {args.tags} "
                    "(see each mode's notes.md)\n"
                    f"- templates {args.templates} without {args.skip or 'none'}; per template the first {args.per} "
                    "test queries (by number)\n- " + '\n- '.join(summary(tasks, problems)) + '\n'
                    "\n## Runs\n\n"
                    f"- every statement: LOAD 'pg_hint_plan'; max_parallel_workers_per_gather = {args.par}"
                    + ''.join(f'; {x}' for x in args.base_gucs.split(',') if x) + '\n'
                    + ('- check only: hinted EXPLAIN, no execution\n' if args.check_only else
                       f"- per distinct (query, executed hint): {args.warmup} untimed run(s), then {args.repeat} "
                       f"EXPLAIN ANALYZE runs (median); statement_timeout {args.timeout}\n")
                    + f"- hint search (run_hinted.fit): Memoize repair "
                    f"{','.join('%g' % k for k in args.repair_k) or 'none'}; parallel_tuple_cost "
                    f"{','.join('%g' % v for v in args.shape_repair) or 'none'}\n"
                    "- order: template by template, query by query, every task of a query back to back\n\n"
                    "## Files\n\n- `tasks.jsonl`: the distinct plans and which (mode, tag) share each\n"
                    "- `results.jsonl`: one line per task: core_match, shape_match, hint (the one that ran), variant, "
                    "repair, shape_repair, tries, hint_report, hinted_plan_ms, exec_ms, runs, timeout, reused_from "
                    "(the task whose run it shares); or error\n"
                    "- `plans/<template>.jsonl.gz`: check (kind check) and executed (kind run) plans\n\n## Log\n\n")
        f.write(f"- {time.strftime('%F %T')} start: modes {args.modes}, tags {args.tags}, {len(tasks)} tasks "
                f"({sum(len(x['members']) for x in tasks)} (mode, tag) plans), {todo} to run\n")


def load_results(out):
    return {r['id']: r for r in bench.jsonl(f'{out}/results.jsonl')}


def run(args, tasks, problems):
    os.makedirs(args.out, exist_ok=True)
    with open(f'{args.out}/tasks.jsonl', 'w') as f:
        for x in tasks:
            f.write(json.dumps(x) + '\n')
    if problems:
        with open(f'{args.out}/problems.jsonl', 'w') as f:
            for p in problems:
                f.write(json.dumps(p) + '\n')
    for line in summary(tasks, problems):
        print(line)
    if args.tasks_only:
        return
    done = load_results(args.out)
    if not args.keep_errors:   # a task that failed (server restart, out of memory) runs again; its new line wins
        done = {k: r for k, r in done.items() if 'error' not in r}
    todo = sum(1 for x in tasks if x['id'] not in done)
    with open(f'{args.out}/meta.jsonl', 'a') as f:
        f.write(json.dumps(dict(vars(args), started=time.strftime('%F %T'), exec_bin=m1m3.INSTALL['m0'])) + '\n')
    write_notes(args, tasks, problems, todo)
    print(f'{todo} of {len(tasks)} tasks to run; results in {args.out}', flush=True)
    srv = HintServer(args)
    srv.use('m0')
    executed = {(r['query'], r['hint']): r['id'] for r in done.values() if 'exec_ms' in r and not r.get('reused_from')}
    tmo = bench.timeout_ms(args.timeout)
    out = bench.open_append(f'{args.out}/results.jsonl')
    t0, n, ran = time.time(), 0, 0
    for x in tasks:
        if x['id'] in done:
            continue
        q, t = x['query'], x['template']
        r = dict(id=x['id'], query=q, template=t, members=x['members'])
        w0 = time.time()
        try:
            sql = query_sql(args, t, q)
            if x.get('native'):
                p, err = srv.hinted(sql, '', False)
                f = dict(hint='', plan=p, err=err)
            else:
                f = fit(srv, sql, x, args)
            hint, p, err = f['hint'], f['plan'], f['err']
            plog(args, t, dict(id=x['id'], query=q, kind='check', hint=hint, plan=p))
            r.update(core_match=core_shape(p) == x['core'], shape_match=shape(p['Plan']) == x['shape'],
                     hint=hint, hinted_plan_ms=p['Planning Time'])
            for k in ('variant', 'repair', 'shape_repair', 'tries'):
                if f.get(k) is not None:
                    r[k] = f[k]
            if hint:
                r['hint_report'] = hint_report(err)
            if not r['core_match']:
                r['hinted_core'] = core_shape(p)
            if not args.check_only:
                src = executed.get((q, hint))
                if src:
                    s = done[src]
                    r.update({k: s[k] for k in ('exec_ms', 'runs', 'timeout')}, reused_from=src)
                else:
                    for _ in range(args.warmup):
                        srv.hinted(sql, hint, True)
                    ex, to = [], False
                    for i in range(args.repeat):
                        pa, _ = srv.hinted(sql, hint, True)
                        if pa is None:
                            ex.append(tmo)
                            to = True
                            break
                        ex.append(pa['Execution Time'])
                        plog(args, t, dict(id=x['id'], query=q, kind='run', run=i, plan=pa))
                    r.update(exec_ms=statistics.median(ex), runs=ex, timeout=to)
                    executed[(q, hint)] = x['id']
                    ran += 1
        except Exception as e:  # noqa: BLE001 (recorded per task)
            r['error'] = str(e)[-500:]
        r['wall_s'] = round(time.time() - w0, 2)
        out.write(json.dumps(r) + '\n')
        out.flush()
        done[x['id']] = r
        n += 1
        el = time.time() - t0
        eta = el / n * (todo - n)
        who = ','.join(f"{m['mode']}.{m['tag']}" for m in x['members'])
        what = ('ERR ' + r['error'][:60]) if 'error' in r else (
            'checked' if 'exec_ms' not in r else '%.0fms%s%s' % (r['exec_ms'], '!' if r['timeout'] else '',
                                                                 ' (reused)' if r.get('reused_from') else ''))
        print('%-16s %5d/%d %s ETA %dh%02dm | %s: %s%s' % (
            q, n, todo, time.strftime('%H:%M:%S', time.gmtime(el)), eta // 3600, eta % 3600 // 60, who, what,
            '' if r.get('core_match', True) else ' MISMATCH'), flush=True)
    out.close()
    with open(f'{args.out}/notes.md', 'a') as f:
        f.write(f"- {time.strftime('%F %T')} end: {n} tasks ({ran} executed) in {(time.time() - t0) / 3600:.2f} h\n")
    print(f'done: {n} tasks, {ran} executed, in {(time.time() - t0) / 3600:.2f} h; '
          f'report: python3 {sys.argv[0]} --out {args.out} --report', flush=True)


def plog(args, t, rec):
    os.makedirs(f'{args.out}/plans', exist_ok=True)
    with gzip.open(f'{args.out}/plans/{t}.jsonl.gz', 'at') as f:
        f.write(json.dumps(rec) + '\n')


def common_rows(rows, args):
    """the rows of the queries every member ((mode, tag), --members or all) has an exec time for, so that a
    run stopped midway compares the members on the same queries; prints how many per template"""
    have = collections.defaultdict(set)       # query -> members with exec_ms
    every = set()
    for r in rows.values():
        for k, v in r.items():
            if isinstance(v, dict):
                every.add(f"{r['mode']}.{k}")
                if 'exec_ms' in v and 'error' not in v:
                    have[r['query']].add(f"{r['mode']}.{k}")
    want = set(x for x in (getattr(args, 'members', '') or '').split(',') if x) or every
    queries = {r['query'] for r in rows.values()}
    keep = {q for q in queries if want <= have[q]}
    tmpl = lambda q: q.rsplit('_testing', 1)[0]  # noqa: E731
    per = collections.Counter(tmpl(q) for q in queries)
    kept = collections.Counter(tmpl(q) for q in keep)
    print(f'common queries (every one of {len(want)} members has an exec time): {len(keep)} of {len(queries)}; '
          'per template kept/with results: ' + ', '.join(
              f"{t.split('-')[0]}: {kept[t]}/{per[t]}" for t in sorted(per, key=lambda x: int(x.split('-')[0]))))
    out = {}
    for key, r in rows.items():
        if r['query'] in keep:
            out[key] = {k: v for k, v in r.items() if not isinstance(v, dict) or f"{r['mode']}.{k}" in want}
    return out


def report(args):
    res = load_results(args.out)
    # members from the latest tasks.jsonl: a task that ran earlier may have gained (mode, tag)s since (new tags
    # whose plan is one that ran), its results line lists the members of its own run
    members = {}
    if os.path.exists(f'{args.out}/tasks.jsonl'):
        for line in open(f'{args.out}/tasks.jsonl'):
            x = json.loads(line)
            members[x['id']] = x['members']
    rows = {}
    for r in res.values():
        if members and r['id'] not in members:
            continue          # not a task of the latest run (other --per / --tags)
        r = dict(r, members=members.get(r['id'], r['members']))
        for m in r['members']:
            row = rows.setdefault(f"{m['mode']}|{r['query']}", dict(mode=m['mode'], query=r['query'],
                                                                     template=r['template']))
            if 'error' in r:
                row[m['tag']] = dict(error=r['error'])
                continue
            d = {k: r[k] for k in ('core_match', 'shape_match', 'hint_report', 'variant', 'repair', 'shape_repair',
                                   'hinted_plan_ms', 'exec_ms', 'runs', 'timeout', 'reused_from') if k in r}
            d.update(plan_ms=m['plan_ms'], shared=len(r['members']))
            if 'exec_ms' in d and d['plan_ms'] is not None:
                d['total_ms'] = d['plan_ms'] + d['exec_ms']
            row[m['tag']] = d
    if members:
        res = {k: r for k, r in res.items() if k in members}
    if getattr(args, 'common', False):
        rows = common_rows(rows, args)
    pairs = sum(len(members.get(r['id'], r['members'])) for r in res.values())
    ex = sum(1 for r in res.values() if 'exec_ms' in r and not r.get('reused_from'))
    print(f'{len(res)} tasks for {pairs} (mode, tag) plans; {ex} executed, '
          f'{sum(1 for r in res.values() if r.get("reused_from"))} reused, '
          f'{sum(1 for r in res.values() if "error" in r)} errors')
    run_hinted.report(args, rows)


def add_run_args(ap):
    """the run settings plan_run.py shares (everything but --out, --plans, --modes, --tags)"""
    ap.add_argument('--templates', default=bench.ALL_TEMPLATES)
    ap.add_argument('--skip', default='29')
    ap.add_argument('--per', type=int, default=50, help='the first N test queries of each template')
    ap.add_argument('--native', action='store_true', help='also run m0 without hints (tag native)')
    ap.add_argument('--check_only', action='store_true')
    ap.add_argument('--keep_errors', action='store_true', help='a rerun skips failed tasks too (default: runs them again)')
    ap.add_argument('--tasks_only', action='store_true', help='write tasks.jsonl and print the counts, no server')
    ap.add_argument('--rows', action='store_true', help='fit: try the hints with Rows first')
    ap.add_argument('--repair_k', default='10,100,1000,10000,100000,1000000')
    ap.add_argument('--shape_repair', default='1,10,100,0.01,0.001,0')
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--timeout', default='60s')
    ap.add_argument('--par', default='4', help='max_parallel_workers_per_gather of every statement')
    ap.add_argument('--base_gucs', default='', help='a=b,... SET before every statement (the conf has the rest)')
    ap.add_argument('--conf', help='config_file of the server (default PLANS/conf/m0.conf, by gen_plans.py)')
    ap.add_argument('--server_opts', help='postgres options (default -c config_file=CONF)')
    ap.add_argument('--exec_bin', default=m1m3.default_bin('m0'))
    ap.add_argument('--queries', default=f'{ROOT}/data/par2qo-ep/imdb', help='<dir>/<q>-0_<workload>/raw_data/')
    ap.add_argument('--workload', default='cardinality')
    ap.add_argument('--pgdata', default=f'{ROOT}/data/par2qo-ep/pgdata')
    ap.add_argument('--pglog', default=f'{ROOT}/data/par2qo-ep/pgdata.log')
    ap.add_argument('--host', default='/tmp')
    ap.add_argument('--user', default='postgres')
    ap.add_argument('--port', type=int, default=55503)
    ap.add_argument('--db', default='imdb')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--plans', help='gen_plans.py output: DIR/<mode>/hints.jsonl (or a pattern with {mode})')
    ap.add_argument('--modes', default='m0,m1,m4')
    ap.add_argument('--tags', default='pg,cost0,pen8')
    add_run_args(ap)
    args = ap.parse_args()
    args.out = os.path.abspath(os.path.expanduser(args.out))
    m1m3.INSTALL['m0'] = args.exec_bin
    args.repair_k = [float(x) for x in args.repair_k.split(',') if x]
    args.shape_repair = [float(x) for x in args.shape_repair.split(',') if x]
    if args.report:
        report(args)
        return
    if not args.plans:
        sys.exit('--plans is required to run')
    if not args.conf and not args.server_opts:
        c = os.path.join(os.path.expanduser(args.plans).split('{mode}')[0], 'conf', 'm0.conf')
        if not os.path.exists(c):
            sys.exit(f'no {c}: pass --conf (the server config file) or --server_opts')
        args.conf = c
    if args.conf:
        args.conf = os.path.abspath(os.path.expanduser(args.conf))
    if not args.server_opts:
        args.server_opts = f'-c config_file={args.conf}'
    tasks, problems = build_tasks(args)
    run(args, tasks, problems)


if __name__ == '__main__':
    main()
