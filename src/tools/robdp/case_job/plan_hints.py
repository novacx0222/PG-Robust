"""pg_hint_plan hints of the plans each planner picks, so that every plan can later be
run on one binary (stock PostgreSQL 16.2 with pg_hint_plan 1.6) and planning and
execution are measured apart.

    python3 plan_hints.py --out DIR [--modes m0,m1,m4] [--configs cost0,pen8]
        [--plan_repeat 3] [--analyze] [--rows] [bench.py's query, server and robust options]
    python3 plan_hints.py --out DIR --from_plans BENCH_DIR [--modes ...]
    python3 plan_hints.py --hint PLAN.json [--rows]

Collection (the first form): the queries, profiles and settings are bench.py's
(template-major; the first --per leak-free test queries).  For every template and
mode the server on --pgdata is restarted with that mode's binaries; for every query
and tag (m0: pg = stock; the robust modes: --configs, plus pg with --stock_in_modes)
--warmup untimed EXPLAINs, then --plan_repeat EXPLAIN (SUMMARY, FORMAT JSON) runs
give the planning time (median) and the plan.  --analyze runs the first of them as
EXPLAIN ANALYZE (the same plan, plus one execution; not needed for the hints).
DIR/hints.jsonl gets one line per (mode, query) with, per tag: hint, core (see
core_shape), shape, plan_ms, plan_runs, cost, stable (the same shape in every
run), workers, warnings.  The plan JSON goes to DIR/plans/<mode>/<template>.jsonl.gz.
A rerun skips the (mode, query) pairs already in hints.jsonl.

--from_plans: the same lines from a bench.py run's plan logs, without a server
(run 0 of each tag; a tag whose plan was reused from another tag of the same shape
takes that tag's plan, from_tag says which).  --hint: print the hint of one plan
(EXPLAIN (FORMAT JSON) output).

What a hint pins (pg_hint_plan 1.6 on PostgreSQL 16):
  - the join tree with outer and inner sides: Leading((outer inner)), nested;
  - every join's method: NestLoop / HashJoin / MergeJoin(rels);
  - Memoize or NoMemoize(rels) for every nested loop;
  - every scan: SeqScan(a) / IndexScan(a index) / IndexOnlyScan(a index) /
    BitmapScan(a indexes) / TidScan(a);
  - parallelism: Set(max_parallel_workers_per_gather W), W = the plan's largest
    Workers Planned (0 without Gather); with W > 0 Parallel(a W hard) for the
    parallel-aware scans and Parallel(a 0 hard) for the others;
  - Set(enable_X off) for what the plan does not use: Materialize, Memoize,
    Incremental Sort, Gather Merge, hashed aggregation;
  - with --rows, Rows(rels #n) for every join: the hinted planner then sees the
    picking planner's row estimates (hash batches, Memoize sizes, Gather costs).
What it cannot pin: where Gather / Gather Merge, Materialize and Sort go, and
everything the executing planner derives from its own estimates.  Whether a hinted
plan came out as picked is for the run: compare core_shape of both plans.
"""
import argparse
import gzip
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import m1m3  # noqa: E402
from m1m3 import CONFIGS, Server, shape  # noqa: E402

JOINS = {'Nested Loop': 'NestLoop', 'Hash Join': 'HashJoin', 'Merge Join': 'MergeJoin'}
SCANS = {'Seq Scan': 'SeqScan', 'Index Scan': 'IndexScan', 'Index Only Scan': 'IndexOnlyScan',
         'Bitmap Heap Scan': 'BitmapScan', 'Tid Scan': 'TidScan', 'Tid Range Scan': 'TidScan'}
# Set(... off) when the plan has none of these node types (hashed aggregation: below)
OFF_UNLESS = {'Materialize': 'enable_material', 'Memoize': 'enable_memoize',
              'Incremental Sort': 'enable_incremental_sort', 'Gather Merge': 'enable_gathermerge'}


def rels_str(rels):
    return ' '.join(sorted(rels))


def index_names(n):
    """the indexes under a bitmap heap scan"""
    out = [n['Index Name']] if 'Index Name' in n else []
    for c in n.get('Plans', []):
        out += index_names(c)
    return out


def unwrap(n):
    """the node below single-input wrappers (Hash, Materialize, Memoize, Sort, Gather, ...)"""
    while n['Node Type'] not in JOINS and n['Node Type'] not in SCANS and len(n.get('Plans', [])) == 1:
        n = n['Plans'][0]
    return n


class PlanHints:
    """walks one plan; hint() assembles the hint string"""

    def __init__(self, plan, rows=False):
        self.rows = rows
        self.joins, self.memo, self.scans, self.warnings = [], [], [], []
        self.types, self.agg = set(), set()
        self.workers = 0
        root = plan['Plan'] if 'Plan' in plan else plan
        self.tree, self.rels = self.walk(root)

    def walk(self, n):
        t = n['Node Type']
        self.types.add(t)
        if t == 'Aggregate':
            self.agg.add(n.get('Strategy'))
        if t in ('Gather', 'Gather Merge'):
            self.workers = max(self.workers, n.get('Workers Planned', 0))
        kids = [c for c in n.get('Plans', []) if c.get('Parent Relationship') not in ('InitPlan', 'SubPlan')]
        if len(kids) != len(n.get('Plans', [])):
            self.warnings.append(f'{t}: InitPlan/SubPlan not hinted')
        if t in JOINS:
            (lo, ro), (li, ri) = self.walk(kids[0]), self.walk(kids[1])
            rels = ro | ri
            self.joins.append((JOINS[t], rels, n['Plan Rows']))
            if t == 'Nested Loop':
                self.memo.append((rels, kids[1]['Node Type'] == 'Memoize'))
            return (lo, li), rels
        if t in SCANS and 'Alias' in n:
            a = n['Alias']
            if t == 'Bitmap Heap Scan':
                hint = f"BitmapScan({a} {' '.join(index_names(n))})"
                self.types |= {c['Node Type'] for c in n.get('Plans', [])}
            elif 'Index Name' in n:
                hint = f"{SCANS[t]}({a} {n['Index Name']})"
            else:
                hint = f'{SCANS[t]}({a})'
            self.scans.append((a, hint, bool(n.get('Parallel Aware'))))
            return a, {a}
        if 'Alias' in n and not kids:      # function, values, CTE scans ...
            self.warnings.append(f'{t} on {n["Alias"]}: scan not hinted')
            return n['Alias'], {n['Alias']}
        if len(kids) == 1:
            return self.walk(kids[0])
        if not kids:
            return None, set()
        self.warnings.append(f'{t} with {len(kids)} inputs: only the first is hinted')
        for c in kids[1:]:
            self.walk(c)
        return self.walk(kids[0])

    def leading(self, tr):
        return tr if isinstance(tr, str) else f'({self.leading(tr[0])} {self.leading(tr[1])})'

    def hint(self):
        h = []
        if isinstance(self.tree, tuple):
            h.append(f'Leading({self.leading(self.tree)})')
        h += [f'{m}({rels_str(r)})' for m, r, _ in self.joins]
        h += [f"{'Memoize' if m else 'NoMemoize'}({rels_str(r)})" for r, m in self.memo]
        h += [s for _, s, _ in self.scans]
        if self.workers:
            h += [f'Parallel({a} {self.workers if p else 0} hard)' for a, _, p in self.scans]
        if self.rows:
            h += [f'Rows({rels_str(r)} #{max(1, round(n))})' for _, r, n in self.joins]
        h.append(f'Set(max_parallel_workers_per_gather {self.workers})')
        h += [f'Set({g} off)' for t, g in OFF_UNLESS.items() if t not in self.types]
        if 'Aggregate' in self.types and 'Hashed' not in self.agg and 'Mixed' not in self.agg:
            h.append('Set(enable_hashagg off)')
        return '/*+ ' + ' '.join(h) + ' */'


def core_shape(n):
    """the joins and scans of a plan with their methods, indexes, Memoize and parallel flags, without the
    wrappers: two plans with the same core_shape are the same plan as far as a hint can say"""
    n = unwrap(n['Plan'] if 'Plan' in n else n)
    t = n['Node Type']
    if t in JOINS:
        kids = [c for c in n['Plans'] if c.get('Parent Relationship') not in ('InitPlan', 'SubPlan')]
        memo = '+M' if t == 'Nested Loop' and kids[1]['Node Type'] == 'Memoize' else ''
        return f'{JOINS[t]}{memo}[{core_shape(kids[0])}, {core_shape(kids[1])}]'
    if 'Alias' in n:
        idx = ' '.join(index_names(n)) if t == 'Bitmap Heap Scan' else n.get('Index Name', '')
        return f"{SCANS.get(t, t)}{'*' if n.get('Parallel Aware') else ''}({n['Alias']}{' ' + idx if idx else ''})"
    return t


def describe(plan, rows):
    ph = PlanHints(plan, rows)
    return dict(hint=ph.hint(), core=core_shape(plan), shape=shape(plan['Plan']), workers=ph.workers,
                cost=plan['Plan']['Total Cost'], warnings=ph.warnings)


def load_done(out):
    done = set()
    if os.path.exists(f'{out}/hints.jsonl'):
        for line in open(f'{out}/hints.jsonl'):
            if line.strip():
                r = json.loads(line)
                done.add(f"{r['mode']}|{r['query']}")
    return done


def tags_of(mode, args):
    return ['pg'] if mode == 'm0' else (['pg'] if args.stock_in_modes else []) + args.configs.split(',')


def collect(args):
    skip = set(args.skip.split(',')) - {''}
    temps = [q for q in args.templates.split(',') if q and q not in skip]
    modes = args.modes.split(',')
    work = [(f'{q}-0', bench.queries_for(args, f'{q}-0')) for q in temps]
    for m in modes:
        if not os.path.exists(f'{m1m3.INSTALL[m]}/postgres'):
            sys.exit(f'no {m} binaries in {m1m3.INSTALL[m]} (--{m}_bin)')
    os.makedirs(args.out, exist_ok=True)
    with open(f'{args.out}/meta.jsonl', 'a') as f:
        f.write(json.dumps(dict(vars(args), templates=','.join(temps), started=time.strftime('%F %T'),
                                bin_dirs={m: m1m3.INSTALL[m] for m in modes})) + '\n')
    done = load_done(args.out)
    todo_total = sum(1 for _, qs in work for m in modes for name, _ in qs if f'{m}|{name}' not in done)
    print(f'{sum(len(qs) for _, qs in work)} queries x modes {",".join(modes)}; {todo_total} (mode, query) pairs '
          f'to plan; hints in {args.out}/hints.jsonl', flush=True)
    srv = Server(args)
    plans = bench.PlanLog(args.out, True)
    res = open(f'{args.out}/hints.jsonl', 'a')
    t0, n = time.time(), 0
    for t, qs in work:
        prof = f'{args.profiles}/{args.workload}/{t}'
        for mode in modes:
            todo = [(name, sql) for name, sql in qs if f'{mode}|{name}' not in done]
            if not todo:
                continue
            if mode != 'm0' and not os.path.isdir(prof):
                print(f'WARNING: no profiles for {t} in {prof}', flush=True)
            srv.use(mode)
            for name, sql in todo:
                row = dict(mode=mode, query=name, template=t)
                for tag in tags_of(mode, args):
                    try:
                        st = bench.tag_sets(mode, tag, prof, args)
                        for _ in range(args.warmup):
                            srv.explain(sql, st, False)
                        runs, shapes, d = [], set(), None
                        if args.analyze:
                            p = srv.explain(sql, st, True)
                            if p is None:
                                raise RuntimeError(f'EXPLAIN ANALYZE hit the {args.timeout} timeout')
                            d = describe(p, args.rows)
                            d['exec_ms'] = p['Execution Time']
                            runs.append(p['Planning Time'])
                            shapes.add(d['shape'])
                            plans.write(mode, t, dict(mode=mode, query=name, tag=tag, run=0, plan=p))
                        while len(runs) < args.plan_repeat:
                            p = srv.explain(sql, st, False)
                            if d is None:
                                d = describe(p, args.rows)
                                plans.write(mode, t, dict(mode=mode, query=name, tag=tag, run=0, plan=p))
                            runs.append(p['Planning Time'])
                            shapes.add(shape(p['Plan']))
                        d.update(plan_ms=statistics.median(runs), plan_runs=runs, stable=len(shapes) == 1)
                        row[tag] = d
                    except Exception as e:  # noqa: BLE001 (recorded per tag)
                        row[tag] = dict(error=str(e)[-500:])
                res.write(json.dumps(row) + '\n')
                res.flush()
                n += 1
                el = time.time() - t0
                cells = ' | '.join(f"{k} {v['plan_ms']:.0f}ms{'' if v['stable'] else ' UNSTABLE'}"
                                   if 'plan_ms' in v else f'{k} ERR' for k, v in row.items() if isinstance(v, dict))
                print('%s %-16s %5d/%d %s | %s' % (mode, name, n, todo_total, time.strftime('%H:%M:%S', time.gmtime(el)),
                                                cells), flush=True)
    res.close()
    print(f'done in {(time.time() - t0) / 3600:.2f} h', flush=True)


def from_plans(args):
    """hints.jsonl lines from a bench.py run (its plans/ and results.jsonl)"""
    modes = args.modes.split(',')
    rows = bench.load_rows(args.from_plans)
    os.makedirs(args.out, exist_ok=True)
    done = load_done(args.out)
    res = open(f'{args.out}/hints.jsonl', 'a')
    n = 0
    for mode in modes:
        d = f'{args.from_plans}/plans/{mode}'
        if not os.path.isdir(d):
            print(f'no plans for {mode} in {d}')
            continue
        for fn in sorted(os.listdir(d)):
            first = {}
            for line in gzip.open(f'{d}/{fn}', 'rt'):
                r = json.loads(line)
                if r['run'] == 0:
                    first.setdefault((r['query'], r['tag']), r['plan'])
            for q in sorted({q for q, _ in first}):
                if f'{mode}|{q}' in done:
                    continue
                bench_row = rows.get(f'{mode}|{q}', {})
                row = dict(mode=mode, query=q, template=fn.split('.')[0])
                for tag in tags_of(mode, args):
                    b = bench_row.get(tag, {})
                    src = b.get('reused_from') or tag
                    if (q, src) not in first:
                        row[tag] = dict(error=f'no plan of {src} in {d}/{fn}')
                        continue
                    x = describe(first[(q, src)], args.rows)
                    x.update(plan_ms=b.get('plan_ms'), from_tag=src, exec_ms=b.get('exec_ms'))
                    row[tag] = x
                res.write(json.dumps(row) + '\n')
                n += 1
    res.close()
    print(f'{n} (mode, query) lines added to {args.out}/hints.jsonl')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if '--hint' in sys.argv:
        ap.add_argument('--hint', required=True)
        ap.add_argument('--rows', action='store_true')
        args = ap.parse_args()
        p = json.load(open(args.hint))
        p = p[0] if isinstance(p, list) else p
        d = describe(p, args.rows)
        print(d['hint'])
        print('core:', d['core'])
        for w in d['warnings']:
            print('warning:', w)
        return
    bench.add_common_args(ap)
    ap.set_defaults(modes='m0,m1,m4', warmup=1)
    ap.add_argument('--plan_repeat', type=int, default=3, help='EXPLAIN runs per tag; planning time = their median')
    ap.add_argument('--analyze', action='store_true', help='the first run is EXPLAIN ANALYZE (records exec_ms)')
    ap.add_argument('--rows', action='store_true', help='add Rows hints with the picking planner\'s join estimates')
    ap.add_argument('--from_plans', help='a bench.py --out directory: hints from its plan logs, no server')
    args = ap.parse_args()
    m1m3.INSTALL.update({m: getattr(args, f'{m}_bin') for m in m1m3.MODES})
    for c in args.configs.split(','):
        if c not in CONFIGS:
            sys.exit(f'unknown configuration {c}; known: {", ".join(CONFIGS)}')
    if args.from_plans:
        from_plans(args)
    else:
        collect(args)


if __name__ == '__main__':
    main()
