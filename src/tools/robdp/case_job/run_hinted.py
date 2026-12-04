"""Run the plans that plan_hints.py collected, every planner's, on one binary
(stock PostgreSQL 16.2 with pg_hint_plan), so that execution is measured on the
same executor for all and planning is measured where the plan was picked.

    python3 run_hinted.py --plans '~/experiments/{mode}-plans-1128' --out ~/experiments/hinted-1128
        [--modes m0,m1,m4] [--tags pg,cost0,pen8] [--check_only] [--rows] [--native]
        [--repeat 3] [--warmup 1] [--timeout 60s] [--templates ...] [--skip ...] [--per N]
    python3 run_hinted.py --out DIR --report [--csv FILE] [--rows]

--plans: the plan_hints.py output directory of each mode ({mode} is replaced).
The queries are those of the hints files (their SQL from --queries), template by
template in --templates order, every mode of a template back to back (the same
cache state for all, as bench.py), at most --per per template.

The server on --pgdata runs --exec_bin (default install/m0/bin) throughout.  Every
statement: LOAD 'pg_hint_plan', max_parallel_workers_per_gather = --par and
--base_gucs, then the hint comment and the query.  Per (mode, query, tag):
  1. check: EXPLAIN (FORMAT JSON) of the hinted query, with pg_hint_plan's
     debug_print; core_match = core_shape of the hinted plan equals the collected
     plan's (joins, scans, methods, indexes, Memoize, parallel scans), shape_match =
     the full node shape too (Gather, Hash, Sort, Materialize placement);
     hint_report = pg_hint_plan's not used / duplicated / error hints;
     the hint that runs is searched for (fit): the hint without Rows, then with
     the picking planner's join estimates as Rows, then with Rows where a partial
     node's 1 row counts as the parallel divisor (with --rows: the Rows ones
     first); for each, a Memoize repair: pg_hint_plan's Memoize(rels) only allows
     a Memoize, so where the plan leaves out one that was picked, the Rows of
     those nested loops' outer sides are raised 10, 100, ... times (--repair_k;
     every other join pinned at the executing planner's estimate); then, if only
     the shape differs (Gather placement, partial aggregation), the same with
     Set(parallel_tuple_cost v) for v in --shape_repair.  The first variant with
     the picked shape runs, else the first with the picked core, else the first
     (variant, repair, shape_repair, tries; the check plan records the hint);
  2. unless --check_only: --warmup untimed runs, then --repeat EXPLAIN (ANALYZE,
     SUMMARY, FORMAT JSON) runs under statement_timeout --timeout; exec_ms = their
     median (a timeout counts as the timeout and ends the repeats).  A tag whose
     hint equals an earlier tag's of the same (mode, query) reuses its times
     (reused_from).  plan_ms = the planning time collected by plan_hints.py (the
     picking planner's), total_ms = plan_ms + exec_ms; hinted_plan_ms is the
     executing planner's own planning time (not part of total_ms).
--rows: try the hints with Rows first.
--native: also run m0's queries without any hint (tag native), a check of what
the hints cost or change.
Every run is resumable: DIR/results.jsonl, one line per (mode, query); the checked
and executed plans go to DIR/plans/<mode>/<template>.jsonl.gz; DIR/notes.md says
what ran.

--report: against m0's hinted stock plan (tag pg): per mode and tag the share of
plans that came out as picked, the geomean speedup of execution and of planning +
execution (> 1 = faster), the same on the queries where both plans matched, sums,
timeouts; then per template.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import m1m3  # noqa: E402
from m1m3 import ROOT, Server, shape  # noqa: E402
from plan_hints import PlanHints, build_info, core_shape, rels_str, unpack_row  # noqa: E402

MEMO_RE = re.compile(r'(?<![A-Za-z])Memoize\(([^)]*)\)')
ROWS_RE = re.compile(r'\s*Rows\([^)]*\)')
REPORT_SECTIONS = ('used hint:', 'not used hint:', 'duplication hint:', 'error hint:')


def hint_report(stderr):
    """pg_hint_plan's debug_print sections and hint syntax errors, from psql's stderr"""
    out = collections.defaultdict(list)
    cur = None
    for line in stderr.splitlines():
        s = line.strip()
        if 'hint syntax error' in s:
            out['syntax'].append(s)
            continue
        if s.endswith('pg_hint_plan:'):
            cur = None
            continue
        if s in REPORT_SECTIONS:
            cur = s[:-1].replace(' hint', '').replace(' ', '_')
            continue
        if cur and s and not re.match(r'^(LOG|NOTICE|WARNING|INFO|DEBUG\d?|ERROR):', s):
            out[cur].append(s)
        elif re.match(r'^(LOG|NOTICE|WARNING|INFO|DEBUG\d?|ERROR):', s):
            cur = None
    return {k: v for k, v in out.items() if k != 'used'} | {'n_used': len(out.get('used', []))}


def memo_repair(srv, sql, hint, plan, want_core, ks):
    """pg_hint_plan's Memoize(rels) only allows a Memoize: stock costing may still leave the inner side
    plain.  For the nested loops the hint memoizes and the plan does not, raise the Rows of their outer
    sides k times (more calls, more cache hits) and pin every other join at the executing planner's own
    estimate, for k in ks until core_shape comes out as picked.  None when no Memoize is missing."""
    want = {frozenset(x.split()) for x in MEMO_RE.findall(hint)}
    ph = PlanHints(plan)
    missing = want - {frozenset(r) for r, m in ph.memo if m}
    if not missing:
        return None
    rows = {frozenset(r): n for _, r, n, _ in ph.joins}
    inflate = {frozenset(ph.outer[m]) for m in missing if m in ph.outer}
    if not inflate & set(rows):    # only base-rel outer sides: Rows() takes two or more relations
        return dict(k=None, why='outer sides are base relations: ' + ', '.join(rels_str(r) for r in inflate))
    base = ROWS_RE.sub('', hint).rstrip()
    base = base[:-2].rstrip() if base.endswith('*/') else base
    for i, k in enumerate(ks):
        rh = ' '.join(f'Rows({rels_str(r)} #{max(1, round(n * (k if r in inflate else 1)))})' for r, n in rows.items())
        h2 = f'{base} {rh} */'
        p2, err2 = srv.hinted(sql, h2, False, debug=True)
        if core_shape(p2) == want_core:
            return dict(k=k, hint=h2, plan=p2, err=err2, inflated=sorted(rels_str(r) for r in inflate), tries=i + 1)
    return dict(k=None, why=f'no match up to x{ks[-1]:g}', inflated=sorted(rels_str(r) for r in inflate),
                tries=len(ks))


def fit(srv, sql, h, args):
    """the hint that runs: the first variant whose hinted plan has the picked shape, else the first with
    the picked core_shape, else the first.  Variants: the hint without Rows, then with them (the other way
    round with --rows); each with the Memoize repair, then, if only the shape differs, with
    Set(parallel_tuple_cost v) for v in --shape_repair (Gather placement, partial aggregation)."""
    bases = [('rows', h['hint_rows']), ('rows_div', h.get('hint_rows_div')), ('plain', h['hint'])] if args.rows \
        else [('plain', h['hint']), ('rows', h['hint_rows']), ('rows_div', h.get('hint_rows_div'))]
    bases = [(v, x) for i, (v, x) in enumerate(bases) if x and x not in [y for _, y in bases[:i]]]
    best, tries = None, 0
    for variant, hint in bases:
        p, err = srv.hinted(sql, hint, False, debug=True)
        tries += 1
        rep = None
        if core_shape(p) != h['core'] and args.repair_k:
            rep = memo_repair(srv, sql, hint, p, h['core'], args.repair_k)
            tries += rep.pop('tries', 0) if rep else 0
            if rep and rep['k']:
                hint, p, err = rep.pop('hint'), rep.pop('plan'), rep.pop('err')
        f = dict(hint=hint, plan=p, err=err, variant=variant, repair=rep, shape_repair=None)
        core = core_shape(p) == h['core']
        if core and shape(p['Plan']) == h['shape']:
            return dict(f, tries=tries)
        if core:
            for v in args.shape_repair:
                h2 = hint[:-2].rstrip() + f' Set(parallel_tuple_cost {v:g}) */'
                p2, e2 = srv.hinted(sql, h2, False, debug=True)
                tries += 1
                if core_shape(p2) == h['core'] and shape(p2['Plan']) == h['shape']:
                    return dict(f, hint=h2, plan=p2, err=e2, shape_repair=v, tries=tries)
        if best is None or (core and not best[0]):
            best = (core, f)
    return dict(best[1], tries=tries)


class HintServer(Server):
    """Server whose statements load pg_hint_plan and carry a hint comment"""

    def hinted(self, sql, hint, analyze, debug=False):
        a = self.args
        pre = "LOAD 'pg_hint_plan';\nSET max_parallel_workers_per_gather = %s;\n" % a.par
        for x in a.base_gucs.split(','):
            if x:
                pre += "SET %s = '%s';\n" % tuple(x.split('=', 1))
        if analyze:
            pre += "SET statement_timeout = '%s';\n" % a.timeout
        if debug:
            pre += "SET pg_hint_plan.debug_print = on;\nSET pg_hint_plan.message_level = notice;\n"
        q = pre + (hint + '\n' if hint else '') + 'EXPLAIN (%sSUMMARY, FORMAT JSON) %s;\n' % (
            'ANALYZE, ' if analyze else '', sql.rstrip().rstrip(';'))
        r = self.psql(q, timeout=3600)
        if not r.stdout.strip():
            if 'statement timeout' in r.stderr:
                return None, r.stderr
            raise RuntimeError(r.stderr[-500:])
        return json.loads(r.stdout)[0], r.stderr


def load_hints(path):
    rows = collections.OrderedDict()
    for r in bench.jsonl(path):
        rows[r['query']] = r
    for r in rows.values():
        unpack_row(r)
    return rows


def plans_dir(args, mode):
    return os.path.expanduser(args.plans.replace('{mode}', mode))


def query_sql(args, t, name, cache={}):
    if t not in cache:
        cache[t] = json.load(open(f'{args.queries}/{t}_{args.workload}/raw_data/{t}_testing.json'))
    return cache[t][name]


def write_notes(args, modes, tags, n):
    path = f'{args.out}/notes.md'
    first = not os.path.exists(path)
    with open(path, 'a') as f:
        if first:
            b = build_info(m1m3.INSTALL['m0'])
            so = f"{os.path.dirname(m1m3.INSTALL['m0'])}/lib/postgresql/pg_hint_plan.so"
            ext = f"{os.path.dirname(m1m3.INSTALL['m0'])}/share/postgresql/extension"
            vers = sorted({m.group(1) for fn in (os.listdir(ext) if os.path.isdir(ext) else [])
                           for m in [re.match(r'pg_hint_plan--(\d+\.\d+(?:\.\d+)?)\.sql$', fn)] if m})
            md5 = hashlib.md5(open(so, 'rb').read()).hexdigest() if os.path.exists(so) else '(not found)'
            f.write(f"# Hinted runs ({time.strftime('%Y-%m-%d')})\n\n"
                    "Every planner's plans (collected by plan_hints.py) run on one binary with pg_hint_plan; "
                    "written by run_hinted.py (PG-Robust-v2/src/tools/robdp/case_job).\n\n"
                    f"## Executing binary\n\n- bin: `{b['bin']}`, {b.get('version')}\n"
                    f"- configure: `{b.get('configure', '?')}`\n"
                    f"- pg_hint_plan: `{so}` (md5 {md5}); extension scripts for versions {', '.join(vers) or '?'}\n\n"
                    "## Plans\n\n" + ''.join(f"- {m}: `{plans_dir(args, m)}` (see its notes.md)\n" for m in modes) +
                    f"\n## Settings\n\n- modes {','.join(modes)}; tags {','.join(tags)}"
                    f"{'; hint variants: with Rows first' if args.rows else '; hint variants: without Rows first'}"
                    f"{'; m0 also without hints (native)' if args.native else ''}\n"
                    f"- every statement: LOAD 'pg_hint_plan'; max_parallel_workers_per_gather = {args.par}; "
                    + '; '.join(x.replace('=', ' = ') for x in args.base_gucs.split(',') if x) + '\n'
                    + ('- check only: hinted EXPLAIN, no execution\n' if args.check_only else
                       f"- per plan: a hinted EXPLAIN (check), {args.warmup} untimed run(s), then {args.repeat} "
                       f"EXPLAIN ANALYZE runs (median), statement_timeout {args.timeout}\n")
                    + f"- hint search (fit): Memoize repair factors {','.join('%g' % k for k in args.repair_k) or 'none'}; "
                    f"parallel_tuple_cost values {','.join('%g' % v for v in args.shape_repair) or 'none'}\n"
                    + "- order: template by template; within a template every mode back to back\n\n"
                    "## Files\n\n- `results.jsonl`: one line per (mode, query): per tag core_match, shape_match, "
                    "hint_report, variant, repair, shape_repair, tries, hinted_plan_ms, exec_ms, runs, timeout, plan_ms (collected), total_ms, reused_from; "
                    "or error\n- `plans/<mode>/<template>.jsonl.gz`: the checked (kind check) and executed (kind run) "
                    "plans\n- `meta.jsonl`: the settings of every start\n\n## Runs\n\n")
        f.write(f"- {time.strftime('%F %T')} start: {n} (mode, query) pairs to run\n")


def run(args):
    modes = args.modes.split(',')
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    hints = {m: load_hints(f'{plans_dir(args, m)}/hints.jsonl') for m in modes}
    tags = args.tags.split(',')
    work = []   # (template, mode, [queries])
    for t in temps:
        for m in modes:
            qs = [q for q, r in hints[m].items() if r['template'] == t][:args.per]
            if qs:
                work.append((t, m, qs))
    os.makedirs(args.out, exist_ok=True)
    rows = bench.load_rows(args.out)
    todo_total = sum(1 for _, m, qs in work for q in qs if f'{m}|{q}' not in rows)
    with open(f'{args.out}/meta.jsonl', 'a') as f:
        f.write(json.dumps(dict(vars(args), started=time.strftime('%F %T'), exec_bin=m1m3.INSTALL['m0'])) + '\n')
    write_notes(args, modes, tags, todo_total)
    print(f'{sum(len(qs) for _, _, qs in work)} (mode, query) pairs, {todo_total} to run; results in {args.out}',
          flush=True)
    srv = HintServer(args)
    srv.use('m0')
    r, _ = srv.hinted('SELECT 1', '/*+ SeqScan(x) */', False)   # pg_hint_plan loads?
    plans = bench.PlanLog(args.out, True)
    res = bench.open_append(f'{args.out}/results.jsonl')
    tmo = bench.timeout_ms(args.timeout)
    t0, done = time.time(), 0
    for t, mode, qs in work:
        for name in qs:
            if f'{mode}|{name}' in rows:
                continue
            q0 = time.time()
            sql = query_sql(args, t, name)
            hrow = hints[mode][name]
            row = dict(mode=mode, query=name, template=t)
            timed = {}
            run_tags = [g for g in tags if g in hrow] + (['native'] if args.native and mode == 'm0' else [])
            for tag in run_tags:
                try:
                    if tag == 'native':
                        h, hint = {'plan_ms': hrow['pg'].get('plan_ms'), 'core': hrow['pg'].get('core'),
                                   'shape': hrow['pg'].get('shape')}, ''
                    else:
                        h = hrow[tag]
                        if 'error' in h:
                            row[tag] = dict(error='collection: ' + h['error'][-300:])
                            continue
                    if tag == 'native':
                        p, err = srv.hinted(sql, '', False)
                        f = dict(hint='', plan=p, err=err)
                    else:
                        f = fit(srv, sql, h, args)
                    hint, p, err = f['hint'], f['plan'], f['err']
                    plans.write(mode, t, dict(mode=mode, query=name, tag=tag, kind='check', plan=p, hint=hint))
                    d = dict(core_match=core_shape(p) == h['core'], shape_match=shape(p['Plan']) == h['shape'],
                             hinted_plan_ms=p['Planning Time'], plan_ms=h['plan_ms'])
                    for k in ('variant', 'repair', 'shape_repair', 'tries'):
                        if f.get(k) is not None:
                            d[k] = f[k]
                    if hint:
                        d['hint_report'] = hint_report(err)
                    if not d['core_match']:
                        d['hinted_core'] = core_shape(p)
                    if not args.check_only:
                        if hint in timed:
                            src = timed[hint]
                            d.update({k: row[src][k] for k in ('exec_ms', 'runs', 'timeout')}, reused_from=src)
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
                                plans.write(mode, t, dict(mode=mode, query=name, tag=tag, kind='run', run=i, plan=pa))
                            d.update(exec_ms=statistics.median(ex), runs=ex, timeout=to)
                            timed[hint] = tag
                        if d['plan_ms'] is not None:
                            d['total_ms'] = d['plan_ms'] + d['exec_ms']
                    row[tag] = d
                except Exception as e:  # noqa: BLE001 (recorded per tag)
                    row[tag] = dict(error=str(e)[-500:])
            row['wall_s'] = round(time.time() - q0, 2)
            res.write(json.dumps(row) + '\n')
            res.flush()
            rows[f'{mode}|{name}'] = row
            done += 1
            el = time.time() - t0
            eta = el / done * (todo_total - done)
            cells = ' | '.join('%s %s%s' % (k, ('%.0f%s' % (v['exec_ms'], '!' if v['timeout'] else ''))
                                            if 'exec_ms' in v else ('ERR' if 'error' in v else 'checked'),
                                            '' if v.get('core_match', True) else ' MISMATCH')
                               for k, v in row.items() if isinstance(v, dict))
            print('%s %-16s %5d/%d %s ETA %dh%02dm | %s' % (mode, name, done, todo_total,
                                                         time.strftime('%H:%M:%S', time.gmtime(el)),
                                                         eta // 3600, eta % 3600 // 60, cells), flush=True)
    res.close()
    with open(f'{args.out}/notes.md', 'a') as f:
        f.write(f"- {time.strftime('%F %T')} end: {done} pairs in {(time.time() - t0) / 3600:.2f} h\n")
    print(f'done in {(time.time() - t0) / 3600:.2f} h; report: python3 {sys.argv[0]} --out {args.out} --report',
          flush=True)


def gm(xs):
    xs = [x for x in xs if x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def report(args, rows=None):
    """rows: {'mode|query': {mode, query, template, <tag>: {...}}}, by default DIR/results.jsonl"""
    rows = bench.load_rows(args.out) if rows is None else rows
    base = {r['query']: r['pg'] for r in rows.values() if r['mode'] == 'm0' and isinstance(r.get('pg'), dict)
            and 'error' not in r['pg']}
    series = []
    for mode in m1m3.MODES:
        tg = sorted({k for r in rows.values() if r['mode'] == mode for k, v in r.items() if isinstance(v, dict)},
                    key=lambda x: (x not in ('pg', 'native'), x))
        series += [(mode, x) for x in tg]
    tmpl = lambda q: q.rsplit('_testing', 1)[0]  # noqa: E731
    print(f"{'series':12s} {'n':>5s} {'core%':>6s} {'shape%':>6s} {'hintErr':>7s} {'sp_exec':>8s} {'sp_total':>8s} "
          f"{'sp_ex_both':>10s} {'n_both':>6s} {'repair':>6s} {'rowsV':>5s} {'ptc':>4s} {'exec_s':>8s} {'plan_s':>8s} {'total_s':>8s} {'timeouts':>8s}")
    per_t = collections.defaultdict(dict)
    for mode, tag in series:
        xs = [(r['query'], r[tag]) for r in rows.values() if r['mode'] == mode and isinstance(r.get(tag), dict)
              and 'error' not in r[tag]]
        if not xs:
            continue
        core = sum(x['core_match'] for _, x in xs) / len(xs)
        shp = sum(x['shape_match'] for _, x in xs) / len(xs)
        herr = sum(bool(x.get('hint_report', {}).get('error') or x.get('hint_report', {}).get('syntax')
                        or x.get('hint_report', {}).get('not_used')) for _, x in xs)
        ex = [(q, x) for q, x in xs if 'exec_ms' in x and q in base and 'exec_ms' in base[q]]
        sp = gm([base[q]['exec_ms'] / x['exec_ms'] for q, x in ex])
        spt = gm([base[q]['total_ms'] / x['total_ms'] for q, x in ex if 'total_ms' in x and 'total_ms' in base[q]])
        both = [(q, x) for q, x in ex if x['core_match'] and base[q]['core_match']]
        spb = gm([base[q]['exec_ms'] / x['exec_ms'] for q, x in both])
        nrep = sum(bool((x.get('repair') or {}).get('k')) for _, x in xs)
        nrows = sum(x.get('variant', 'plain') != 'plain' for _, x in xs)
        nptc = sum(x.get('shape_repair') is not None for _, x in xs)
        es = sum(x['exec_ms'] for _, x in ex) / 1e3
        ps = sum(x.get('plan_ms') or 0 for _, x in ex) / 1e3
        print(f"{mode + '.' + tag:12s} {len(xs):5d} {100 * core:6.1f} {100 * shp:6.1f} {herr:7d} {sp:8.3f} {spt:8.3f} "
              f"{spb:10.3f} {len(both):6d} {nrep:6d} {nrows:5d} {nptc:4d} {es:8.1f} {ps:8.1f} {es + ps:8.1f} {sum(bool(x['timeout']) for _, x in ex):8d}")
        for q, x in ex:
            per_t[tmpl(q)].setdefault((mode, tag), []).append((base[q]['exec_ms'] / x['exec_ms'], x['core_match']))
    errs = collections.Counter((r['mode'], k) for r in rows.values() for k, v in r.items()
                               if isinstance(v, dict) and 'error' in v)
    if errs:
        print('errors: ' + ', '.join(f'{m}.{k} {n}' for (m, k), n in sorted(errs.items())))
    cols = [s for s in series if any(s in per_t[t] for t in per_t)]
    print('\nPer template: exec speedup vs m0.pg (geomean) / core match %')
    print(f"{'template':8s} " + ' '.join(f"{m + '.' + g:>14s}" for m, g in cols))
    for t in sorted(per_t, key=lambda x: int(x.split('-')[0])):
        print(f'{t:8s} ' + ' '.join(
            f"{gm([a for a, _ in per_t[t][c]]):7.2f}/{100 * sum(b for _, b in per_t[t][c]) / len(per_t[t][c]):5.0f}%"
            if c in per_t[t] else f"{'':>14s}" for c in cols))
    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['template', 'query', 'mode', 'tag', 'core_match', 'shape_match', 'exec_ms', 'plan_ms',
                        'total_ms', 'hinted_plan_ms', 'timeout', 'reused_from', 'repair_k', 'runs', 'error'])
            for r in rows.values():
                for k, v in r.items():
                    if isinstance(v, dict):
                        w.writerow([tmpl(r['query']), r['query'], r['mode'], k, v.get('core_match'), v.get('shape_match'),
                                    v.get('exec_ms'), v.get('plan_ms'), v.get('total_ms'), v.get('hinted_plan_ms'),
                                    v.get('timeout'), v.get('reused_from', ''), (v.get('repair') or {}).get('k', ''),
                                    ' '.join(f'{x:.3f}' for x in v.get('runs', [])), v.get('error', '')])
        print(f'per-query table: {args.csv}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--plans', help="plan_hints.py output of each mode, with {mode}, e.g. '~/experiments/{mode}-plans-1128'")
    ap.add_argument('--modes', default='m0,m1,m4')
    ap.add_argument('--tags', default='pg,cost0,pen8', help='tags to run, where a mode has them')
    ap.add_argument('--templates', default=bench.ALL_TEMPLATES)
    ap.add_argument('--skip', default='7,19,24,29')
    ap.add_argument('--per', type=int, default=200, help='at most this many queries per template (hints file order)')
    ap.add_argument('--check_only', action='store_true', help='hinted EXPLAIN only: do the plans come out as picked?')
    ap.add_argument('--rows', action='store_true', help='try the hints with Rows (the picking planner\'s join estimates) first')
    ap.add_argument('--native', action='store_true', help='also run m0 without hints (tag native)')
    ap.add_argument('--repair_k', default='10,100,1000,10000,100000,1000000',
                    help='Memoize repair factors (empty: no repair); see memo_repair')
    ap.add_argument('--shape_repair', default='1,10,100,0.01,0.001,0',
                    help='parallel_tuple_cost values to try when only the shape differs (empty: none)')
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--timeout', default='60s')
    ap.add_argument('--par', default='2', help='max_parallel_workers_per_gather (the hints set their own)')
    ap.add_argument('--base_gucs', default='enable_bitmapscan=off,geqo=off')
    ap.add_argument('--exec_bin', default=m1m3.default_bin('m0'), help='binaries with pg_hint_plan')
    ap.add_argument('--workload', default='cardinality')
    ap.add_argument('--queries', default=f'{ROOT}/data/par2qo-ep/imdb', help='<dir>/<q>-0_<workload>/raw_data/')
    ap.add_argument('--pgdata', default=f'{ROOT}/data/par2qo-ep/pgdata')
    ap.add_argument('--pglog', default=f'{ROOT}/data/par2qo-ep/pgdata.log')
    ap.add_argument('--host', default='/tmp')
    ap.add_argument('--user', default='postgres')
    ap.add_argument('--port', type=int, default=55503)
    ap.add_argument('--db', default='imdb')
    ap.add_argument('--server_opts', default='-c max_worker_processes=16')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--csv')
    args = ap.parse_args()
    args.out = os.path.expanduser(args.out)
    m1m3.INSTALL['m0'] = args.exec_bin
    args.repair_k = [float(x) for x in args.repair_k.split(',') if x]
    args.shape_repair = [float(x) for x in args.shape_repair.split(',') if x]
    if args.report:
        report(args)
        return
    if not args.plans:
        sys.exit('--plans is required to run')
    run(args)


if __name__ == '__main__':
    main()
