"""Planner scores of an experiment's plans (plan_collect.py's EXP/library.json), compared across the
configurations, as CSV.

    python3 score_report.py --exp EXP [--members m5.ec,m5.ep,...] [--base m5.ec] [--templates ...]
        [--out DIR] [--no_rebuild]

The library is rebuilt from EXP/plans/*/hints.jsonl first (--no_rebuild: as it is), so a step 2
that is still running or was stopped is reported as far as it got.  Writes to --out (default
EXP/report):

  scores.csv   one row per (query, member = <pg>.<tag>): objective (main), K (add_path_limit),
               plan_id, shared (members with this plan), plan_ms (with the envelope), plan_ms_main,
               env_ms; score (the final relation, by the main objective, against the cheapest F(s)
               of the final candidates: depends on the configuration); score_complete /
               score_partial (the top join's complete / partial path, each against its envelope
               C* / C*_p, the same for every configuration of the query), top_used (which of the
               two the plan is built on), score_used (that one's score); u0..u8 = the top-join
               scores of the used path by objective 0..8 (obj_complete / obj_partial); point_cost,
               cost; exec_ms / timeout when step 3 ran the plan (EXP/runs/results.jsonl).
  summary.csv  one row per member: queries, distinct plans, plans equal to --base's, median plan
               times; per objective o (0 worst penalty, 1 E[penalty], 2 worst cost, 3 E[cost],
               6 penalty count, 8 point cost): mean_o and median_o of u_o; win_o = the share of
               queries where the member's plan is (one of) the best by u_o among the members;
               lower_o / equal_o / higher_o = queries where u_o is below / equal to / above --base's;
               gmean exec_ms when step 3 has results for all of them.

u_o compares the plans of all members of a query on one scale: same scenarios, and for the
penalty objectives (0, 1, 6) the same envelope.  A member that did not load the envelope (ec, wc:
their objectives do not use it) has no penalty values (empty).
"""
import argparse
import collections
import csv
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m1m3  # noqa: E402
import plan_collect  # noqa: E402

OBJS = ('0', '1', '2', '3', '4', '5', '6', '8')
SUMMARY_OBJS = ('0', '1', '2', '3', '6', '8')
ONAME = {'0': 'worst penalty', '1': 'E[penalty]', '2': 'worst cost', '3': 'E[cost]', '4': 'worst startup',
         '5': 'E[startup]', '6': 'penalty count', '8': 'point cost'}


def qnum(name):
    m = re.search(r'_(\d+)$', name)
    return int(m.group(1)) if m else 0


def num(x):
    return x if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x)) else None


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fmt(x):
    if x is None:
        return ''
    if isinstance(x, float):
        return f'{x:.6g}'
    return x


def load_exec(exp):
    """{plan_id: (exec_ms, timeout)} from step 3 (the last result line of a task without an error)"""
    path = f'{exp}/runs/results.jsonl'
    out = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'exec_ms' in r and 'error' not in r:
                out[r['id']] = (r['exec_ms'], r.get('timeout', False))
    return out


def rows_of(lib, members, temps, execs):
    rows = []
    for name in sorted(lib['queries'], key=lambda n: (int(n.split('-')[0]), qnum(n))):
        q = lib['queries'][name]
        if temps and q['template'] not in temps:
            continue
        for pid, p in q['plans'].items():
            for k, m in p['members'].items():
                if members and k not in members:
                    continue
                mode, tag = k.split('.', 1)
                cfg = m1m3.CONFIGS.get(tag)
                s = m.get('score') or {}
                used = s.get('top_used')
                uobj = s.get('obj_complete' if used == 'complete' else 'obj_partial') if used else None
                r = dict(query=name, template=q['template'], member=k, mode=mode, tag=tag,
                         objective=cfg[0] if cfg else '', K=cfg[3] if cfg else '', plan_id=pid,
                         shared=len(p['members']), plan_ms=m['plan_ms'], plan_ms_main=m['plan_ms_main'],
                         env_ms=m['env_ms'], score=num(s.get('score')), score_complete=num(s.get('score_complete')),
                         score_partial=num(s.get('score_partial')), top_used=used or '',
                         top_partial_filled=s.get('top_partial_filled', ''),
                         score_used=num(s.get('score_complete' if used == 'complete' else 'score_partial'))
                         if used else None,
                         point_cost=num(s.get('point_cost')), cost=num(m.get('cost')))
                for o in OBJS:
                    r[f'u{o}'] = num((uobj or {}).get(o))
                e = execs.get(pid)
                r['exec_ms'], r['timeout'] = (e[0], e[1]) if e else (None, '')
                rows.append(r)
    return rows


def summarize(rows, base):
    by_q = collections.defaultdict(dict)
    for r in rows:
        by_q[r['query']][r['member']] = r
    members = sorted({r['member'] for r in rows}, key=lambda k: (k.split('.')[0], tag_order(k.split('.', 1)[1])))
    out = []
    for k in members:
        mine = [qs[k] for qs in by_q.values() if k in qs]
        d = collections.OrderedDict(member=k, objective=mine[0]['objective'], K=mine[0]['K'], queries=len(mine),
                                    distinct_plans=len({r['plan_id'] for r in mine}))
        if base:
            both = [(qs[k], qs[base]) for qs in by_q.values() if k in qs and base in qs]
            d[f'same_plan_as_{base}'] = sum(a['plan_id'] == b['plan_id'] for a, b in both)
        d['median_plan_ms'] = statistics.median(r['plan_ms'] for r in mine)
        d['median_plan_ms_main'] = statistics.median(r['plan_ms_main'] for r in mine)
        d['median_score_used'] = med([r['score_used'] for r in mine])
        for o in SUMMARY_OBJS:
            vals = [r[f'u{o}'] for r in mine if r[f'u{o}'] is not None]
            d[f'mean_{o}'] = statistics.mean(vals) if vals else None
            d[f'median_{o}'] = statistics.median(vals) if vals else None
            wins = n = 0
            for qs in by_q.values():
                if k not in qs or qs[k][f'u{o}'] is None:
                    continue
                best = min(r[f'u{o}'] for r in qs.values() if r[f'u{o}'] is not None)
                n += 1
                wins += qs[k][f'u{o}'] <= best * (1 + 1e-9) + 1e-9
            d[f'win_{o}'] = wins / n if n else None
            if base:
                lo = eq = hi = 0
                for qs in by_q.values():
                    if k in qs and base in qs and qs[k][f'u{o}'] is not None and qs[base][f'u{o}'] is not None:
                        a, b = qs[k][f'u{o}'], qs[base][f'u{o}']
                        if abs(a - b) <= 1e-9 * max(1.0, abs(b)):
                            eq += 1
                        elif a < b:
                            lo += 1
                        else:
                            hi += 1
                d[f'lower_{o}'], d[f'equal_{o}'], d[f'higher_{o}'] = lo, eq, hi
        ex = [r['exec_ms'] for r in mine]
        d['exec_runs'] = sum(x is not None for x in ex)
        d['gmean_exec_ms'] = gmean(ex) if ex and all(x is not None for x in ex) else None
        d['timeouts'] = sum(1 for r in mine if r['timeout'] is True)
        out.append(d)
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def tag_order(tag):
    grid = m1m3.GRID.split(',')
    return (0, grid.index(tag), '') if tag in grid else (1, 0, tag)


def write_csv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: fmt(r.get(c)) for c in cols})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--members', default='', help='<pg>.<tag>s to report (default: all in the library)')
    ap.add_argument('--base', default='m5.ec', help='member the others are compared with (lower/equal/higher)')
    ap.add_argument('--templates', default='', help='e.g. 1,2,3 (default: all)')
    ap.add_argument('--out', help='default EXP/report')
    ap.add_argument('--no_rebuild', action='store_true', help='use EXP/library.json as it is')
    args = ap.parse_args()
    exp = os.path.abspath(os.path.expanduser(args.exp))
    out = os.path.abspath(os.path.expanduser(args.out or f'{exp}/report'))
    if args.no_rebuild:
        if not os.path.exists(f'{exp}/library.json'):
            sys.exit(f'no {exp}/library.json')
        lib = json.load(open(f'{exp}/library.json'))
    else:
        lib = plan_collect.build_library(exp)
    plan_collect.print_library(lib, exp)
    members = set(x for x in args.members.split(',') if x)
    temps = {f'{t}-0' for t in args.templates.split(',') if t}
    execs = load_exec(exp)
    rows = rows_of(lib, members, temps, execs)
    if not rows:
        sys.exit('no rows: check --members / --templates against the library')
    have = {r['member'] for r in rows}
    base = args.base if args.base in have else None
    if args.base and not base:
        print(f'--base {args.base} is not in the report: no lower/equal/higher columns')
    summary = summarize(rows, base)
    os.makedirs(out, exist_ok=True)
    write_csv(f'{out}/scores.csv', rows)
    write_csv(f'{out}/summary.csv', summary)
    nq = len({r['query'] for r in rows})
    print(f'{len(rows)} (query, member) rows, {nq} queries; step 3 results for '
          f'{sum(r["exec_ms"] is not None for r in rows)} of them')
    print(f'wrote {out}/scores.csv and {out}/summary.csv\n')
    hdr = f"{'member':10s} {'n':>5s} {'plans':>5s} {'plan_ms':>8s}" + ''.join(
        f" {('mean ' + ONAME[o])[:13]:>13s}" for o in SUMMARY_OBJS) + ''.join(
        f" {'win ' + o:>6s}" for o in SUMMARY_OBJS)
    print(hdr)
    for d in summary:
        print(f"{d['member']:10s} {d['queries']:5d} {d['distinct_plans']:5d} {d['median_plan_ms']:8.1f}"
              + ''.join(f" {fmt(d[f'mean_{o}']) if d[f'mean_{o}'] is not None else '-':>13}" for o in SUMMARY_OBJS)
              + ''.join(f" {'%.0f%%' % (100 * d[f'win_{o}']) if d[f'win_{o}'] is not None else '-':>6s}"
                        for o in SUMMARY_OBJS))
    print('\nmean / win: the top-join score of the plan each member picked, by each objective, on one scale per '
          'query (win: its plan is the best among the members); "-": the member has no such value (ec / wc '
          'do not load the envelope, so no penalty objectives).')


if __name__ == '__main__':
    main()
