"""Planner scores of an experiment's plans (plan_collect.py's EXP/library.json), compared across the
configurations, as CSV.

    python3 score_report.py --exp EXP [--members m0.pg,m5.ec,m5.ep,...] [--base m5.ec] [--templates ...]
        [--top complete|used] [--exec_base m0.pg] [--out DIR] [--no_rebuild]

The library is rebuilt from EXP/plans/*/hints.jsonl first (--no_rebuild: as it is), so a step 2
that is still running or was stopped is reported as far as it got.

What is compared (--top): by default the best complete path at the end of the join search (DP),
scored against C*, whether or not the plan is made from it: the paper's comparison of the plans
of Tables(Q) (Algorithm 1, line 14), before the upper planning (aggregation, Gather, ...).  It
is there for every plan, and the same C* for every configuration of a query.  --top used: the
top-join path the plan is made from instead (complete against C*, partial per worker against
C*_p); none when the plan is made from another path the top keeps (the parallel-safe one kept
when the best complete path is not, top_used null).

Writes to --out (default EXP/report):

  scores.csv   one row per (query, member = <pg>.<tag>): objective (main), K (add_path_limit),
               plan_id, shared (members with this plan), plan_ms (with the envelope), plan_ms_main,
               env_ms; score (the final relation, by the main objective, against the cheapest F(s)
               of the final candidates: depends on the configuration); score_complete /
               score_partial (the top join's best complete / partial path, each against its
               envelope C* / C*_p), top_used (which of the two the plan is built on), score_used
               (that one's score); c0..c8 = the best complete path's scores by objective 0..8
               (obj_complete), u0..u8 = the used path's (obj_complete / obj_partial); m2's
               objective 6 is the count of the scenarios with a penalty; N (the scenarios),
               c_pnp / u_pnp = ProbNoPenalty = 1 - c6 / N, 1 - u6 / N (the paper's: the share
               without a penalty); point_cost, cost; exec_ms / timeout when step 3 ran the plan
               (EXP/runs/results.jsonl).
  summary.csv  one row per member: queries, distinct plans, plans equal to --base's, median plan
               times; per objective o (0 worst penalty, 1 E[penalty], 2 worst cost, 3 E[cost],
               pnp ProbNoPenalty: the higher the better, 8 point cost; the others: the lower the
               better) of the --top path: mean_o and median_o; win_o = the share of queries where
               the member's is (one of) the best by o among the members; better_o / equal_o /
               worse_o = queries where the member's value is better than / as good as / worse
               than --base's; gmean exec_ms when step 3 has results for all of them.
  by_template.md / .csv
               per template, per configuration family (ec: ec, 4ec, 8ec; a non-grid tag on its
               own): the mean over the template's queries of each member's own main objective of
               the --top path (objective 6: as ProbNoPenalty, in %), one cell = the K values
               (e.g. 1/4/8), and the change from the smallest to the largest K (ProbNoPenalty: in
               points); last rows: gmean (penalties: of x + 1, minus 1; ProbNoPenalty: the mean)
               and total over all queries (ProbNoPenalty: the share of all the queries' scenarios
               without a penalty); last row: the paper's Table 1 metric (paper_improvement), per K
               the mean over the templates of the % improvement over the smallest K (+ = better,
               ProbNoPenalty as a relative %), while the Δ column above is the change (− = lower).  The K values of a family are over the same queries: those
               that each K has the value for.  The .csv has one line per (template, member),
               with n and dropped (its queries left out as another K has no value).
  paper_improvement.md / .csv, paper_improvement_by_template.csv
               the paper's Table 1 metric (Section 6.1.1): per family, each K against the smallest
               K: per template the mean score (as in by_template), its % improvement (lower is
               better; ProbNoPenalty: higher), then the plain mean over the templates; No = the
               smallest K's mean over all queries.  A baseline mean of 0: 0% if it stays 0, left
               out if it becomes non-0 (no percentage); a mean that becomes 0: +100%.
               Note: the paper's K retains extra plans by a diversification function (retain_path_
               limit); the grid's K is add_path_limit (the best K by the main objective).
  tables_by_template.md, table1_exec_speedup.csv, table2_plan_exec_speedup.csv, table3_score.csv
               three tables per template (and gmean, total) and configuration family, a cell = the
               K values, over the same queries: those every member has an exec time for (step 3;
               a run stopped midway counts as far as it got).  1: the exec speedup over
               --exec_base (gmean over the queries of base / member; total: sum / sum); 2: the
               same of planning (plan_ms, with the envelope rounds' time) + exec; 3: by_template's
               score over those queries.  Without exec times: table 3 alone, over every query.
               The CSVs: a column per family and K (ec_K1, ec_K4, ec_K8, ...).

The scores compare the members of a query on one scale: same scenarios, and for the penalty
objectives (0, 1, 6) the same envelope.  A member that did not load the envelope (ec, wc: their
objectives do not use it) has no penalty values (empty).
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
# Which top-join path the summary and by_template compare (--top): 'c' = the best complete path at the end
# of the join search (DP), against C*, whether or not the plan is made from it (the paper's comparison at
# Tables(Q)); 'u' = the one the plan is made from (complete or partial, against C* / C*_p; none when the
# plan is made from another path the top keeps, e.g. the parallel-safe one).
TOP = 'c'
# The summary's objectives: <TOP>o, the lower the better, except 'pnp' = ProbNoPenalty = 1 - <TOP>6 / N (the
# paper's Example 7: the share of the scenarios without a penalty), the higher the better; m2's objective 6
# is the count of the scenarios with a penalty, N (1 - ProbNoPenalty), which ranks the plans the same.
SUMMARY_OBJS = ('0', '1', '2', '3', 'pnp', '8')
HIGHER_BETTER = {'pnp'}
ONAME = {'0': 'worst penalty', '1': 'E[penalty]', '2': 'worst cost', '3': 'E[cost]', '4': 'worst startup',
         '5': 'E[startup]', '6': 'penalty count', 'pnp': 'ProbNoPenalty', '8': 'point cost'}


def col(o):
    """the scores.csv column of a summary objective"""
    return f'{TOP}_pnp' if o == 'pnp' else f'{TOP}{o}'


def better(a, b, o):
    """-1 / 0 / 1: a is better than / as good as / worse than b by o"""
    if abs(a - b) <= 1e-9 * max(1.0, abs(b)):
        return 0
    return (-1 if a > b else 1) if o in HIGHER_BETTER else (-1 if a < b else 1)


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
                n = s.get('n')
                r['N'] = n or ''
                for pre, ob in (('c', s.get('obj_complete')), ('u', uobj)):
                    for o in OBJS:
                        r[f'{pre}{o}'] = num((ob or {}).get(o))
                    r[f'{pre}_pnp'] = 1.0 - r[f'{pre}6'] / n if n and r[f'{pre}6'] is not None else None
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
            c = col(o)
            vals = [r[c] for r in mine if r[c] is not None]
            d[f'mean_{o}'] = statistics.mean(vals) if vals else None
            d[f'median_{o}'] = statistics.median(vals) if vals else None
            wins = n = 0
            for qs in by_q.values():
                if k not in qs or qs[k][c] is None:
                    continue
                best = (max if o in HIGHER_BETTER else min)(r[c] for r in qs.values() if r[c] is not None)
                n += 1
                wins += better(qs[k][c], best, o) <= 0
            d[f'win_{o}'] = wins / n if n else None
            if base:
                cnt = collections.Counter(better(qs[k][c], qs[base][c], o) for qs in by_q.values()
                                          if k in qs and base in qs and qs[k][c] is not None
                                          and qs[base][c] is not None)
                d[f'better_{o}'], d[f'equal_{o}'], d[f'worse_{o}'] = cnt[-1], cnt[0], cnt[1]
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


def family(tag):
    """a grid tag without its K prefix (8ep -> ep); other tags as they are"""
    return re.sub(r'^\d+', '', tag) if tag in m1m3.GRID.split(',') else tag


def gmean0(xs, eps):
    """geometric mean of x + eps, minus eps (penalties and counts can be 0)"""
    xs = [x for x in xs if x is not None]
    return math.exp(sum(math.log(x + eps) for x in xs) / len(xs)) - eps if xs else None


def by_template(rows):
    """per template and configuration family (ec = ec, 4ec, 8ec): each K's mean of its own main objective's
    score of the --top path (on the query's common scale; objective 6 as ProbNoPenalty), and over all
    queries the gmean and the total (pnp: the mean, and the share of all the scenarios without a penalty).
    Returns (long rows, markdown table: a cell per family = the K values / joined, and K max vs K min)"""
    fam = collections.defaultdict(dict)       # (mode, family) -> {K: member}
    for r in rows:
        if r['objective'] != '' and r['K'] != '':
            fam[(r['mode'], family(r['tag']))][int(r['K'])] = r['member']
    fams = sorted(fam, key=lambda f: (f[0], tag_order(min(fam[f].items())[1].split('.', 1)[1])))
    vals = collections.defaultdict(dict)      # member -> {query: (value of its main objective, N, template)}
    for r in rows:
        if r['objective'] != '':
            v = r.get(col('pnp') if r['objective'] == 6 else col(str(r['objective'])))
            if v is not None:
                vals[r['member']][r['query']] = (v, r['N'] or 0, r['template'])
    temps = sorted({r['template'] for r in rows}, key=lambda t: int(t.split('-')[0]))
    modes = {f[0] for f in fams}
    label = {f: (f[1] if len(modes) == 1 else f'{f[0]}.{f[1]}') for f in fams}
    long, table = [], []

    def cellfmt(x, o):
        if x is None:
            return '-'
        if o == 6:      # ProbNoPenalty
            return f'{100 * x:.1f}%'
        a = abs(x)
        return f'{x / 1e6:.1f}M' if a >= 1e6 else f'{x / 1e3:.1f}k' if a >= 1e3 else f'{x:.0f}'

    for t in temps + ['gmean', 'total']:
        line = dict(template=t.split('-')[0] if '-' in t else t)
        for f in fams:
            ks = sorted(fam[f])
            o = None
            xs = []
            # the queries every K of the family has a value for (none: the plan is not made from the top
            # join's saved complete / partial path, top_used null), so that the K values compare
            common = set.intersection(*(set(q for q, (_, _, tt) in vals[fam[f][K]].items()
                                            if t not in temps or tt == t) for K in ks))
            for K in ks:
                m = fam[f][K]
                o = m1m3.CONFIGS[m.split('.', 1)[1]][0]
                vn = [vals[m][q][:2] for q in sorted(common)]
                v = [x for x, _ in vn]
                if not v:
                    x = None
                elif o == 6:            # pooled over the scenarios in total (= the mean when N is the same)
                    w = sum(n for _, n in vn)
                    x = sum(x * n for x, n in vn) / w if t == 'total' and w else statistics.mean(v)
                else:
                    x = statistics.mean(v) if '-' in t else gmean0(v, 1.0 if o in (0, 1) else 0.0) \
                        if t == 'gmean' else sum(v)
                xs.append(x)
                long.append(dict(template=line['template'], family=label[f], member=m, objective=o, K=K,
                                 n=len(v), dropped=sum(1 for q, w in vals[m].items()
                                                       if q not in common and (t not in temps or w[2] == t)),
                                 value=x))
            line[label[f]] = '/'.join(cellfmt(x, o) for x in xs)
            a, b = xs[0], xs[-1]
            line[f'{label[f]} Δ'] = '' if len(xs) < 2 or a is None or b is None else \
                f'{(b - a) * 100:+.1f}pp' if o == 6 else \
                f'{(b / a - 1) * 100:+.1f}%' if a else ('0' if b == 0 else 'n/a')
        table.append(line)
    # the paper's Table 1 metric: per K, the mean over the templates of the % improvement of the template's
    # mean score over the smallest K's (+ = better)
    prow, _, _ = paper_improvement(long)
    line = dict(template='paper avg improvement')
    for f in fams:
        rs = {r['K']: r['avg_improvement_pct'] for r in prow if r['family'] == label[f]}
        ks = sorted(fam[f])
        fmt = lambda x: '-' if x is None else f'{x:+.1f}%'  # noqa: E731
        line[label[f]] = '/'.join(['base'] + [fmt(rs.get(k)) for k in ks[1:]]) if len(ks) > 1 else ''
        line[f'{label[f]} Δ'] = fmt(rs.get(ks[-1])) if len(ks) > 1 else ''
    table.append(line)
    cols = list(table[0])
    ks_of = {label[f]: '/'.join(str(k) for k in sorted(fam[f])) for f in fams}
    head = ' | '.join(f'{c} (K {ks_of[c]})' if c in ks_of else c for c in cols)
    md = [f'| {head} |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(str(r[c]) for c in cols) + ' |'
                                                      for r in table]
    return long, md


def paper_improvement(long):
    """the paper's Table 1 metric (RobDP, Section 6.1.1): per configuration family, each K's score is
    compared with the smallest K's (the no-diversification baseline): per template the mean score over
    its queries (by_template's), the percentage improvement of that mean (lower is better; ProbNoPenalty:
    higher), then the arithmetic mean of the improvements over the templates.  A baseline mean of 0
    that stays 0 counts as 0%; one that becomes non-0 has no percentage and is left out (skipped); a
    mean that becomes 0 is a 100% improvement.  No = the baseline's mean over all
    the queries.  Returns (rows: one per family and K > smallest, per-template rows, markdown lines)"""
    by = collections.defaultdict(dict)        # (family, K) -> {template: (value, n, objective)}
    for x in long:
        if x['template'].isdigit():
            by[(x['family'], x['K'])][x['template']] = (x['value'], x['n'], x['objective'])
    fams = list(dict.fromkeys(f for f, _ in by))
    rows, per = [], []
    for f in fams:
        ks = sorted(k for g, k in by if g == f)
        base = by[(f, ks[0])]
        o = next(iter(base.values()))[2]
        pts = [(v, n) for v, n, _ in base.values() if v is not None]
        no = sum(v * n for v, n in pts) / sum(n for _, n in pts) if pts else None
        for k in ks[1:]:
            imp, skipped = {}, 0
            for t, (vb, _, _) in base.items():
                vk = by[(f, k)].get(t, (None,))[0]
                if vb is None or vk is None or (vb == 0 and vk != 0):
                    skipped += 1        # no value, or from 0 to non-0: no percentage
                    continue
                imp[t] = 0.0 if vb == 0 else 100.0 * ((vk - vb) if o == 6 else (vb - vk)) / vb
            per += [dict(family=f, K=k, template=t, base=base[t][0], value=by[(f, k)][t][0], improvement_pct=v)
                    for t, v in imp.items()]
            rows.append(dict(family=f, objective=o, K_base=ks[0], K=k, no=no, templates=len(imp), skipped=skipped,
                             avg_improvement_pct=statistics.mean(imp.values()) if imp else None,
                             improved=sum(v > 0 for v in imp.values()), worse=sum(v < 0 for v in imp.values())))
    kk = sorted({r['K'] for r in rows})
    md = ['| family | objective | No (K %s, mean over queries) | ' % '/'.join(sorted({str(r['K_base']) for r in rows})) +
          ' | '.join(f'K={k}' for k in kk) + ' | templates (improved / worse / skipped) |',
          '|' + '---|' * (len(kk) + 4)]
    for f in fams:
        rs = {r['K']: r for r in rows if r['family'] == f}
        if not rs:
            continue
        r0 = next(iter(rs.values()))
        no = '-' if r0['no'] is None else f"{100 * r0['no']:.1f}%" if r0['objective'] == 6 else f"{r0['no']:,.0f}"
        cells = ['-' if k not in rs or rs[k]['avg_improvement_pct'] is None else f"{rs[k]['avg_improvement_pct']:+.1f}%"
                 for k in kk]
        last = rs[max(rs)]
        md.append(f"| {f} | {r0['objective']} | {no} | " + ' | '.join(cells) +
                  f" | {last['templates']} ({last['improved']} / {last['worse']} / {last['skipped']}) |")
    return rows, per, md


def exec_common(rows):
    """the queries every member of the report has an exec time for (step 3), as plan_run.py --report"""
    members = {r['member'] for r in rows}
    have = collections.defaultdict(set)
    for r in rows:
        if r['exec_ms'] is not None and r['exec_ms'] > 0:
            have[r['query']].add(r['member'])
    return {q for q, ms in have.items() if ms == members}


def exec_table(rows, base, total):
    """per template (and gmean, total), per configuration family, each K's speedup over --exec_base: the
    gmean over the queries of base / member (total: sum of base / sum of member), of exec_ms, or of
    plan_ms + exec_ms ('total').  Returns (wide rows, markdown lines)"""
    fam = collections.defaultdict(dict)
    for r in rows:
        if r['objective'] != '' and r['K'] != '':
            fam[(r['mode'], family(r['tag']))][int(r['K'])] = r['member']
    fams = sorted(fam, key=lambda f: (f[0], tag_order(min(fam[f].items())[1].split('.', 1)[1])))
    modes = {f[0] for f in fams}
    label = {f: (f[1] if len(modes) == 1 else f'{f[0]}.{f[1]}') for f in fams}
    t_of = lambda r: r['exec_ms'] + (r['plan_ms'] or 0.0) if total else r['exec_ms']  # noqa: E731
    by = collections.defaultdict(dict)        # member -> {query: (time, template)}
    for r in rows:
        by[r['member']][r['query']] = (t_of(r), r['template'])
    temps = sorted({r['template'] for r in rows}, key=lambda t: int(t.split('-')[0]))
    wide, md = [], []
    for t in temps + ['gmean', 'total']:
        qs = [q for q, (_, tt) in by[base].items() if t in ('gmean', 'total') or tt == t]
        b = [by[base][q][0] for q in qs]
        w = dict(template=t.split('-')[0] if '-' in t else t, n=len(qs),
                 base_ms=sum(b) if t == 'total' else gmean(b))
        cells = []
        for f in fams:
            xs = []
            for K in sorted(fam[f]):
                m = [by[fam[f][K]][q][0] for q in qs]
                x = sum(b) / sum(m) if t == 'total' else gmean([u / v for u, v in zip(b, m)])
                xs.append(x)
                w[f'{label[f]}_K{K}'] = x
            cells.append('/'.join(f'{x:.2f}' for x in xs))
        wide.append(w)
        bt = f"{w['base_ms'] / 1e3:.0f}s" if t == 'total' else f"{w['base_ms']:.0f}ms"
        md.append(f"| {w['template']} | {w['n']} | {bt} | " + ' | '.join(cells) + ' |')
    head = ['template', 'n', base] + [f"{label[f]} (K {'/'.join(str(k) for k in sorted(fam[f]))})" for f in fams]
    return wide, ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + md


def wide_of(long):
    """by_template's long rows as one row per template, a column per (family, K)"""
    out = collections.OrderedDict()
    for x in long:
        w = out.setdefault(x['template'], collections.OrderedDict(template=x['template'], n=x['n']))
        w['n'] = max(w['n'], x['n'])
        w[f"{x['family']}_K{x['K']}"] = x['value']
    return list(out.values())


def write_tables(out, rows, base, top):
    """table 1 / 2: exec and planning + exec speedups over base, table 3: the score (by_template), all
    over the queries every member has an exec time for (table 3 alone, over every query, without step 3
    results): table1_exec_speedup.csv, table2_plan_exec_speedup.csv, table3_score.csv,
    tables_by_template.md.  Returns the number of those queries (0: no step 3 results)"""
    common = exec_common(rows) if any(r['member'] == base for r in rows) else set()
    doc = []
    if common:
        rc = [r for r in rows if r['query'] in common]
        for i, total, title in ((1, False, 'exec time'), (2, True, 'planning + exec time')):
            wide, md = exec_table(rc, base, total)
            write_csv(f"{out}/table{i}_{'plan_exec' if total else 'exec'}_speedup.csv", wide)
            doc += [f'### Table {i}: speedup over {base}, {title} (cell: the K values; > 1: faster than {base})',
                    ''] + md + ['']
    else:
        rc = rows
    long, md = by_template(rc)
    write_csv(f'{out}/table3_score.csv', wide_of(long))
    doc += [f'### Table 3: score of the --top {top} path by each configuration\'s own main objective (cell: the '
            'K values; lower is better, but ProbNoPenalty)', ''] + md + ['']
    doc += [f'Over {len(common)} queries: those every configuration has an exec time for (step 3).' if common else
            'No step 3 results for every configuration: table 3 alone, over every query.',
            (f'Tables 1-2: per template and gmean, the geometric mean over the queries of {base} / configuration; '
            f'total: the sum of {base} / the sum of the configuration; the {base} column: its gmean (ms), its sum '
            '(s) in total; planning time = plan_ms (with the envelope rounds\' time).  ' if common else '') +
            'Table 3: per template the '
            'mean; gmean (penalties: of x + 1, minus 1; ProbNoPenalty: the mean); total the sum (ProbNoPenalty: '
            'the share of all the scenarios).  CSV: one column per configuration family and K (e.g. ec_K1, '
            'ec_K4, ec_K8); base_ms: the gmean, or the sum in total, in ms.']
    with open(f'{out}/tables_by_template.md', 'w') as f:
        f.write('\n'.join(doc) + '\n')
    return len(common)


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
    ap.add_argument('--base', default='m5.ec', help='member the others are compared with (better/equal/worse)')
    ap.add_argument('--exec_base', default='m0.pg', help='member the exec speedups (tables 1-2) are over')
    ap.add_argument('--templates', default='', help='e.g. 1,2,3 (default: all)')
    ap.add_argument('--out', help='default EXP/report')
    ap.add_argument('--no_rebuild', action='store_true', help='use EXP/library.json as it is')
    ap.add_argument('--top', choices=('complete', 'used'), default='complete',
                    help='the top-join path compared: the best complete one at the end of the join search '
                         '(default), or the one the plan is made from')
    args = ap.parse_args()
    global TOP
    TOP = args.top[0]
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
        print(f'--base {args.base} is not in the report: no better/equal/worse columns')
    summary = summarize(rows, base)
    os.makedirs(out, exist_ok=True)
    write_csv(f'{out}/scores.csv', rows)
    write_csv(f'{out}/summary.csv', summary)
    long, md = by_template(rows)
    write_csv(f'{out}/by_template.csv', long)
    with open(f'{out}/by_template.md', 'w') as f:
        f.write('\n'.join(md) + '\n')
    nq = len({r['query'] for r in rows})
    print(f'{len(rows)} (query, member) rows, {nq} queries; step 3 results for '
          f'{sum(r["exec_ms"] is not None for r in rows)} of them')
    prow, pper, pmd = paper_improvement(long)
    write_csv(f'{out}/paper_improvement.csv', prow)
    write_csv(f'{out}/paper_improvement_by_template.csv', pper)
    with open(f'{out}/paper_improvement.md', 'w') as f:
        f.write('Average improvement of each K over the smallest K (the paper\'s Table 1: per template the mean '
                'score over its queries, the % improvement of that mean, then the arithmetic mean over the '
                'templates; + = better, ProbNoPenalty: higher is better).  Templates (...) for the largest K.\n\n' +
                '\n'.join(pmd) + '\n')
    print(f'wrote {out}/scores.csv, summary.csv, by_template.csv, by_template.md, paper_improvement.md / .csv')
    nc = write_tables(out, rows, args.exec_base, args.top)
    print(f'wrote {out}/tables_by_template.md, ' + ('table1_exec_speedup.csv, table2_plan_exec_speedup.csv, '
          f'table3_score.csv: over the {nc} queries every member has an exec time for' if nc else
          f'table3_score.csv (no exec times of {args.exec_base} and every member: no tables 1-2)') + '\n')
    print('\n'.join(md[:2] + md[-2:]))
    print(f'(--top {args.top}) by_template: per template the mean of each configuration\'s own main objective '
          '(objective 6: '
          'ProbNoPenalty, the higher the better; the others: the lower the better), a cell per family = its K '
          'values; gmean (of x+1 for penalties) and total over all queries)\n')
    hdr = f"{'member':10s} {'n':>5s} {'plans':>5s} {'plan_ms':>8s}" + ''.join(
        f" {('mean ' + ONAME[o])[:13]:>13s}" for o in SUMMARY_OBJS) + ''.join(
        f" {'win ' + o:>6s}" for o in SUMMARY_OBJS)
    print(hdr)
    for d in summary:
        print(f"{d['member']:10s} {d['queries']:5d} {d['distinct_plans']:5d} {d['median_plan_ms']:8.1f}"
              + ''.join(f" {fmt(d[f'mean_{o}']) if d[f'mean_{o}'] is not None else '-':>13}" for o in SUMMARY_OBJS)
              + ''.join(f" {'%.0f%%' % (100 * d[f'win_{o}']) if d[f'win_{o}'] is not None else '-':>6s}"
                        for o in SUMMARY_OBJS))
    print(f'\nmean / win: the --top {args.top} top-join path\'s score, by each objective, on one scale per '
          'query (win: the best among the members); "-": the member has no such value (ec / wc '
          'do not load the envelope, so no penalty objectives).')


if __name__ == '__main__':
    main()
