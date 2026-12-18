"""The RobDP paper's Table 1 for the m6 / m7 paper grid (m1m3.PAPER / PAPER_ALL), from score_report.py's scores.csv.

    python3 paper_table.py --exp EXP [--mode m6|m7] [--scores CSV] [--out DIR] [--top complete|used] [--per N]

Rows: main objective <m> x switch (robust_keep_features on / off).  Columns: the diversification <d>.
A cell = the paper's metric (Section 6.1.1): per template the mean over its queries of the <m> score of
<m>_8<d> and of the no-diversification baseline, the % improvement of that mean (+ = better), then the
arithmetic mean over the templates (as score_report.paper_improvement).

Members: <mode>.<m>_8<d>[_off].  Baselines (no diversification):
  off: <mode>.<m>_off (same run, single-threaded planning)
  on:  --mode m6: m5.ec / m5.ep / m5.rc (exp-m5) and m6.eps / m6.qp; --mode m7: m7.<m> (--configs paper_all:
       m7's ties are not m5's)

Score: the member's own main objective (score_complete, --top complete: the best complete path at the
top of the join search, against C*; --top used: the path the plan is made from), on one scale per query
(the members of one <m> share C*).  rc (objective 6: the scenarios with a penalty) as ProbNoPenalty =
1 - count / N, the higher the better.  The other objectives: the lower the better.

Queries: those every member of the table has a score for (m6 --per 50: the first 50 per template; the
m5 baselines are restricted to them).

Writes into --out (default: the scores' directory):
  paper_table.md          tables 1-4 (score; planning time; on vs off; exec)
  paper_table.csv         one line per (main, switch, diversification): improvement, templates, plan time,
                          same plan as off, exec
  paper_table_by_template.csv   the per-template means and improvements
"""
import argparse
import collections
import csv
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m1m3  # noqa: E402

MAIN = list(m1m3.PAPER_MAIN)
DV = list(m1m3.PAPER_DV)
MODE = 'm6'
ON_BASE, OFF_BASE = {}, {}
STOCK = 'm0.pg'


def set_mode(mode):
    """the members' mode (m6: on baselines ec / ep / rc from m5, as exp-m6-paper; m7 or later: its own)"""
    global MODE
    MODE = mode
    ON_BASE.clear()
    OFF_BASE.clear()
    ON_BASE.update({m: (f'm5.{m}' if mode == 'm6' and m not in ('eps', 'qp') else f'{mode}.{m}') for m in MAIN})
    OFF_BASE.update({m: f'{mode}.{m}_off' for m in MAIN})


set_mode('m6')


def member(m, d, sw):
    """the member of <m> x <d> x switch; d None = the baseline"""
    if d is None:
        return ON_BASE[m] if sw == 'on' else OFF_BASE[m]
    return f'{MODE}.{m}_8{d}' + ('' if sw == 'on' else '_off')


def num(x):
    if x in (None, ''):
        return None
    v = float(x)
    return None if math.isnan(v) else v


def load(path, want, top):
    """{member: {query: dict(template, plan_id, plan_ms, score, exec_ms)}} for the wanted members"""
    sc = 'score_complete' if top == 'complete' else 'score_used'
    out = collections.defaultdict(dict)
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            k = r['member']
            if k not in want:
                continue
            s, n = num(r[sc]), num(r['N'])
            if s is not None and r['tag'].split('_')[0] == 'rc':     # objective 6 -> ProbNoPenalty
                s = 1.0 - s / n if n else None
            out[k][r['query']] = dict(template=r['template'], plan_id=r['plan_id'], plan_ms=num(r['plan_ms']),
                                      score=s, exec_ms=num(r['exec_ms']),
                                      timeout=r.get('timeout') == 'True')
    return out


def first_per(data, per):
    """keep per template only its first `per` queries by number (as plan_collect.py --per)"""
    if not per:
        return data
    names = set().union(*(set(v) for v in data.values()))
    tmpl = {}
    for v in data.values():
        for q, x in v.items():
            tmpl.setdefault(q, x['template'])
    by = collections.defaultdict(list)
    for q in names:
        by[tmpl[q]].append(q)
    keep = {q for qs in by.values() for q in sorted(qs, key=lambda n: int(re.findall(r'\d+$', n)[0]))[:per]}
    return {k: {q: x for q, x in v.items() if q in keep} for k, v in data.items()}


def improvement(vb, vk, higher):
    """% improvement of vk over vb (None: no percentage, from 0 to non-0)"""
    if vb == 0:
        return 0.0 if vk == 0 else None
    return 100.0 * ((vk - vb) if higher else (vb - vk)) / vb


def gmean(xs):
    return math.exp(statistics.mean(math.log(x) for x in xs)) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', help='experiment directory (scores: EXP/report/scores.csv)')
    ap.add_argument('--scores', help="score_report.py's scores.csv")
    ap.add_argument('--out', help='default: the directory of the scores')
    ap.add_argument('--top', choices=('complete', 'used'), default='complete')
    ap.add_argument('--per', type=int, default=50, help='the first PER queries per template (0: all)')
    ap.add_argument('--mode', default='m6', help="the members' planner: m6 (exp-m6-paper) or m7 (exp-m7-paper)")
    args = ap.parse_args()
    set_mode(args.mode)
    if not args.scores and not args.exp:
        sys.exit('give --exp or --scores')
    path = os.path.expanduser(args.scores or f'{args.exp}/report/scores.csv')
    out = os.path.expanduser(args.out or os.path.dirname(os.path.abspath(path)))
    cells = [(m, sw, d) for m in MAIN for sw in ('on', 'off') for d in [None] + DV]
    want = {member(m, d, sw) for m, sw, d in cells}
    data = first_per(load(path, want | {STOCK}, args.top), args.per)
    stock = data.pop(STOCK, None)      # m0.pg (stock PostgreSQL), when the scores have it: exec only
    missing = sorted(want - set(data))
    if missing:
        sys.exit(f'members missing from {path}: {", ".join(missing)}')

    # the queries every member has a score for
    qs = set.intersection(*(set(q for q, x in v.items() if x['score'] is not None) for v in data.values()))
    m6q = set.union(*(set(v) for k, v in data.items() if k.startswith(f'{MODE}.')))
    print(f'{len(qs)} queries with a score for all {len(want)} members ({len(m6q)} {MODE} queries; '
          f'{len(m6q - qs)} of them left out)')
    if not qs:
        sys.exit('no common query')
    temps = sorted({data[OFF_BASE[MAIN[0]]][q]['template'] for q in qs}, key=lambda t: int(t.split('-')[0]))
    by_t = {t: sorted(q for q in qs if data[OFF_BASE[MAIN[0]]][q]['template'] == t) for t in temps}

    def tmean(k, t, field='score'):
        return statistics.mean(data[k][q][field] for q in by_t[t])

    def overall(k, m, agg):
        """over all the queries: gmean (penalty objectives: of x + 1, minus 1; rc / ProbNoPenalty: the
        mean) or total (the sum; rc: the mean = the share of all the scenarios, N being the same)"""
        v = [data[k][q]['score'] for q in qs]
        if m == 'rc':
            return statistics.mean(v)
        if agg == 'total':
            return sum(v)
        e = 0.0 if m == 'ec' else 1.0
        return math.exp(statistics.mean(math.log(x + e) for x in v)) - e

    rows, per, r_agg = [], [], {}
    for m, sw, d in cells:
        if d is None:
            continue
        k, b, off = member(m, d, sw), member(m, None, sw), member(m, None, 'off')
        hi = m == 'rc'
        imp, skipped = {}, 0
        for t in temps:
            vb, vk = tmean(b, t), tmean(k, t)
            v = improvement(vb, vk, hi)
            per.append(dict(main=m, switch=sw, div=d, member=k, base=b, template=t, queries=len(by_t[t]),
                            base_mean=vb, mean=vk, improvement_pct=v))
            if v is None:
                skipped += 1
            else:
                imp[t] = v
        for agg in ('gmean', 'total'):
            vb, vk = overall(b, m, agg), overall(k, m, agg)
            r_agg[agg] = (vb, vk, improvement(vb, vk, hi))
        pk = statistics.mean(data[k][q]['plan_ms'] for q in qs)
        poff = statistics.mean(data[off][q]['plan_ms'] for q in qs)
        r = dict(main=m, switch=sw, div=d, member=k, base=b,
                 avg_improvement_pct=statistics.mean(imp.values()) if imp else None,
                 templates=len(imp), improved=sum(v > 0 for v in imp.values()),
                 worse=sum(v < 0 for v in imp.values()), skipped=skipped,
                 base_gmean=r_agg['gmean'][0], gmean=r_agg['gmean'][1], gmean_improvement_pct=r_agg['gmean'][2],
                 base_total=r_agg['total'][0], total=r_agg['total'][1], total_improvement_pct=r_agg['total'][2],
                 mean_plan_ms=pk, plan_ms_vs_off_base=pk / poff if poff else None)
        if sw == 'on':
            ko = member(m, d, 'off')
            r['same_plan_as_off'] = sum(data[k][q]['plan_id'] == data[ko][q]['plan_id'] for q in qs) / len(qs)
            vs = [improvement(tmean(ko, t), tmean(k, t), hi) for t in temps]
            vs = [v for v in vs if v is not None]
            r['on_vs_off_pct'] = statistics.mean(vs) if vs else None
        ex = [q for q in qs if data[k][q]['exec_ms'] and data[b][q]['exec_ms']]
        r['exec_queries'] = len(ex)
        r['exec_speedup_vs_base'] = gmean([data[b][q]['exec_ms'] / data[k][q]['exec_ms'] for q in ex]) \
            if len(ex) == len(qs) else None
        rows.append(r)

    def cell(m, sw, d, field, f):
        r = next(x for x in rows if (x['main'], x['switch'], x['div']) == (m, sw, d))
        return '-' if r.get(field) is None else f(r[field])

    def no(m, sw):
        b = member(m, None, sw)
        v = statistics.mean(data[b][q]['score'] for q in qs)
        return f'{100 * v:.1f}%' if m == 'rc' else f'{v:,.0f}'

    hdr = '| main | switch | baseline | No | ' + ' | '.join(DV) + ' |'
    sep = '|' + '---|' * (len(DV) + 4)
    md = [f'# Paper Table 1, {MODE} grid ({len(qs)} queries, {len(temps)} templates, --top {args.top})', '',
          '## 1. Score: average % improvement over no diversification (+ = better)', '',
          'Per template the mean of the main objective\'s score, % improvement of K = 8 over the baseline, '
          'mean over templates.  No = the baseline\'s mean over all the queries (rc: ProbNoPenalty).', '',
          hdr, sep]
    for m in MAIN:
        for sw in ('on', 'off'):
            md.append(f'| {m} | {sw} | {member(m, None, sw)} | {no(m, sw)} | ' + ' | '.join(
                cell(m, sw, d, 'avg_improvement_pct', lambda v: f'{v:+.1f}%') for d in DV) + ' |')
    md += ['', f'## 2. Planning time: mean plan_ms over the queries, / the off baseline ({MODE}.<m>_off, same run)', '',
           '| main | switch | off baseline ms | ' + ' | '.join(DV) + ' |', '|' + '---|' * (len(DV) + 3)]
    for m in MAIN:
        poff = statistics.mean(data[OFF_BASE[m]][q]['plan_ms'] for q in qs)
        pon = statistics.mean(data[ON_BASE[m]][q]['plan_ms'] for q in qs)
        for sw in ('on', 'off'):
            md.append(f'| {m} | {sw} | {poff:.1f} | ' + ' | '.join(
                cell(m, sw, d, 'plan_ms_vs_off_base', lambda v: f'{v:.2f}x') for d in DV) + ' |')
        md.append(f'| {m} | on base | {ON_BASE[m]}: {pon:.1f} ms ({pon / poff:.2f}x) |' + ' |' * len(DV))
    md += ['', '(m5.ec / ep / rc were planned in exp-m5, not in this run: their times are not comparable '
           'one to one.)' if MODE == 'm6' else '', '',
           '## 3. Switch on vs off, K = 8: same final plan (share of queries) / on\'s % improvement over off', '',
           '| main | ' + ' | '.join(DV) + ' |', '|' + '---|' * (len(DV) + 1)]
    for m in MAIN:
        md.append(f'| {m} | ' + ' | '.join(
            f"{cell(m, 'on', d, 'same_plan_as_off', lambda v: f'{100 * v:.0f}%')} / "
            f"{cell(m, 'on', d, 'on_vs_off_pct', lambda v: f'{v:+.1f}%')}" for d in DV) + ' |')
    md += ['', '## 4. Exec: gmean speedup over the baseline (baseline ms / member ms)', '',
           hdr.replace('| No |', '| exec queries |'), sep]
    for m in MAIN:
        for sw in ('on', 'off'):
            nex = min(r['exec_queries'] for r in rows if (r['main'], r['switch']) == (m, sw))
            md.append(f'| {m} | {sw} | {member(m, None, sw)} | {nex}/{len(qs)} | ' + ' | '.join(
                cell(m, sw, d, 'exec_speedup_vs_base', lambda v: f'{v:.3f}x') for d in DV) + ' |')
    md += ['', '(exec: "-" until every plan of the cell has a time in runs/results.jsonl: plan_run.py.)']

    os.makedirs(out, exist_ok=True)
    with open(f'{out}/paper_table.md', 'w') as f:
        f.write('\n'.join(md) + '\n')
    for name, rs in (('paper_table.csv', rows), ('paper_table_by_template.csv', per)):
        with open(f'{out}/{name}', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(c for r in rs for c in r)))
            w.writeheader()
            w.writerows(rs)
    # pivot: a row per (metric, diversification, switch), a column per main objective
    pivot = []
    for metric, field, bfield in (('avg_template_pct', 'avg_improvement_pct', None),
                                  ('gmean_pct', 'gmean_improvement_pct', 'base_gmean'),
                                  ('total_pct', 'total_improvement_pct', 'base_total')):
        for sw in ('on', 'off'):
            line = dict(metric=metric, div='(none) baseline value', switch=sw)
            for m in MAIN:
                b = member(m, None, sw)
                if bfield is None:
                    v = statistics.mean(statistics.mean(data[b][q]['score'] for q in by_t[t]) for t in temps)
                else:
                    v = next(x[bfield] for x in rows if (x['main'], x['switch']) == (m, sw))
                line[m] = f'{v:.6g}'
            pivot.append(line)
        for d in DV:
            for sw in ('on', 'off'):
                line = dict(metric=metric, div=d, switch=sw)
                for m in MAIN:
                    v = next(x[field] for x in rows if (x['main'], x['switch'], x['div']) == (m, sw, d))
                    line[m] = '' if v is None else f'{v:+.2f}'
                pivot.append(line)
    with open(f'{out}/paper_table_pivot.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['metric', 'div', 'switch'] + MAIN)
        w.writeheader()
        w.writerows(pivot)
    exec_pivot(data, stock, qs, out)
    print('\n'.join(md))
    print(f'\nwrote {out}/paper_table_pivot.csv (a row per metric x diversification x switch, a column per '
          'main objective: % improvement over no diversification, + = better; baseline rows: the value)')
    print(f'\nwrote {out}/paper_table.md, paper_table.csv, paper_table_by_template.csv')


def exec_pivot(data, stock, qs, out):
    """paper_table_exec_pivot.csv: as paper_table_pivot.csv, of the time, over the queries every member
    (and m0.pg, when there) has an exec time for: per time (exec = exec_ms; plan_exec = plan_ms + exec_ms)
    avg_template_pct (per template the mean time, % less than the baseline's, mean over the templates),
    gmean_speedup (gmean over the queries of baseline / member), total_speedup (sum baseline / sum member),
    and, when the scores have m0.pg, the same two over m0.pg (vs_m0); baseline rows: the baseline's value
    (avg template: the mean of the template means, ms; gmean: ms; total: s)"""
    members = dict(data)
    if stock:
        members[STOCK] = stock
    common = sorted(q for q in qs if all((v.get(q) or {}).get('exec_ms') for v in members.values()))
    print(f'exec: {len(common)} of {len(qs)} queries have an exec time for all {len(members)} members'
          + ('' if stock else f' ({STOCK} not in the scores: no vs_m0 rows)'))
    if not common:
        return
    tpl = collections.defaultdict(list)
    for q in common:
        tpl[data[OFF_BASE[MAIN[0]]][q]['template']].append(q)

    def t_of(k, q, kind):
        x = members[k][q]
        return x['exec_ms'] + (x['plan_ms'] or 0.0) if kind == 'plan_exec' else x['exec_ms']

    def stats(k, kind):
        v = {q: t_of(k, q, kind) for q in common}
        return v, {t: statistics.mean(v[q] for q in qs_) for t, qs_ in tpl.items()}

    pivot = []
    for kind in ('exec', 'plan_exec'):
        st = {k: stats(k, kind) for k in members}
        metrics = [('avg_template_pct', None), ('gmean_speedup', None), ('total_speedup', None)]
        if stock:
            metrics += [('gmean_speedup_vs_m0', STOCK), ('total_speedup_vs_m0', STOCK)]
        for metric, ref in metrics:
            for d in [None] + DV:
                for sw in ('on', 'off'):
                    line = dict(time=kind, metric=metric, div='(none) baseline' if d is None else d, switch=sw,
                                queries=len(common))
                    for m in MAIN:
                        k, b = member(m, d, sw), ref or member(m, None, sw)
                        (vk, tk), (vb, tb) = st[k], st[b]
                        if d is None and ref is None:     # the baseline's own value
                            x = statistics.mean(tb.values()) if metric == 'avg_template_pct' else \
                                gmean(list(vb.values())) if metric == 'gmean_speedup' else sum(vb.values()) / 1e3
                            line[m] = f'{x:.6g}'
                            continue
                        if metric == 'avg_template_pct':
                            x = statistics.mean(100.0 * (tb[t] - tk[t]) / tb[t] for t in tpl)
                            line[m] = f'{x:+.2f}'
                        elif metric.startswith('gmean'):
                            line[m] = f'{gmean([vb[q] / vk[q] for q in common]):.4f}'
                        else:
                            line[m] = f'{sum(vb.values()) / sum(vk.values()):.4f}'
                    pivot.append(line)
    tos = {k: sum(1 for q in common if v[q].get('timeout')) for k, v in members.items()}
    with open(f'{out}/paper_table_exec_pivot.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['time', 'metric', 'div', 'switch', 'queries'] + MAIN)
        w.writeheader()
        w.writerows(pivot)
    print(f'wrote {out}/paper_table_exec_pivot.csv; timeouts among those queries: '
          + (', '.join(f'{k} {n}' for k, n in sorted(tos.items()) if n) or 'none'))


if __name__ == '__main__':
    main()
