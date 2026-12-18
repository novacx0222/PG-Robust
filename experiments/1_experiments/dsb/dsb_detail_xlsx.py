"""Per-query and summary workbook of a DSB plan_collect.py experiment (m0 + m7): the companion of dsb_xlsx.py
(which has the per-template sheets in the paper-workbook layout).  Needs openpyxl.

    python3 dsb_detail_xlsx.py --exp EXP --out OUT.xlsx [--mode m7] [--configs ec,ep,ec_8ec,ep_8ep] [--per N]

Reads as dsb_m7_report.py: EXP/plans/m0/hints.jsonl (PG), EXP/plans/<mode>/hints.jsonl (the members),
EXP/exec_native.jsonl (dsb_m7_exec.py: warm, median of the repeats).  Queries: those where PG and every
member have an exec time (and the first --per of each template).

Sheets
  summary     per member over all the queries: mean / geometric-mean / p50 / p95 / p99 / max exec_ms, total,
              geometric mean of PG / X, queries >= 1.2x faster / slower than PG (and by > 10 ms), >= 2x slower,
              the largest slowdown and its query, planning time, plans equal to PG's, shape_ok failures
  per_query   every query: per member exec_ms, plan_ms, score_complete (the top join's best complete path
              against C*), PG / X (> 1 = faster than PG); filterable
  notes       this text
"""
import argparse
import json
import math
import os
import statistics as st
import sys

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter as col

HEAD = dict(font=Font(bold=True), fill=PatternFill('solid', fgColor='DDEBF7'))
LABEL = {'pg': 'PG', 'op': 'OP'}


def label(tag):
    if tag in LABEL:
        return LABEL[tag]
    m, _, d = tag.partition('_8')
    return m.upper() + (f'+8{d.upper()}' if d else '')


def load_hints(exp, mode):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plan_hints  # noqa: E402
    out = {}
    for line in open(f'{exp}/plans/{mode}/hints.jsonl'):
        if line.strip():
            r = plan_hints.unpack_row(json.loads(line))
            out[r['query']] = r          # the last line of a query wins
    return out


def gmean(xs, e=0.0):
    return math.exp(st.mean(math.log(x + e) for x in xs)) - e


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def head(ws, r, c, v):
    cell = ws.cell(r, c, v)
    cell.font, cell.fill = HEAD['font'], HEAD['fill']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='m7')
    ap.add_argument('--configs', default='ec,ep,ec_8ec,ep_8ep')
    ap.add_argument('--per', type=int, default=0, help='only the first N queries of each template (0: all)')
    ap.add_argument('--exec', help='the dsb_m7_exec.py results (default EXP/exec_native.jsonl, '
                    'm7b: EXP/exec_native.<mode>.jsonl)')
    args = ap.parse_args()
    exp = os.path.expanduser(args.exp)
    cfgs = args.configs.split(',')
    m0, mm = load_hints(exp, 'm0'), load_hints(exp, args.mode)
    ef = args.exec or (f'{exp}/exec_native.jsonl' if args.mode == 'm7' else f'{exp}/exec_native.{args.mode}.jsonl')
    native = {}
    for line in open(ef):
        if line.strip():
            r = json.loads(line)
            native[r['query']] = r
    tags = ['pg'] + cfgs
    src = {'pg': m0, **{c: mm for c in cfgs}}

    def rec(tag, q):
        x = src[tag].get(q, {}).get(tag)
        return x if isinstance(x, dict) and 'error' not in x else None

    def ex(tag, q):
        y = native.get(q, {}).get(tag)
        return y.get('exec_ms') if isinstance(y, dict) else None

    def plan_ms(tag, q):
        x = rec(tag, q)
        return x.get('plan_ms') if x else None

    def score(tag, q):
        x = rec(tag, q)
        s = x.get('score') if x else None
        return s.get('score_complete') if isinstance(s, dict) else None

    tmpl = lambda q: q.split('_')[0]           # noqa: E731
    num = lambda q: int(q.rsplit('_', 1)[1])   # noqa: E731
    qs = [q for q in m0 if all(ex(t, q) is not None for t in tags)]
    temps = sorted({tmpl(q) for q in qs})
    by_t = {t: sorted((q for q in qs if tmpl(q) == t), key=num) for t in temps}
    if args.per:
        by_t = {t: v[:args.per] for t, v in by_t.items()}
    qs = [q for t in temps for q in by_t[t]]
    q_sc = {t: [q for q in by_t[t] if all(score(c, q) is not None for c in cfgs)] for t in temps}
    n_sc = sum(map(len, q_sc.values()))
    print(f'{exp}: {len(qs)} queries with every exec time ({len(m0) - len(qs)} of m0 left out), '
          f'{n_sc} with every score, {len(temps)} templates')
    if not qs:
        sys.exit('no query has an exec time for PG and every member')

    wb = Workbook()
    wb.remove(wb.active)
    # summary
    ws = wb.create_sheet('summary')
    rows = [('queries', lambda t, v, r: len(v)),
            ('mean exec ms', lambda t, v, r: st.mean(v)),
            ('gmean exec ms', lambda t, v, r: gmean(v)),
            ('p50 exec ms', lambda t, v, r: pct(v, .5)),
            ('p95 exec ms', lambda t, v, r: pct(v, .95)),
            ('p99 exec ms', lambda t, v, r: pct(v, .99)),
            ('max exec ms', lambda t, v, r: max(v)),
            ('total exec s', lambda t, v, r: sum(v) / 1000),
            ('gmean PG / X', lambda t, v, r: gmean(r)),
            ('>= 1.2x faster than PG (> 10 ms)', None),
            ('>= 1.2x slower than PG (> 10 ms)', None),
            ('>= 2x slower than PG', lambda t, v, r: sum(x <= 0.5 for x in r)),
            ('largest slowdown X / PG', lambda t, v, r: 1 / min(r)),
            ('  query', None),
            ('mean plan ms', lambda t, v, r: st.mean(plan_ms(t, q) or 0.0 for q in qs)),
            ('gmean plan ms', lambda t, v, r: gmean([plan_ms(t, q) for q in qs if plan_ms(t, q)])),
            ('plan = PG plan (shape)', None),
            ('shape_ok false', None)]
    head(ws, 1, 1, 'metric')
    for j, t in enumerate(tags):
        head(ws, 1, 2 + j, label(t))
    for i, (name, f) in enumerate(rows):
        ws.cell(2 + i, 1, name)
        for j, t in enumerate(tags):
            v = [ex(t, q) for q in qs]
            r = [ex('pg', q) / ex(t, q) for q in qs]
            if name.startswith('>= 1.2x faster'):
                x = sum(ex('pg', q) >= 1.2 * ex(t, q) and ex('pg', q) - ex(t, q) > 10 for q in qs)
            elif name.startswith('>= 1.2x slower'):
                x = sum(ex(t, q) >= 1.2 * ex('pg', q) and ex(t, q) - ex('pg', q) > 10 for q in qs)
            elif name == '  query':
                x = min(qs, key=lambda q: ex('pg', q) / ex(t, q))
            elif name.startswith('plan = PG'):
                x = sum((rec(t, q) or {}).get('shape') == (rec('pg', q) or {}).get('shape') for q in qs)
            elif name == 'shape_ok false':
                x = sum((native[q].get(t) or {}).get('shape_ok') is False for q in qs)
            else:
                x = f(t, v, r)
            ws.cell(2 + i, 2 + j, round(x, 3) if isinstance(x, float) else x)
    ws.column_dimensions['A'].width = 34
    for j in range(len(tags)):
        ws.column_dimensions[col(2 + j)].width = 18
    ws.freeze_panes = 'B2'

    # per query
    ws = wb.create_sheet('per_query')
    hdr = ['query', 'template'] + [f'{label(t)} exec ms' for t in tags] + [f'{label(t)} plan ms' for t in tags] \
        + [f'{label(c)} score' for c in cfgs] + [f'PG/{label(c)}' for c in cfgs]
    for j, h in enumerate(hdr):
        head(ws, 1, 1 + j, h)
    for i, q in enumerate(qs):
        row = [q, tmpl(q)] + [ex(t, q) for t in tags] + [plan_ms(t, q) for t in tags] \
            + [score(c, q) for c in cfgs] + [round(ex('pg', q) / ex(c, q), 4) for c in cfgs]
        for j, v in enumerate(row):
            ws.cell(2 + i, 1 + j, v)
    ws.freeze_panes = 'C2'
    ws.auto_filter.ref = f'A1:{col(len(hdr))}{len(qs) + 1}'
    ws.column_dimensions['A'].width = 22

    ws = wb.create_sheet('notes')
    for i, line in enumerate(__doc__.strip().splitlines(), 1):
        ws.cell(i, 1, line)
    n = len(__doc__.strip().splitlines())
    ws.cell(n + 2, 1, f'source: {os.path.abspath(exp)} (mode {args.mode}, exec {os.path.basename(ef)}); '
                      f'time: {len(qs)} queries, score: {n_sc} queries, templates {", ".join(temps)}')
    wb.save(os.path.expanduser(args.out))
    print(f'wrote {os.path.abspath(os.path.expanduser(args.out))}')


if __name__ == '__main__':
    main()
