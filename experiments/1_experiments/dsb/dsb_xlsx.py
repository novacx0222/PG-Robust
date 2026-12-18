"""DSB workbook in the layout of the m6 / m7 paper workbooks (paper_xlsx.py, m6_100.xlsx):

    python3 dsb_xlsx.py --exp PK=EXP_PK --exp DTA=EXP_DTA [--style m6_100.xlsx] --out OUT.xlsx [--per 100]

Each --exp NAME=DIR is a plan_collect.py experiment (m0 + m7 with --configs ec,ep,ec_8ec,ep_8ep) run with
dsb_m7_exec.py (EXP/exec_native.jsonl: warm, median of 3).  Per experiment three sheets:

  <NAME> score        the mean score per template, each configuration by its own main objective
                      (score_complete: the top join's best complete path against C*)
  <NAME> exec_ms      the mean exec_ms per template (PG = m0.pg, PostgreSQL's plan)
  <NAME> plan+exec_ms the mean plan_ms + exec_ms per template

Columns: EC, EC+8EC, EP, EP+8EP (and PG in the time sheets; OP, the one-pass planner, when the experiment has
EXP/onepass.jsonl from dsb_op_exec.py: no score, no diversification baseline, only the vs-PG block).  Rows: the templates, then
  AVG ALL     the mean of the template means (AVERAGE)
  GMEAN ALL   over all the queries: the geometric mean (E[penalty] scores: of x + 1, minus 1)
  TOTAL ALL   over all the queries: the sum
Below, as Excel formulas as in paper_xlsx.py: the improvement over the no-diversification baseline of the
same objective, -(X - base) / IF(base = 0, 1, base), + = better; the AVG ALL row of it is the average of
the template improvements (the paper's Table 1 / Table 8 metric).  The time sheets have a third block:
the improvement over PG, -(X - PG) / PG.  In the lower blocks, AVG ALL is the average of the template
improvements; RATIO of AVG ALL is the improvement of the upper AVG ALL row itself (in the PG block: the
paper's Table 9 number / the earlier workbook's RATIO row, (PG - X) / PG of the averages).
"""
import argparse
import collections
import json
import math
import os
import statistics
import sys
import zipfile

M7_HARNESS = os.path.dirname(os.path.abspath(__file__))   # this directory's harness (as v2-tie's, plus m7b)
sys.path.insert(0, M7_HARNESS)
import paper_xlsx  # noqa: E402
import plan_hints  # noqa: E402
from paper_xlsx import BUILTIN_STYLES, S_GEN, S_HEAD, S_INT, S_PCT, S_PCT_AVG, Sheet, colname, gmean0  # noqa: E402

COLS = [('EC', 'ec', 'ec', 'ec'), ('EC+8EC', 'ec_8ec', 'ec', 'ec'),
        ('EP', 'ep', 'ep', 'ep'), ('EP+8EP', 'ep_8ep', 'ep', 'ep')]


def load(exp, per):
    """{query: {member: {score, exec_ms, plan_ms}}}, template of each query"""
    m0 = plan_hints.load_last(f'{exp}/plans/m0')
    m7 = plan_hints.load_last(f'{exp}/plans/m7')
    native = {}
    for line in open(f'{exp}/exec_native.jsonl'):
        if line.strip():
            r = json.loads(line)
            native[r['query']] = r
    out = {}
    for key, row in m0.items():
        q = key.split('|', 1)[1]
        r7 = m7.get(f'm7|{q}', {})
        d = {}
        for member, src, tag in [('pg', row, 'pg')] + [(k, r7, k) for _, k, _, _ in COLS]:
            x = src.get(tag)
            if not isinstance(x, dict) or 'error' in x:
                continue
            s = x.get('score')
            e = native.get(q, {}).get(tag) or {}
            d[member] = dict(score=s.get('score_complete') if isinstance(s, dict) else None,
                             exec_ms=e.get('exec_ms'), plan_ms=x.get('plan_ms'))
        out[q] = d
    if os.path.exists(f'{exp}/onepass.jsonl'):   # dsb_op_exec.py: the one-pass planner (time sheets only)
        for line in open(f'{exp}/onepass.jsonl'):
            if line.strip():
                r = json.loads(line)
                x = r.get('op') or {}
                if r['query'] in out and 'exec_ms' in x:
                    out[r['query']]['op'] = dict(score=None, exec_ms=x['exec_ms'], plan_ms=x.get('plan_ms'))
    by_t = collections.defaultdict(list)
    for q in out:
        by_t[q.split('_')[0]].append(q)
    keep = set()
    for t, qs in by_t.items():
        qs.sort(key=lambda q: int(q.rsplit('_', 1)[1]))
        keep |= set(qs[:per] if per else qs)
    return {q: v for q, v in out.items() if q in keep}


def write_block(sh, cols, values, temps, overall, kind, first_col, pg=None):
    """paper_xlsx.block with template names as row labels; cols: [(label, key, main, base)].
    pg: the PG column's key (time sheets): a third block, the improvement over PG"""
    nt = len(temps)
    r_avg, r_gm, r_tot = nt + 2, nt + 3, nt + 4
    lows = [r_tot + 3] + ([r_tot + 3 + nt + 8] if pg else [])
    titles = ['vs no diversification (same objective)'] + (['vs PG'] if pg else [])
    sh.put(1, 0, 'Template', S_HEAD)
    for r, name in ((r_avg, 'AVG ALL'), (r_gm, 'GMEAN ALL'), (r_tot, 'TOTAL ALL')):
        sh.put(r, 0, name)
    for i, t in enumerate(temps, 1):
        sh.put(1 + i, 0, t)
    for low, title in zip(lows, titles):
        sh.put(low - 1, 0, title)
        sh.put(low, 0, 'Template', S_HEAD)
        for i, t in enumerate(temps, 1):
            sh.put(low + i, 0, t)
        for r, name in ((r_avg, 'AVG ALL'), (r_gm, 'GMEAN ALL'), (r_tot, 'TOTAL ALL')):
            sh.put(r - r_avg + low + nt + 1, 0, name)
        sh.put(low + nt + 4, 0, 'RATIO of AVG ALL')
    allcols = ([('PG', pg, None, None)] if pg else []) + cols
    col_of = {k: first_col - (1 if pg else 0) + j for j, (_, k, _, _) in enumerate(allcols)}
    for lab, k, m, base in allcols:
        c = col_of[k]
        L = colname(c)
        vs = S_INT if kind == 'score' else S_GEN
        rnd = (lambda x: x) if vs == S_INT else (lambda x: round(x, 1))
        sh.put(1, c, lab, S_HEAD)
        for i, t in enumerate(temps, 1):
            v = values[k].get(t)
            if v is not None:
                sh.put(1 + i, c, rnd(v), vs)
        tv = [values[k][t] for t in temps if t in values[k]]
        sh.put(r_avg, c, statistics.mean(tv) if tv else None, vs, f'AVERAGE({L}2:{L}{nt + 1})')
        sh.put(r_gm, c, rnd(overall[k][0]), vs)
        sh.put(r_tot, c, rnd(overall[k][1]), vs)
        for low, b in zip(lows, [base, pg]):
            if b is None:
                continue
            sh.put(low, c, lab, S_HEAD)
            bc = colname(col_of[b])

            def imp(xv, bv):
                return None if xv is None or bv is None else -(xv - bv) / (bv if bv != 0 else 1)
            imps = []
            for i, t in enumerate(temps, 1):
                if t not in values[k] or t not in values[b]:
                    continue
                v = imp(values[k][t], values[b][t])
                imps.append(v)
                sh.put(low + i, c, v, S_PCT, f'-({L}{1 + i}-${bc}{1 + i})/IF(${bc}{1 + i}=0,1,${bc}{1 + i})')
            sh.put(low + nt + 1, c, statistics.mean(imps) if imps else None, S_PCT_AVG,
                   f'AVERAGE({L}{low + 1}:{L}{low + nt})')
            tvb = [values[b][t] for t in temps if t in values[b]]
            sh.put(low + nt + 4, c, imp(statistics.mean(tv), statistics.mean(tvb)) if tv and tvb else None, S_PCT_AVG,
                   f'-({L}{r_avg}-${bc}{r_avg})/IF(${bc}{r_avg}=0,1,${bc}{r_avg})')
            for ru, rl, j in ((r_gm, low + nt + 2, 0), (r_tot, low + nt + 3, 1)):
                sh.put(rl, c, imp(overall[k][j], overall[b][j]), S_PCT_AVG,
                       f'-({L}{ru}-${bc}{ru})/IF(${bc}{ru}=0,1,${bc}{ru})')
    return lows[-1] + nt + 4


def sheets_for(name, data):
    temps = sorted({q.split('_')[0] for q in data})
    tmpl = lambda q: q.split('_')[0]  # noqa: E731
    members = [k for _, k, _, _ in COLS]
    has_op = any('op' in v for v in data.values())
    tcols = COLS + ([('OP', 'op', None, None)] if has_op else [])
    tmembers = [k for _, k, _, _ in tcols]
    q_score = [q for q in data if all((data[q].get(k) or {}).get('score') is not None for k in members)]
    q_time = [q for q in data if all((data[q].get(k) or {}).get('exec_ms') is not None for k in tmembers + ['pg'])]

    def tmeans(k, qs, f):
        by = collections.defaultdict(list)
        for q in qs:
            by[tmpl(q)].append(f(data[q][k]))
        return {t: statistics.mean(v) for t, v in by.items()}
    out = []
    sh = Sheet(f'{name} score', 1)
    vals, ov = {}, {}
    for _, k, m, _ in COLS:
        f = lambda x: x['score']  # noqa: E731
        vals[k] = tmeans(k, q_score, f)
        v = [f(data[q][k]) for q in q_score]
        ov[k] = (gmean0(v, 0.0 if m == 'ec' else 1.0), sum(v))
    last = write_block(sh, COLS, vals, temps, ov, 'score', 1)
    sh.put(last + 2, 0, f'{len(q_score)} queries (every configuration has a score); score_complete; see notes')
    out.append(sh)
    for title, f in (('exec_ms', lambda x: x['exec_ms']), ('plan+exec_ms', lambda x: x['exec_ms'] + (x['plan_ms'] or 0.0))):
        sh = Sheet(f'{name} {title}', 2)
        vals, ov = {}, {}
        for k in ['pg'] + tmembers:
            vals[k] = tmeans(k, q_time, f)
            v = [f(data[q][k]) for q in q_time]
            ov[k] = (gmean0(v, 0.0), sum(v))
        last = write_block(sh, tcols, vals, temps, ov, 'time', 2, pg='pg')
        sh.put(last + 2, 0, f'{len(q_time)} queries (every configuration and PG has an exec time); ms; see notes')
        out.append(sh)
    return out, len(q_score), len(q_time)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', action='append', required=True, help='NAME=DIR, repeatable')
    ap.add_argument('--style', default=os.path.expanduser('~/RobDP/experiments/exp-m6-paper/m6_100.xlsx'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--per', type=int, default=100)
    args = ap.parse_args()
    sheets, notes_extra = [], []
    for spec in args.exp:
        name, d = spec.split('=', 1)
        d = os.path.expanduser(d)
        sh, ns, nt = sheets_for(name, load(d, args.per))
        sheets += sh
        notes_extra.append(f'{name}: {d}; score {ns} queries, time {nt} queries')
    notes = Sheet('notes', 0)
    lines = __doc__.strip().splitlines() + [''] + notes_extra
    for i, line in enumerate(lines, 1):
        notes.put(i, 0, line)
    sheets.append(notes)
    ncols = 3 + len(COLS)
    sz = zipfile.ZipFile(args.style) if args.style and os.path.exists(args.style) else None
    paper_xlsx_write(args.out, sheets, ncols, sz)
    print(f'wrote {os.path.abspath(args.out)}: {len(sheets)} sheets; ' + '; '.join(notes_extra))


def paper_xlsx_write(path, sheets, ncols, sz):
    """the zip of paper_xlsx.main"""
    theme_ct = ('<Override PartName="/xl/theme/theme1.xml" ContentType="application/vnd.openxmlformats-'
                'officedocument.theme+xml"/>') if sz else ''
    n = len(sheets)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml',
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Types xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType='
                   '"application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" '
                   'ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/'
                   'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' +
                   ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.'
                           'openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1, n + 1)) +
                   theme_ct + '<Override PartName="/xl/styles.xml" ContentType="application/vnd.'
                   'openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>')
        z.writestr('_rels/.rels', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns='
                   '"http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type='
                   '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target='
                   '"xl/workbook.xml"/></Relationships>')
        z.writestr('xl/workbook.xml', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<workbook xmlns='
                   '"http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.'
                   'openxmlformats.org/officeDocument/2006/relationships"><sheets>' +
                   ''.join(f'<sheet name="{s.name}" sheetId="{i}" r:id="rId{i}"/>' for i, s in enumerate(sheets, 1)) +
                   '</sheets><calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
                   ''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/'
                           f'2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, n + 1)) +
                   (f'<Relationship Id="rId{n + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    'relationships/theme" Target="theme/theme1.xml"/>' if sz else '') +
                   f'<Relationship Id="rId{n + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                   'relationships/styles" Target="styles.xml"/></Relationships>')
        z.writestr('xl/styles.xml', sz.read('xl/styles.xml') if sz else BUILTIN_STYLES)
        if sz:
            z.writestr('xl/theme/theme1.xml', sz.read('xl/theme/theme1.xml'))
        for i, s in enumerate(sheets, 1):
            z.writestr(f'xl/worksheets/sheet{i}.xml', s.xml(ncols if s.name != 'notes' else 1))


if __name__ == '__main__':
    main()
