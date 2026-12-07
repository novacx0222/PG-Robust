"""Per-template workbook of the m6 / m7 paper grid (--mode), in the layout of the earlier m5 sheets (m5.xlsx):

    python3 paper_xlsx.py --scores SCORES_CSV [--style STYLE_XLSX] --out OUT_XLSX [--top complete|used] [--per 50] [--mode m6|m7]

Sheets (as m5.xlsx's):
  avg_score_by_template          the mean score per template, each configuration by its own main objective
                                 (score_complete; rc: ProbNoPenalty in %)
  avg_exec_ms_by_template        the mean exec_ms per template (PG = m0.pg, stock PostgreSQL)
  avg_plan_exec_ms_by_template   the mean plan_ms + exec_ms per template
  notes                          what is what

In each sheet: the columns are main objective x diversification x switch: per objective <M> the
no-diversification baselines (<M> = switch on, <M> off), then <M>+8<D> and <M>+8<D> off for every
diversification <D> (K = 8).  Rows: the templates, then
  AVG ALL     the mean of the template means (AVERAGE)
  GMEAN ALL   over all the queries: the geometric mean (score: penalty objectives of x + 1, minus 1;
              ProbNoPenalty: the mean)
  TOTAL ALL   over all the queries: the sum (ProbNoPenalty: the mean)
Below, the same rows as the improvement over the baseline of the same objective and switch, as Excel
formulas as in m5.xlsx: -(X - base) / IF(base = 0, 1, base) (ProbNoPenalty: + (X - base)), so + = better
(lower score, faster); the lower AVG ALL is the average over the templates of the template improvements
(the paper's Table 1 metric), the lower GMEAN / TOTAL ALL the improvement of the upper ones.

Queries: the first --per (50) per template by number; score: every member has a score; time: also every member (and m0.pg) has an exec time.
The styles (header colour, 0.0% format) are taken from --style (an xlsx of the m5 layout, e.g. m5_200.xlsx);
without it, built-in ones with the same ids.
"""
import argparse
import collections
import math
import os
import statistics
import sys
import zipfile
from xml.sax.saxutils import escape

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_table  # noqa: E402
from paper_table import DV, MAIN, STOCK, first_per, load, member  # noqa: E402

# style ids of m5.xlsx's styles.xml: 1 general, 2 header (fill), 3 0.0%, 4 integer, 5 0.0% (avg row)
S_GEN, S_HEAD, S_PCT, S_INT, S_PCT_AVG = 1, 2, 3, 4, 5
# the same ids, without --style (no theme): 2 = bold on a light blue fill
BUILTIN_STYLES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<numFmts count="1"><numFmt numFmtId="164" formatCode="0.0%"/></numFmts>'
    '<fonts count="2"><font><sz val="12"/><name val="Calibri"/><family val="2"/></font>'
    '<font><b/><sz val="12"/><name val="Calibri"/><family val="2"/></font></fonts>'
    '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
    '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/></patternFill></fill></fills>'
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="6"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
    '<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
    '<xf numFmtId="1" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
    '<xf numFmtId="164" fontId="1" fillId="0" borderId="0" xfId="0" applyNumberFormat="1" applyFont="1"/></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')


def colname(i):
    """0 -> A"""
    s = ''
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def label(m, d, sw):
    return (m.upper() + ('' if d is None else f'+8{d.upper()}') + (' off' if sw == 'off' else ''))


def columns():
    """[(label, member, main, base member)] per objective: base on, base off, then each <d> on, off"""
    out = []
    for m in MAIN:
        for d in [None] + DV:
            for sw in ('on', 'off'):
                out.append((label(m, d, sw), member(m, d, sw), m, member(m, None, sw)))
    return out


def gmean0(xs, e):
    return math.exp(statistics.mean(math.log(x + e) for x in xs)) - e


class Sheet:
    def __init__(self, name, freeze_cols):
        self.name, self.rows, self.freeze = name, collections.defaultdict(list), freeze_cols

    def put(self, r, c, v, s=S_GEN, f=None):
        """row r (1-based), column c (0-based): a number, a string, or a formula f with cached value v"""
        self.rows[r].append((c, v, s, f))

    def xml(self, ncols):
        out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
               '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
               'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
               f'<dimension ref="A1:{colname(ncols - 1)}{max(self.rows)}"/>']
        if self.freeze:
            tl = f'{colname(self.freeze)}2'
            out.append(f'<sheetViews><sheetView workbookViewId="0"><pane xSplit="{self.freeze}" ySplit="1" '
                       f'topLeftCell="{tl}" activePane="bottomRight" state="frozen"/></sheetView></sheetViews>')
        out.append(f'<cols><col min="1" max="1" width="11" customWidth="1"/><col min="2" max="{ncols}" '
                   'width="13" customWidth="1"/></cols><sheetData>')
        for r in sorted(self.rows):
            out.append(f'<row r="{r}">')
            for c, v, s, f in sorted(self.rows[r], key=lambda x: x[0]):
                ref = f'{colname(c)}{r}'
                if f is not None:
                    vv = '' if v is None else f'<v>{v!r}</v>'
                    out.append(f'<c r="{ref}" s="{s}"><f>{escape(f)}</f>{vv}</c>')
                elif isinstance(v, str):
                    out.append(f'<c r="{ref}" s="{s}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
                elif v is not None:
                    out.append(f'<c r="{ref}" s="{s}"><v>{v!r}</v></c>')
            out.append('</row>')
        out.append('</sheetData></worksheet>')
        return ''.join(out)


def block(sh, cols, values, temps, overall, kind, first_col):
    """the upper block (rows 1 ..) and the lower improvement block of one sheet.
    values[member][template] = the template mean; overall[member] = (gmean, total); cols' members start
    at column first_col (columns before it: extra members without a baseline, e.g. PG)"""
    nt = max(temps)
    trows = list(range(1, nt + 1))                   # template t on row 1 + t
    r_avg, r_gm, r_tot = nt + 2, nt + 3, nt + 4
    low = r_tot + 3                                  # the lower header row
    sh.put(1, 0, 'Template', S_HEAD)
    sh.put(low, 0, 'Template', S_HEAD)
    for r, name in ((r_avg, 'AVG ALL'), (r_gm, 'GMEAN ALL'), (r_tot, 'TOTAL ALL')):
        sh.put(r, 0, name)
        sh.put(r - r_avg + low + nt + 1, 0, name)
    for t in trows:
        sh.put(1 + t, 0, t)
        sh.put(low + t, 0, t)
    for j, (lab, k, m, base) in enumerate(cols):
        c = first_col + j
        L = colname(c)
        sh.put(1, c, lab, S_HEAD)
        sh.put(low, c, lab, S_HEAD)
        pnp = kind == 'score' and m == 'rc'
        vs = S_GEN if (pnp or kind != 'score') else S_INT
        scale = 100.0 if pnp else 1.0
        rnd = (lambda x: round(x, 1)) if vs == S_GEN else (lambda x: x)
        for t in trows:
            v = values[k].get(t)
            if v is not None:
                sh.put(1 + t, c, rnd(scale * v), vs)
        tv = [scale * values[k][t] for t in trows if t in values[k]]
        sh.put(r_avg, c, None if not tv else statistics.mean(tv), vs, f'AVERAGE({L}2:{L}{nt + 1})')
        g, tot = overall[k]
        sh.put(r_gm, c, rnd(scale * g), vs)
        sh.put(r_tot, c, rnd(scale * tot), vs)
        # the improvement over the baseline column of the same objective and switch
        bc = colname(first_col + next(i for i, x in enumerate(cols) if x[1] == base))
        sign = '' if pnp else '-'

        def imp(xv, bv):
            if xv is None or bv is None:
                return None
            d = (xv - bv) / (bv if bv != 0 else 1)
            return d if pnp else -d
        imps = []
        for t in trows:
            if t not in values[k]:
                continue
            x, b = scale * values[k][t], scale * values[base][t]
            v = imp(x, b)
            imps.append(v)
            sh.put(low + t, c, v, S_PCT, f'{sign}({L}{1 + t}-${bc}{1 + t})/IF(${bc}{1 + t}=0,1,${bc}{1 + t})')
        sh.put(low + nt + 1, c, statistics.mean(imps) if imps else None, S_PCT_AVG,
               f'AVERAGE({L}{low + 1}:{L}{low + nt})')
        for ru, rl in ((r_gm, low + nt + 2), (r_tot, low + nt + 3)):
            gk = overall[k][0 if ru == r_gm else 1] * scale
            gb = overall[base][0 if ru == r_gm else 1] * scale
            sh.put(rl, c, imp(gk, gb), S_PCT_AVG, f'{sign}({L}{ru}-${bc}{ru})/IF(${bc}{ru}=0,1,${bc}{ru})')
    return low + nt + 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scores', required=True, help="score_report.py's scores.csv (with m0.pg for PG)")
    ap.add_argument('--style', help='an xlsx of the m5 layout: its styles.xml and theme are reused (default: '
                    'built-in styles)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--top', choices=('complete', 'used'), default='complete')
    ap.add_argument('--per', type=int, default=50, help='the first PER queries per template (0: all)')
    ap.add_argument('--mode', default='m6', help="the members' planner: m6 (exp-m6-paper) or m7 (exp-m7-paper)")
    args = ap.parse_args()
    paper_table.set_mode(args.mode)
    cols = columns()
    want = {k for _, k, _, _ in cols}
    data = first_per(load(os.path.expanduser(args.scores), want | {STOCK}, args.top), args.per)
    missing = sorted(want - set(data))
    if missing:
        sys.exit(f'members missing: {", ".join(missing)}')
    tnum = lambda q: int(data[cols[0][1]][q]['template'].split('-')[0])   # noqa: E731
    q_score = sorted(set.intersection(*(set(q for q, x in data[k].items() if x['score'] is not None)
                                        for k in want)))
    timed = want | ({STOCK} if STOCK in data else set())
    q_time = [q for q in q_score if all((data[k].get(q) or {}).get('exec_ms') for k in timed)]
    print(f'score: {len(q_score)} queries; time: {len(q_time)} (every member'
          + (' and m0.pg' if STOCK in data else '; no m0.pg in the scores') + ' has an exec time)')

    def tmeans(k, qs, f):
        by = collections.defaultdict(list)
        for q in qs:
            by[tnum(q)].append(f(data[k][q]))
        return {t: statistics.mean(v) for t, v in by.items()}

    sheets = []
    # score
    sh = Sheet('avg_score_by_template', 1)
    vals, ov = {}, {}
    for _, k, m, _ in cols:
        f = lambda x: x['score']   # noqa: E731
        vals[k] = tmeans(k, q_score, f)
        v = [f(data[k][q]) for q in q_score]
        ov[k] = (statistics.mean(v), statistics.mean(v)) if m == 'rc' else \
            (gmean0(v, 0.0 if m == 'ec' else 1.0), sum(v))
    temps = sorted({tnum(q) for q in q_score})
    last = block(sh, cols, vals, temps, ov, 'score', 1)
    sh.put(last + 2, 0, f'{len(q_score)} queries (every configuration has a score), --top {args.top}; see notes')
    sheets.append(sh)
    # time
    for name, f in (('avg_exec_ms_by_template', lambda x: x['exec_ms']),
                    ('avg_plan_exec_ms_by_template', lambda x: x['exec_ms'] + (x['plan_ms'] or 0.0))):
        pg = STOCK in data
        sh = Sheet(name, 2 if pg else 1)
        vals, ov = {}, {}
        for _, k, _, _ in cols + ([(None, STOCK, None, None)] if pg else []):
            vals[k] = tmeans(k, q_time, f)
            v = [f(data[k][q]) for q in q_time]
            ov[k] = (gmean0(v, 0.0), sum(v))
        temps = sorted({tnum(q) for q in q_time})
        last = block(sh, cols, vals, temps, ov, 'time', 2 if pg else 1)
        if pg:
            nt = max(temps)
            sh.put(1, 1, 'PG', S_HEAD)
            for t in range(1, nt + 1):
                if t in vals[STOCK]:
                    sh.put(1 + t, 1, round(vals[STOCK][t], 1))
            sh.put(nt + 2, 1, statistics.mean(vals[STOCK].values()), S_GEN, f'AVERAGE(B2:B{nt + 1})')
            sh.put(nt + 3, 1, round(ov[STOCK][0], 1))
            sh.put(nt + 4, 1, round(ov[STOCK][1], 1))
        sh.put(last + 2, 0, f'{len(q_time)} queries (every configuration' + (' and PG' if pg else '') +
               ' has an exec time); ms; see notes')
        sheets.append(sh)
    notes = Sheet('notes', 0)
    for i, line in enumerate(__doc__.strip().splitlines(), 1):
        notes.put(i, 0, line)
    notes.put(len(__doc__.strip().splitlines()) + 2, 0,
              f'source: {os.path.abspath(os.path.expanduser(args.scores))}; score: {len(q_score)} queries, '
              f'time: {len(q_time)} queries')
    sheets.append(notes)

    ncols = 1 + (1 if STOCK in data else 0) + len(cols)
    sz = zipfile.ZipFile(os.path.expanduser(args.style)) if args.style else None
    theme_ct = ('<Override PartName="/xl/theme/theme1.xml" ContentType="application/vnd.openxmlformats-'
                'officedocument.theme+xml"/>') if sz else ''
    with zipfile.ZipFile(os.path.expanduser(args.out), 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml',
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Types xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType='
                   '"application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" '
                   'ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/'
                   'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' +
                   ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.'
                           'openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                           for i in range(1, len(sheets) + 1)) +
                   theme_ct + '<Override PartName="/xl/styles.xml" ContentType="application/vnd.'
                   'openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>')
        z.writestr('_rels/.rels', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns='
                   '"http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type='
                   '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target='
                   '"xl/workbook.xml"/></Relationships>')
        z.writestr('xl/workbook.xml', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<workbook xmlns='
                   '"http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.'
                   'openxmlformats.org/officeDocument/2006/relationships"><sheets>' +
                   ''.join(f'<sheet name="{s.name}" sheetId="{i}" r:id="rId{i}"/>'
                           for i, s in enumerate(sheets, 1)) +
                   '</sheets><calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>')
        n = len(sheets)
        z.writestr('xl/_rels/workbook.xml.rels', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
                   ''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/'
                           f'2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
                           for i in range(1, n + 1)) +
                   (f'<Relationship Id="rId{n + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    'relationships/theme" Target="theme/theme1.xml"/>' if sz else '') +
                   f'<Relationship Id="rId{n + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                   'relationships/styles" Target="styles.xml"/></Relationships>')
        z.writestr('xl/styles.xml', sz.read('xl/styles.xml') if sz else BUILTIN_STYLES)
        if sz:
            z.writestr('xl/theme/theme1.xml', sz.read('xl/theme/theme1.xml'))
        for i, s in enumerate(sheets, 1):
            z.writestr(f'xl/worksheets/sheet{i}.xml', s.xml(ncols if s.name != 'notes' else 1))
    print(f'wrote {os.path.abspath(os.path.expanduser(args.out))}: {len(sheets)} sheets, {len(cols)} configuration '
          'columns')


if __name__ == '__main__':
    main()
