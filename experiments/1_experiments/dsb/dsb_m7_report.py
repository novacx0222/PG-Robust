"""DSB report of a plan_collect.py experiment (m0 + m7, planned with --analyze): execution time, planning
time and planner scores, in the paper's metrics.  (score_report.py / paper_table.py expect JOB query names.)

    python3 dsb_m7_report.py --exp EXP [--mode m7] [--configs ec,ep,ec_8ec,ep_8ep] [--per N]

Reads EXP/plans/m0/hints.jsonl (tag pg) and EXP/plans/<mode>/hints.jsonl (the last line of every query):
exec_ms from EXP/exec_native.jsonl (dsb_m7_exec.py: warm, median of the repeats) when it is there, else the
one EXPLAIN ANALYZE of --analyze (cold after the restart: not for comparisons); with EXP/onepass.jsonl
(dsb_op_exec.py) also the column OP (the one-pass planner: exec and planning time, no score); plan_ms (median of --plan_repeat), and the score record
(score_filename): score (the final relation) and score_complete (the best complete path of the top join
against C*: the paper's Table 1 score).  Queries: those with every member's exec_ms (and the first --per of
each template).

Tables:
  exec    per template the mean exec_ms (as the paper's Table 9 / the workbook): AVG = the mean over the
          templates, DIFF / RATIO = PG - member, (PG - member) / PG; plus the geometric mean of PG / member
          over the queries and the count of queries >= 1.2x faster / slower
  plan    planning time per query (ms): geometric mean, mean
  score   per template the mean score_complete of each member, and the paper's diversification metric:
          per template (base - div) / base of the means (base 0: denominator 1, the paper's footnote 6),
          then the mean over the templates (+ = better)
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
M7_HARNESS = os.path.dirname(os.path.abspath(__file__))   # this directory's harness (as v2-tie's, plus m7b)


def load(exp, mode):
    sys.path.insert(0, M7_HARNESS)
    import plan_hints  # noqa: E402
    out = {}
    f = f'{exp}/plans/{mode}/hints.jsonl'
    for line in open(f):
        if line.strip():
            r = plan_hints.unpack_row(json.loads(line))
            out[r['query']] = r
    return out


def gm(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(st.mean(map(math.log, xs))) if xs else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--mode', default='m7')
    ap.add_argument('--configs', default='ec,ep,ec_8ec,ep_8ep')
    ap.add_argument('--per', type=int, default=0, help='only the first N queries of each template (0: all)')
    ap.add_argument('--div', default='ec:ec_8ec,ep:ep_8ep', help='base:diversified pairs for the score table')
    args = ap.parse_args()
    cfgs = args.configs.split(',')
    m0, mm = load(args.exp, 'm0'), load(args.exp, args.mode)
    members = [('PG', m0, 'pg')] + [(c, mm, c) for c in cfgs]
    of = f'{args.exp}/onepass.jsonl'   # dsb_op_exec.py: the one-pass planner, column OP
    if os.path.exists(of):
        opx = {}
        for line in open(of):
            if line.strip():
                r = json.loads(line)
                opx[r['query']] = {'op': r.get('op')}
        members.append(('OP', opx, 'op'))
    native = {}
    # dsb_m7_exec.py's results of this mode: exec_native.jsonl (m7), exec_native.<mode>.jsonl (m7b)
    nf = f'{args.exp}/exec_native.jsonl' if args.mode == 'm7' else f'{args.exp}/exec_native.{args.mode}.jsonl'
    if os.path.exists(nf):
        for line in open(nf):
            if line.strip():
                r = json.loads(line)
                native[r['query']] = r
    print(f'exec: {"EXP/exec_native.jsonl (warm, median)" if native else "the --analyze run (cold!)"}')
    bad = sum(1 for r in native.values() for g, x in r.items() if isinstance(x, dict) and x.get('shape_ok') is False)
    if bad:
        print(f'WARNING: {bad} executions ran another plan shape than the one collected')

    def get(src, q, tag, field):
        x = src.get(q, {}).get(tag)
        if not isinstance(x, dict) or 'error' in x:
            return None
        if field == 'exec_ms' and native and tag != 'op':
            y = native.get(q, {}).get(tag)
            return y.get('exec_ms') if isinstance(y, dict) else None
        if field in ('score', 'score_complete'):
            s = x.get('score')
            return s.get(field) if isinstance(s, dict) else None
        return x.get(field)

    qs = [q for q in m0 if all(get(src, q, tag, 'exec_ms') is not None for _, src, tag in members)]
    tmpl = lambda q: q.split('_')[0]  # noqa: E731
    num = lambda q: int(q.rsplit('_', 1)[1])  # noqa: E731
    temps = sorted({tmpl(q) for q in qs})
    by_t = {t: sorted((q for q in qs if tmpl(q) == t), key=num) for t in temps}
    if args.per:
        by_t = {t: v[:args.per] for t, v in by_t.items()}
    qs = [q for t in temps for q in by_t[t]]
    missing = len(m0) - len(qs)
    print(f'{args.exp}: {len(qs)} queries, {len(temps)} templates'
          + (f' ({missing} of m0 left out: no result for every member, or --per)' if missing else ''))

    names = [n for n, _, _ in members]
    print('\n== exec time (ms): per-template mean')
    print('tmpl   n ' + ''.join(f'{n:>10s}' for n in names))
    tmean = {n: {} for n in names}
    for t in temps:
        line = f'{t:5s}{len(by_t[t]):4d} '
        for n, src, tag in members:
            v = st.mean(get(src, q, tag, 'exec_ms') for q in by_t[t])
            tmean[n][t] = v
            line += f'{v:10.1f}'
        print(line)
    avg = {n: st.mean(tmean[n].values()) for n in names}
    print('AVG       ' + ''.join(f'{avg[n]:10.1f}' for n in names))
    print('DIFF      ' + ''.join(f'{avg["PG"] - avg[n]:10.1f}' for n in names))
    print('RATIO     ' + ''.join(f'{(avg["PG"] - avg[n]) / avg["PG"]:10.1%}' for n in names))
    print('gm PG/x   ' + ''.join(f'{gm([get(m0, q, "pg", "exec_ms") / get(src, q, tag, "exec_ms") for q in qs]):10.2f}'
                                 for n, src, tag in members))
    for lab, test in (('>=1.2x faster', lambda r: r >= 1.2), ('>=1.2x slower', lambda r: r <= 1 / 1.2)):
        print(f'{lab:10s}'[:10] + ''.join(
            f'{sum(test(get(m0, q, "pg", "exec_ms") / get(src, q, tag, "exec_ms")) for q in qs):10d}'
            for n, src, tag in members))
    print('same plan ' + ''.join(f'{sum(get(src, q, tag, "shape") == get(m0, q, "pg", "shape") for q in qs):10d}'
                                 for n, src, tag in members) + '   (plan shape = PG\'s)')

    print('\n== planning time (ms per query)')
    for n, src, tag in members:
        v = [get(src, q, tag, 'plan_ms') for q in qs]
        v = [x for x in v if x is not None]
        print(f'  {n:8s} geomean {gm(v):8.1f}   mean {st.mean(v):8.1f}')

    print('\n== score_complete (top join, best complete path vs C*): per-template mean')
    print('tmpl  ' + ''.join(f'{c:>12s}' for c in cfgs))
    smean = {c: {} for c in cfgs}
    for t in temps:
        line = f'{t:5s} '
        for c in cfgs:
            v = [get(mm, q, c, 'score_complete') for q in by_t[t]]
            v = [x for x in v if x is not None]
            smean[c][t] = st.mean(v) if v else float('nan')
            line += f'{smean[c][t]:12.5g}'
        print(line)
    print('AVG   ' + ''.join(f'{st.mean(smean[c].values()):12.5g}' for c in cfgs))
    print('\n== diversification (paper metric: per template (base - div) / base of the means, mean over templates)')
    for pair in args.div.split(','):
        b, d = pair.split(':')
        if b not in cfgs or d not in cfgs:
            continue
        imps = []
        line = ''
        for t in temps:
            x, y = smean[b][t], smean[d][t]
            imp = (x - y) / (x if x else 1.0)
            imps.append(imp)
            line += f' {t}:{imp:+.1%}'
        bt = sum(get(mm, q, d, 'score_complete') < get(mm, q, b, 'score_complete') * (1 - 1e-9) for q in qs
                 if get(mm, q, d, 'score_complete') is not None and get(mm, q, b, 'score_complete') is not None)
        wr = sum(get(mm, q, d, 'score_complete') > get(mm, q, b, 'score_complete') * (1 + 1e-9) for q in qs
                 if get(mm, q, d, 'score_complete') is not None and get(mm, q, b, 'score_complete') is not None)
        print(f'  {b} -> {d}: {st.mean(imps):+.1%}  (queries better {bt}, worse {wr})')
        print('   ' + line)


if __name__ == '__main__':
    main()
