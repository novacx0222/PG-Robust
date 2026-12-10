"""m1m3 --out of a DSB run: exec speedup of each configuration over m0's PostgreSQL plan, and the K0 -> K8
score change (score_complete).  python3 dsb_report.py RES.json [MODE (default m7)] [CONFIGS (default ep,ep_8ep,ec,ec_8ec)]"""
import json, math, statistics as st, collections, sys
res = json.load(open(sys.argv[1]))['rows']
MODE = sys.argv[2] if len(sys.argv) > 2 else 'm7'
CFG = (sys.argv[3] if len(sys.argv) > 3 else 'ep,ep_8ep,ec,ec_8ec').split(',')
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')
q = sorted({k.split('|')[1] for k in res})
tmpl = lambda n: n.split('_')[0]
m0 = {n: res[f'm0|{n}']['pg'] for n in q if f'm0|{n}' in res}
m7 = {n: res[f'{MODE}|{n}'] for n in q if f'{MODE}|{n}' in res}
both = [n for n in q if n in m0 and n in m7 and 'ms' in m0[n]]
print(f'{len(both)} queries')
# noise: same plan as m0 (m7.pg = PG plan again), ratio of times
same = [n for n in both if m7[n]['pg'].get('shape') == m0[n].get('shape')]
r = [m0[n]['ms'] / m7[n]['pg']['ms'] for n in same]
print(f"noise: m7.pg has m0's plan in {len(same)}/{len(both)}; m0/m7.pg time geomean {gm(r):.3f}, "
      f"5-95% {sorted(r)[len(r)//20]:.2f}-{sorted(r)[-len(r)//20-1]:.2f}")
print('\n== exec vs m0 (speedup = m0 / config, >1 faster)')
print(f"{'tmpl':6s}{'n':>4s}{'m0 s':>8s}" + ''.join(f'{c+" gm":>11s}{c+" s":>10s}' for c in CFG))
temps = sorted({tmpl(n) for n in both}) + ['ALL']
for t in temps:
    ns = [n for n in both if t == 'ALL' or tmpl(n) == t]
    line = f"{t:6s}{len(ns):4d}{sum(m0[n]['ms'] for n in ns)/1e3:8.2f}"
    for c in CFG:
        ok = [n for n in ns if 'ms' in m7[n].get(c, {}) and math.isfinite(m7[n][c]['ms'])]
        line += f"{gm([m0[n]['ms']/m7[n][c]['ms'] for n in ok]):11.2f}{sum(m7[n][c]['ms'] for n in ok)/1e3:10.2f}"
    print(line)
print('\n== planning time (ms per query: geomean, mean; m0 = PostgreSQL)')
pl = [m0[n]['plan_ms'] for n in both]
print(f"  {'m0':7s} {gm(pl):8.1f} {st.mean(pl):8.1f}")
for c in CFG:
    pl = [m7[n][c]['plan_ms'] for n in both if 'plan_ms' in m7[n].get(c, {})]
    print(f"  {c:7s} {gm(pl):8.1f} {st.mean(pl):8.1f}")
print('\nwin/loss vs m0 (>=1.2x faster / >=1.2x slower / same plan shape as m0):')
for c in CFG:
    rr = [m0[n]['ms'] / m7[n][c]['ms'] for n in both]
    sp = sum(m7[n][c]['shape'] == m0[n]['shape'] for n in both)
    print(f"  {c:7s} faster {sum(x>=1.2 for x in rr):3d}  slower {sum(x<=1/1.2 for x in rr):3d}  same plan {sp:3d}  "
          f"worst {min(rr):.2f}x ({min(both, key=lambda n: m0[n]['ms']/m7[n][c]['ms'])})")
print('\n== +div: score_complete (top join best complete path vs C*), K0 -> K8')
for a, b, name in [(a, b, n) for a, b, n in (('ep', 'ep_8ep', 'E[penalty]'), ('ec', 'ec_8ec', 'E[cost]'))
                   if a in CFG and b in CFG]:
    print(f'-- {a} -> {b} ({name})')
    print(f"{'tmpl':6s}{'n':>4s}{'mean K0':>12s}{'mean K8':>12s}{'reduction':>10s}{'better':>8s}{'equal':>7s}{'worse':>7s}")
    for t in temps:
        ns = [n for n in both if (t == 'ALL' or tmpl(n) == t) and m7[n][a].get('score_complete') is not None
              and m7[n][b].get('score_complete') is not None]
        x = [m7[n][a]['score_complete'] for n in ns]; y = [m7[n][b]['score_complete'] for n in ns]
        mx, my = (st.mean(x), st.mean(y)) if ns else (float('nan'),) * 2
        red = (1 - my / mx) if mx else float('nan')
        bt = sum(yy < xx * (1 - 1e-9) for xx, yy in zip(x, y)); wr = sum(yy > xx * (1 + 1e-9) for xx, yy in zip(x, y))
        print(f"{t:6s}{len(ns):4d}{mx:12.5g}{my:12.5g}{red:10.1%}{bt:8d}{len(ns)-bt-wr:7d}{wr:7d}")
