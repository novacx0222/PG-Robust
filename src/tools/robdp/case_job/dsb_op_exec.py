"""One-pass (branch one-pass: PostgreSQL 16.2 whose rel->rows is the mean of the N-scenario row vector) on
the queries of a plan_collect.py experiment, planned and executed as dsb_m7_exec.py does.

    python3 dsb_op_exec.py --exp EXP --pg m0 --bin ~/RobDP/install/one-pass-release/bin
        [plan_collect.py's conf / query / server options] [--warmup 1] [--repeat 3] [--plan_repeat 3]

The server is (re)started once with the one-pass binaries and EXP/conf/m0.conf (the paper's conf, as
plan_collect.py).  Per query, two members on that binary:
  pg   robust off (enable_rows_dist off): PostgreSQL's plan; its shape is checked against EXP/plans/m0
       (pg_ok: the binary's stock planner is stock)
  op   enable_rows_dist on, error_sample_count --samples, error_bin_count --bins, error_sample_seed --seed,
       kde 0, error_profile_path = the template's profiles (as m7's configurations)
each: --plan_repeat EXPLAIN runs (plan_ms = median), then --warmup + --repeat EXPLAIN ANALYZE (exec_ms =
median of the repeats).  op's plan is compared with m7's ec / ec_8ec plans (same_as).
Results: EXP/onepass.jsonl, one line per query (a rerun skips the queries done).  dsb_m7_report.py and
dsb_xlsx.py add the column OP when the file is there.
"""
import argparse
import json
import os
import statistics
import sys
import time

# This directory's harness (plan_collect.py, gen_plans.py, bench.py, ... as PG-Robust-v2-tie's, and m1m3.py
# with mode m7b), not v2-tie's, which has no m7b.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import gen_plans  # noqa: E402
import plan_hints  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen_plans.add_args(ap, out=False)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--plan_repeat', type=int, default=3)
    args = ap.parse_args()
    modes = gen_plans.finish_args(args, args.exp)
    if modes != ['m0']:
        sys.exit('--pg m0 --bin <one-pass bin>')
    exp = args.out_root
    m0 = plan_hints.load_last(f'{exp}/plans/m0')
    m7 = plan_hints.load_last(f'{exp}/plans/m7') if os.path.exists(f'{exp}/plans/m7/hints.jsonl') else {}
    out = f'{exp}/onepass.jsonl'
    done = {json.loads(x)['query'] for x in open(out) if x.strip()} if os.path.exists(out) else set()
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    work = [(t, bench.queries_for(args, t)) for t in temps]
    total = sum(len(qs) for _, qs in work)
    print(f'{total} queries, {len(done)} done; warmup {args.warmup}, repeat {args.repeat}, plan_repeat '
          f'{args.plan_repeat}; samples {args.samples}, bins {args.bins}, seed {args.seed}', flush=True)
    a, srv, _ = gen_plans.start(args, 'm0')
    if srv.psql("SHOW enable_rows_dist;").returncode != 0:
        sys.exit(f'{args.bin}: no enable_rows_dist (not a one-pass / robust build)')
    f = open(out, 'a')
    t0, n = time.time(), 0
    for t, qs in work:
        prof = f'{args.profiles}/{args.workload}/{t}'
        op_sets = (f"SET enable_rows_dist = 'on'; SET error_sample_count = '{args.samples}'; "
                   f"SET error_bin_count = '{args.bins}'; SET error_sample_seed = '{args.seed}'; "
                   f"SET error_sample_kde_bandwidth = '0'; SET error_profile_path = '{prof}';\n")
        for name, sql in qs:
            if name in done:
                continue
            row = dict(query=name, template=t)
            for tag, sets in (('pg', "SET enable_rows_dist = 'off';\n"), ('op', op_sets)):
                try:
                    pl, shapes = [], set()
                    for _ in range(args.plan_repeat):
                        p = srv.explain(sql, sets, False)
                        pl.append(p['Planning Time'])
                        shapes.add(plan_hints.describe(p)['shape'])
                    for _ in range(args.warmup):
                        srv.explain(sql, sets, True)
                    runs = []
                    for _ in range(args.repeat):
                        p = srv.explain(sql, sets, True)
                        if p is None:
                            raise RuntimeError(f'timeout {args.timeout}')
                        runs.append(p['Execution Time'])
                        shapes.add(plan_hints.describe(p)['shape'])
                    shape = plan_hints.describe(p)['shape']
                    d = dict(plan_ms=statistics.median(pl), exec_ms=statistics.median(runs), runs=runs,
                             stable=len(shapes) == 1, shape=shape)
                    if tag == 'pg':
                        d['pg_ok'] = shape == (m0.get(f'm0|{name}', {}).get('pg') or {}).get('shape')
                    else:
                        r7 = m7.get(f'm7|{name}', {})
                        d['same_as'] = [g for g in ('pg', 'ec', 'ec_8ec', 'ep', 'ep_8ep')
                                        if shape == ((m0.get(f'm0|{name}', {}) if g == 'pg' else r7).get(g) or {}).get('shape')]
                    row[tag] = d
                except Exception as e:  # noqa: BLE001
                    row[tag] = dict(error=str(e)[-300:])
            f.write(json.dumps(row) + '\n')
            f.flush()
            n += 1
            el = time.time() - t0
            pg, op = row['pg'], row['op']
            print(f"{name:24s} {len(done) + n}/{total} ETA {el / n * (total - len(done) - n) / 60:5.1f} min | "
                  f"pg {pg.get('exec_ms', float('nan')):.1f}{'' if pg.get('pg_ok', True) else ' PG-SHAPE!'} | "
                  f"op {op.get('exec_ms', float('nan')):.1f} plan {op.get('plan_ms', float('nan')):.1f}ms "
                  f"= {','.join(op.get('same_as') or []) or '-'}" + (' ERR' if 'error' in op or 'error' in pg else ''),
                  flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min: {out}')


if __name__ == '__main__':
    main()
