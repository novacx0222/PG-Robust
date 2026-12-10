"""Warm, repeated execution of a plan_collect.py experiment's plans, natively (no pg_hint_plan).

    python3 dsb_m7_exec.py --exp EXP --pg m7 --bin <m7 bin> [plan_collect.py's conf / query / server
        options] [--configs ec,ep,ec_8ec,ep_8ep] [--warmup 1] [--repeat 3]

plan_collect.py's one EXPLAIN ANALYZE per plan (--analyze) runs right after a server restart, m0 first:
a cold cache.  Here the server is started once with the --pg binaries and EXP/conf/<pg>.conf (the paper's
conf, as plan_collect.py), and for every query, member by member (m0's PostgreSQL plan = tag pg with no
robust settings on the same binary, then each --configs tag with exactly plan_collect.py's SETs):
--warmup EXPLAIN ANALYZE runs, then --repeat timed ones; exec_ms = their median.  Each run's plan shape
is compared with the one in EXP/plans/<mode>/hints.jsonl (shape_ok): the plan executed is the plan
collected.  Results: EXP/exec_native.jsonl, one line per query (a rerun skips the queries done).

The m0 plans come from the same binary with robust planning off.  That is PostgreSQL's planner only
when the binary's planner without enable_rows_dist is stock (true for m7: its pg plans = m0's).
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.expanduser('~/RobDP/PG-Robust-v2-tie/src/tools/robdp/case_job'))
import argparse  # noqa: E402

import bench  # noqa: E402
import gen_plans  # noqa: E402
import plan_hints  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen_plans.add_args(ap, out=False)
    ap.add_argument('--exp', required=True)
    args = ap.parse_args()
    modes = gen_plans.finish_args(args, args.exp)
    if len(modes) != 1:
        sys.exit('--pg: one robust mode (e.g. m7)')
    mode = modes[0]
    exp = args.out_root
    collected = {'pg': plan_hints.load_last(f'{exp}/plans/m0')}
    collected[mode] = plan_hints.load_last(f'{exp}/plans/{mode}')
    tags = ['pg'] + args.configs.split(',')
    out = f'{exp}/exec_native.jsonl'
    done = set()
    if os.path.exists(out):
        done = {json.loads(x)['query'] for x in open(out) if x.strip()}
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    work = [(t, bench.queries_for(args, t)) for t in temps]
    total = sum(len(qs) for _, qs in work)
    print(f'{total} queries, {len(done)} done; members {",".join(tags)}; warmup {args.warmup}, repeat {args.repeat}',
          flush=True)
    a, srv, _ = gen_plans.start(args, mode)
    f = open(out, 'a')
    t0, n = time.time(), 0
    for t, qs in work:
        prof = f'{args.profiles}/{args.workload}/{t}'
        for name, sql in qs:
            if name in done:
                continue
            row = dict(query=name, template=t)
            for tag in tags:
                src = 'm0' if tag == 'pg' else mode
                want = collected['pg' if tag == 'pg' else mode].get(f'{src}|{name}', {}).get(tag)
                want = plan_hints.unpack_row({tag: want})[tag] if isinstance(want, dict) else None
                sets = bench.tag_sets(src, tag, prof, a)
                try:
                    for _ in range(args.warmup):
                        srv.explain(sql, sets, True)
                    runs, ok = [], True
                    for _ in range(args.repeat):
                        p = srv.explain(sql, sets, True)
                        if p is None:
                            raise RuntimeError(f'timeout {args.timeout}')
                        runs.append(p['Execution Time'])
                        if want and plan_hints.describe(p)['shape'] != want.get('shape'):
                            ok = False
                    row[tag] = dict(exec_ms=statistics.median(runs), runs=runs, shape_ok=ok if want else None)
                except Exception as e:  # noqa: BLE001
                    row[tag] = dict(error=str(e)[-300:])
            f.write(json.dumps(row) + '\n')
            f.flush()
            n += 1
            el = time.time() - t0
            print(f'{name:24s} {len(done) + n}/{total} ETA {el / n * (total - len(done) - n) / 60:5.1f} min | '
                  + ' | '.join(f"{g} {row[g].get('exec_ms', float('nan')):.1f}"
                               + ('' if row[g].get('shape_ok') in (True, None) else ' SHAPE!')
                               + (' ERR' if 'error' in row[g] else '') for g in tags), flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min: {out}')


if __name__ == '__main__':
    main()
