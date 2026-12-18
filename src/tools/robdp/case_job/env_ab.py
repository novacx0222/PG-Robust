"""A/B gate for the envelope pass: two settings of one binary must give the same envelope, bit for bit,
and how long each takes.

    python3 env_ab.py --exp EXP --label NAME --pg m5 --conf PAPER.conf [--templates 1,2,...] [--per 10]
        [--a k=v,...] [--b k=v,...] [--check_b] [--timing 3] [--env_config pen0] [--report]

Sides A and B are GUC settings on top of --env_config (any configuration that runs the envelope rounds:
the rounds select nothing, so the envelope does not depend on it), e.g. --a robust_round_order=rounds
--b robust_round_order=replay.  --check_b also sets robust_debug_check_rounds = on for B: the
planner runs the rounds after B's order and stops with an ERROR on any C*(U, s) that differs.

Per query, each run a new session (as the paper times planning):
  1. A and B once each with robust_envelope_save_file: the two files must be byte-identical (same_file),
     and the plans the same (shape and total cost, same_plan);
  2. --timing more runs of each side, alternating which side goes first, for the time.
Each EXPLAIN sets client_min_messages = debug1 and reads the planner's 'RobDP envelope:' lines (one per
join search that runs the rounds): the envelope pass's own time (env_ms, summed over the searches), the
relations recorded, and the memory of its rounds (mem_max: the most one round held; mem_sum: summed over
the rounds, what they would hold if all were kept at once, as a single search over all scenarios would;
peak: the most the envelope held at a round's end, its round and, with replay, round 0's memory).
With --check_b, B's line for the check's own rounds is kept apart (check_ms).

EXP/ab/<label>/results.jsonl: one line per query (resumable; the last line of a query counts); env files in
EXP/ab/<label>/env/<template>/<query>.{a,b}.jsonl, deleted when identical unless --keep_files.
--report: per template and in total, the medians and the B/A ratio of env_ms, memory, and the checks.
"""
import argparse
import filecmp
import json
import math
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import gen_plans  # noqa: E402
import plan_hints  # noqa: E402
from m1m3 import shape  # noqa: E402

LINE = re.compile(r'RobDP envelope: order (.+?), (\d+) rounds, (\d+) rels, ([0-9.]+) ms, '
                  r'round memory max (\d+) sum (\d+) bytes(?:, live max (\d+) sum (\d+) bytes)?'
                  r'(?:, peak (\d+) bytes)?')


def gucs(text):
    return ''.join("SET %s = '%s';\n" % tuple(x.split('=', 1)) for x in text.split(',') if x)


def explain(srv, sql, sets):
    """EXPLAIN (SUMMARY, FORMAT JSON) in a new session; returns (plan json, [envelope lines]) or raises"""
    a = srv.args
    pre = "SET max_parallel_workers_per_gather = %s;\n" % a.par + gucs(a.base_gucs)
    q = pre + sets + "SET client_min_messages = debug1;\nEXPLAIN (SUMMARY, FORMAT JSON) %s;\n" % \
        sql.rstrip().rstrip(';')
    r = srv.psql(q, timeout=3600)
    if not r.stdout.strip():
        raise RuntimeError(r.stderr[-800:])
    lines = [dict(order=m.group(1), rounds=int(m.group(2)), rels=int(m.group(3)), ms=float(m.group(4)),
                  mem_max=int(m.group(5)), mem_sum=int(m.group(6)),
                  live_max=int(m.group(7) or 0), live_sum=int(m.group(8) or 0), peak=int(m.group(9) or 0))
             for m in LINE.finditer(r.stderr)]
    return json.loads(r.stdout)[0], lines


def summarize(plan, lines):
    """(own lines, check lines) -> dict for one run"""
    own = [x for x in lines if not x['order'].endswith('(check)')]
    chk = [x for x in lines if x['order'].endswith('(check)')]
    d = dict(plan_ms=plan['Planning Time'], env_ms=round(sum(x['ms'] for x in own), 3),
             searches=len(own), rels=sum(x['rels'] for x in own),
             mem_max=max([x['mem_max'] for x in own], default=0), mem_sum=sum(x['mem_sum'] for x in own),
             live_max=max([x['live_max'] for x in own], default=0), live_sum=sum(x['live_sum'] for x in own),
             peak=max([x['peak'] for x in own], default=0))
    if chk:
        d['check_ms'] = round(sum(x['ms'] for x in chk), 3)
    return d


def med(xs):
    return statistics.median(xs) if xs else float('nan')


def load_results(path):
    res = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            res[r['query']] = r
    return res


def run(args, mode, work, d):
    a, srv, _ = gen_plans.start(args, mode)
    r = srv.psql("SELECT count(*) FROM pg_settings WHERE name IN ('robust_round_order', "
                 "'robust_debug_check_rounds', 'robust_envelope_save_file');")
    if r.returncode != 0 or r.stdout.strip() != '3':
        sys.exit(f'the {mode} binaries have no robust_round_order / robust_debug_check_rounds (stage 0 or later)')
    done = load_results(f'{d}/results.jsonl')
    todo = [(t, q, sql) for t, qs in work for q, sql in qs if done.get(q, {}).get('status') != 'ok']
    print(f'{len(todo)} queries to do', flush=True)
    out = bench.open_append(f'{d}/results.jsonl')
    side_sets = {'a': gucs(args.a), 'b': gucs(args.b) + ("SET robust_debug_check_rounds = 'on';\n"
                                                          if args.check_b else '')}
    t0 = time.time()
    for n, (t, q, sql) in enumerate(todo, 1):
        prof = f'{args.profiles}/{args.workload}/{t}'
        base = bench.tag_sets(mode, args.env_config, prof, a)
        rec = dict(query=q, template=t, a=dict(runs=[]), b=dict(runs=[]))
        os.makedirs(f'{d}/env/{t}', exist_ok=True)
        files = {s: f'{d}/env/{t}/{q}.{s}.jsonl' for s in 'ab'}
        try:
            shapes = {}
            for s in 'ab':
                if os.path.exists(files[s]):
                    os.remove(files[s])
                plan, lines = explain(srv, sql, base + side_sets[s] +
                                      f"SET robust_envelope_save_file = '{files[s]}';\n")
                rec[s]['save'] = summarize(plan, lines)
                shapes[s] = (shape(plan['Plan']), plan['Plan']['Total Cost'])
            have = [os.path.exists(files[s]) for s in 'ab']
            if have[0] != have[1]:
                rec['same_file'] = False
            elif not have[0]:
                rec['same_file'] = None     # no search ran the rounds
            else:
                rec['same_file'] = filecmp.cmp(files['a'], files['b'], shallow=False)
                rec['bytes'] = os.path.getsize(files['a'])
            rec['same_plan'] = shapes['a'] == shapes['b']
            if rec['same_file'] and not args.keep_files:
                for s in 'ab':
                    os.remove(files[s])
            for i in range(args.timing):
                for s in ('ab' if (i + n) % 2 == 0 else 'ba'):
                    plan, lines = explain(srv, sql, base + side_sets[s])
                    rec[s]['runs'].append(summarize(plan, lines))
            for s in 'ab':
                runs = rec[s]['runs'] or [rec[s]['save']]
                for k in ('env_ms', 'plan_ms', 'check_ms'):
                    xs = [x[k] for x in runs if k in x]
                    if xs:
                        rec[s][k] = round(med(xs), 3)
                for k in ('mem_max', 'mem_sum', 'live_max', 'live_sum', 'peak', 'rels', 'searches'):
                    rec[s][k] = rec[s]['save'].get(k, 0)
            rec['status'] = 'ok'
        except Exception as e:  # noqa: BLE001 (recorded per query)
            rec.update(status='error', error=str(e)[-800:])
        rec['at'] = time.strftime('%F %T')
        out.write(json.dumps(rec) + '\n')
        out.flush()
        el = time.time() - t0
        if rec['status'] == 'ok':
            what = (f"A {rec['a'].get('env_ms', 0):.0f}ms B {rec['b'].get('env_ms', 0):.0f}ms"
                    f" mem {rec['a']['mem_sum'] / 1e6:.0f}MB {rec['a']['rels']} rels"
                    + ('' if rec['same_file'] is not False else ' FILES DIFFER')
                    + ('' if rec['same_plan'] else ' PLANS DIFFER'))
        else:
            what = f"ERR {rec['error'][-160:]!r}"
        print('%-20s %4d/%d %s | %s' % (q, n, len(todo), time.strftime('%H:%M:%S', time.gmtime(el)), what),
              flush=True)
    out.close()


def gmean(xs):
    xs = [x for x in xs if x > 0 and not math.isnan(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def report(d, work):
    res = load_results(f'{d}/results.jsonl')
    rows, tot = [], []
    order = [t for t, _ in work]
    by_t = {}
    for r in res.values():
        by_t.setdefault(r['template'], []).append(r)
    lines = ['| template | n | ok | same file | same plan | A env ms (med) | B env ms (med) | B/A gmean | '
             'A plan ms (med) | B plan ms (med) | B/A plan gmean | env share A | '
             'peak MB A (med / max) | peak MB B (med / max) | live sum MB A (med / max) | check ms (med) |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']

    def row(name, rs):
        ok = [r for r in rs if r['status'] == 'ok']
        sf = sum(1 for r in ok if r['same_file'] is not False)
        sp = sum(1 for r in ok if r['same_plan'])
        ae, be = [r['a']['env_ms'] for r in ok], [r['b']['env_ms'] for r in ok]
        ap, bp = [r['a']['plan_ms'] for r in ok], [r['b']['plan_ms'] for r in ok]
        share = [r['a']['env_ms'] / r['a']['plan_ms'] for r in ok if r['a']['plan_ms'] > 0]
        pa = [r['a'].get('peak', 0) / 1e6 for r in ok]
        pb = [r['b'].get('peak', 0) / 1e6 for r in ok]
        ls = [r['a'].get('live_sum', 0) / 1e6 for r in ok]
        ck = [r['b']['check_ms'] for r in ok if 'check_ms' in r['b']]
        ratio = gmean([b / a for a, b in zip(ae, be) if a > 0])
        pratio = gmean([b / a for a, b in zip(ap, bp) if a > 0])
        return (f"| {name} | {len(rs)} | {len(ok)} | {sf} | {sp} | {med(ae):.1f} | {med(be):.1f} | {ratio:.3f} | "
                f"{med(ap):.1f} | {med(bp):.1f} | {pratio:.3f} | {med(share):.2f} | "
                f"{med(pa):.1f} / {max(pa, default=0):.1f} | {med(pb):.1f} / {max(pb, default=0):.1f} | "
                f"{med(ls):.1f} / {max(ls, default=0):.1f} | " + (f"{med(ck):.1f} |" if ck else "– |"))
    for t in order:
        if t in by_t:
            lines.append(row(t, by_t[t]))
            tot += by_t[t]
    lines.append(row('all', tot))
    ok = [r for r in tot if r['status'] == 'ok']
    lines.append('')
    lines.append(f"sums over {len(ok)} queries: A env {sum(r['a']['env_ms'] for r in ok) / 1000:.2f} s, "
                 f"B env {sum(r['b']['env_ms'] for r in ok) / 1000:.2f} s, "
                 f"A plan {sum(r['a']['plan_ms'] for r in ok) / 1000:.2f} s, "
                 f"B plan {sum(r['b']['plan_ms'] for r in ok) / 1000:.2f} s")
    bad = [r for r in tot if r['status'] != 'ok' or r['same_file'] is False or not r['same_plan']]
    for r in bad[:20]:
        lines.append(f"- {r['query']}: {r.get('error', '')[-300:] or ('files differ' if r['same_file'] is False else 'plans differ')}")
    text = '\n'.join(lines)
    print(text)
    with open(f'{d}/report.md', 'w') as f:
        f.write(text + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen_plans.add_args(ap, out=False)
    ap.add_argument('--exp', required=True, help='experiment directory (results in EXP/ab/<label>/)')
    ap.add_argument('--label', required=True)
    ap.add_argument('--a', default='robust_round_order=rounds', help='side A: k=v,...')
    ap.add_argument('--b', default='robust_round_order=rounds', help='side B: k=v,...')
    ap.add_argument('--check_b', action='store_true', help='robust_debug_check_rounds = on for side B')
    ap.add_argument('--timing', type=int, default=3, help='timed runs per side after the file run')
    ap.add_argument('--env_config', default='pen0')
    ap.add_argument('--keep_files', action='store_true')
    ap.add_argument('--report', action='store_true', help='only the report of what is done')
    args = ap.parse_args()
    args.configs = args.env_config
    modes = gen_plans.finish_args(args, args.exp)
    if len(modes) != 1:
        sys.exit('one --pg')
    mode = modes[0]
    if not plan_hints.tag_needs_envelope(mode, args.env_config):
        sys.exit(f'--env_config {args.env_config} does not run the envelope rounds')
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    work = [(t, bench.queries_for(args, t)) for t in temps]
    d = os.path.join(args.out_root, 'ab', args.label)
    os.makedirs(d, exist_ok=True)
    if not args.report:
        with open(f'{d}/args.json', 'a') as f:
            f.write(json.dumps(dict(at=time.strftime('%F %T'), argv=sys.argv)) + '\n')
        plan_hints.check_profiles(args, modes, temps)
        run(args, mode, work, d)
    report(d, work)


if __name__ == '__main__':
    main()
