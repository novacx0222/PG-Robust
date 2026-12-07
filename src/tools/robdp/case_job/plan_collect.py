"""Step 2 of 3: plans and scores of the chosen planners / configurations, gathered into one
library of distinct plans (EXP/library.json).

    python3 plan_collect.py --exp EXP --pg m5 --conf PAPER.conf --profiles DIR
        --configs cost0,pen0,pen8,prob0 [--templates 1,2,...] [--skip 29] [--per 200]
        [--plan_repeat 3] [--parallel 4] [--set k=v,...] [--no_envelopes] [--status]
    python3 plan_collect.py --exp EXP --pg m0 --conf PAPER.conf ...      # the stock plans (tag pg)
    python3 plan_collect.py --exp EXP --library_only                       # rebuild library.json

Plans: gen_plans.py / plan_hints.py's collection into EXP/plans/<pg>/ (hints.jsonl, plans/,
scores/, notes.md), on the server started with EXP/conf/<pg>.conf.  For m5 (and m6, which
loads m5's envelope files: env_collect.ENV_SOURCE), every
configuration that runs the envelope rounds (pen*, prob0, mix8) loads them from step 1's
file (EXP/envelopes/m5/<template>/<query>.jsonl) instead: the same plan and score, without
the rounds' time.  Before: the envelope settings (meta.json) must be these settings, and
every query must have its envelope (else: run env_collect.py; --no_envelopes runs the
rounds).  Resumable as plan_hints.py: a rerun plans only the (query, tag) pairs not done
yet or failed, so more --configs / --templates / a larger --per can come later.

Library, EXP/library.json, rebuilt from every EXP/plans/<pg>/hints.jsonl after each run
(also --library_only), one dict:
  queries: {query: {template, envelope: {<pg>: {env_ms, entries}},
                    plans: {plan_id: {hint, hint_rows, hint_rows_div, core, shape, plan_file,
                                      members: {"<pg>.<tag>": {plan_ms, plan_ms_main, env_ms,
                                                envelope, plan_runs, stable, cost, workers,
                                                score, score_stable}}}}}}
  problems: [{mode, tag, query, error}], summary: counts.
A plan is one (query, hint, shape): the (pg, tag)s that picked it are its members, so each
distinct plan runs once in step 3 (plan_id is run_unique.py's task id).  plan_ms is the
planning time with the envelope: the measured one (plan_ms_main, with the envelope loaded)
plus the rounds' env_ms from step 1; score is the planner's score line (score_filename:
score, obj, score_complete / score_partial, top_used, ...).
After: per (pg, tag) planned / errors / missing of what was asked, and the library's counts.
--status: only those counts, no server.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import env_collect  # noqa: E402
import gen_plans  # noqa: E402
import m1m3  # noqa: E402
import plan_hints  # noqa: E402


def plan_id(query, hint, shp):
    """run_unique.py's task id of a (query, hint, shape)"""
    return hashlib.sha1(f"{query}\n{hint}\n{shp}\n{False}".encode()).hexdigest()[:16]


def plans_root(exp):
    return os.path.join(exp, 'plans')


def build_library(exp):
    """EXP/library.json from every EXP/plans/<pg>/hints.jsonl (the last line of each query)"""
    root = plans_root(exp)
    queries, problems = {}, []
    modes = sorted(m for m in os.listdir(root) if os.path.exists(f'{root}/{m}/hints.jsonl')) \
        if os.path.isdir(root) else []
    for mode in modes:
        env = env_collect.load_index(env_collect.env_dir(exp, mode))
        for name, row in plan_hints.load_last(f'{root}/{mode}').items():
            name = row['query']
            q = queries.setdefault(name, dict(template=row['template'], envelope={}, plans={}))
            e = env.get(name)
            if e and e.get('status') == 'ok':
                q['envelope'][mode] = dict(env_ms=e['env_ms'], entries=e['entries'])
            for tag, h in row.items():
                if not isinstance(h, dict):
                    continue
                if 'error' in h:
                    problems.append(dict(mode=mode, tag=tag, query=name, error=h['error'][-300:]))
                    continue
                pid = plan_id(name, h['hint'], h['shape'])
                p = q['plans'].setdefault(pid, dict(
                    hint=h['hint'], hint_rows=h.get('hint_rows'), hint_rows_div=h.get('hint_rows_div'),
                    core=h['core'], shape=h['shape'],
                    plan_file=f"plans/{mode}/plans/{row['template']}/{name}.{tag}.json", members={}))
                loaded = bool(h.get('envelope_file'))
                env_ms = (e or {}).get('env_ms') if loaded else None
                if loaded and env_ms is None:
                    problems.append(dict(mode=mode, tag=tag, query=name,
                                         error='envelope loaded, but no env_ms in the envelope index'))
                p['members'][f'{mode}.{tag}'] = dict(
                    plan_ms=h['plan_ms'] + (env_ms or 0.0), plan_ms_main=h['plan_ms'], env_ms=env_ms,
                    envelope=loaded, plan_runs=h.get('plan_runs'), stable=h.get('stable'), cost=h.get('cost'),
                    workers=h.get('workers'), score=h.get('score'), score_stable=h.get('score_stable'))
    members = collections.Counter(k for q in queries.values() for p in q['plans'].values() for k in p['members'])
    n_plans = sum(len(q['plans']) for q in queries.values())
    lib = dict(created=time.strftime('%F %T'), exp=exp, queries=queries, problems=problems,
               summary=dict(queries=len(queries), plans=n_plans, members=sum(members.values()),
                            per_member=dict(sorted(members.items())),
                            problems=dict(collections.Counter(f"{p['mode']}.{p['tag']}" for p in problems))))
    tmp = f'{exp}/library.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(lib, f)
    os.replace(tmp, f'{exp}/library.json')
    return lib


def print_library(lib, exp):
    s = lib['summary']
    print(f"library {exp}/library.json: {s['queries']} queries, {s['members']} (pg, tag) plans, "
          f"{s['plans']} distinct ({s['members'] - s['plans']} shared)")
    print('   per (pg, tag): ' + ', '.join(f'{k} {v}' for k, v in s['per_member'].items()))
    if s['problems']:
        print('   failed (pg, tag) plans: ' + ', '.join(f'{k} {v}' for k, v in s['problems'].items()))


def check_asked(args, modes, work):
    """per (pg, tag) of this command: planned ok / error / missing"""
    out = {}
    for mode in modes:
        last = plan_hints.load_last(f'{plans_root(args.out_root)}/{mode}')
        for tag in plan_hints.tags_of(mode, args):
            c = out.setdefault(f'{mode}.{tag}', [0, 0, 0])
            for _, qs in work:
                for name, _ in qs:
                    h = (last.get(f'{mode}|{name}') or {}).get(tag)
                    c[0 if isinstance(h, dict) and 'error' not in h else 1 if isinstance(h, dict) else 2] += 1
    return out


def print_asked(st, title):
    print(f'{title}: ' + ', '.join(f'{k} {a} ok / {b} err / {c} todo' for k, (a, b, c) in st.items()))
    return all(b == 0 and c == 0 for b, c in ((v[1], v[2]) for v in st.values()))


def check_envelopes(args, mode, work):
    """the envelope directory has these settings and every query's envelope; returns the directory"""
    d = env_collect.env_dir(args.out_root, mode)
    env_collect.check_meta(d, env_collect.fingerprint(args, mode), write=False)
    idx = env_collect.load_index(d)
    missing = [name for _, qs in work for name, _ in qs if not env_collect.is_done(d, idx.get(name))]
    if missing:
        sys.exit(f'{len(missing)} queries have no envelope in {d} (e.g. {", ".join(missing[:5])}): run '
                 'env_collect.py with the same --templates / --per first (or --no_envelopes: run the rounds)')
    return d


def main():
    if '--library_only' in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument('--library_only', action='store_true')
        ap.add_argument('--exp', required=True)
        a = ap.parse_args()
        exp = os.path.abspath(os.path.expanduser(a.exp))
        print_library(build_library(exp), exp)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen_plans.add_args(ap, out=False)
    ap.add_argument('--exp', required=True, help='experiment directory (plans go to EXP/plans/<pg>/)')
    ap.add_argument('--plan_repeat', type=int, default=3, help='EXPLAIN runs per tag; planning time = their median')
    ap.add_argument('--analyze', action='store_true', help='the first run is EXPLAIN ANALYZE (records exec_ms)')
    ap.add_argument('--keep_errors', action='store_true', help='a rerun skips failed (query, tag)s too')
    ap.add_argument('--no_envelopes', action='store_true', help='m5: run the envelope rounds, no files')
    ap.add_argument('--status', action='store_true', help='print what is done, no server')
    ap.add_argument('--library_only', action='store_true', help='only rebuild EXP/library.json')
    plan_hints.add_score_args(ap)
    args = ap.parse_args()
    modes = gen_plans.finish_args(args, args.exp)
    m1m3.exp_workload(args.out_root, args.workload, write=not args.status)
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    plan_hints.check_profiles(args, modes, temps)
    work = [(t, bench.queries_for(args, t)) for t in temps]
    for mode in modes:
        link = os.path.join(plans_root(args.out_root), mode)
        if os.path.islink(link) and not args.status:
            sys.exit(f'{link} is a link to {os.path.realpath(link)} (exp_fork.py: read-only, from the source '
                     f'experiment): plan {mode} there, or a new planner here')
    env_dirs = {}
    for mode in modes:
        if not args.no_envelopes and any(plan_hints.tag_needs_envelope(mode, g) for g in plan_hints.tags_of(mode, args)):
            env_dirs[mode] = check_envelopes(args, mode, work)
    before = check_asked(args, modes, work)
    complete = print_asked(before, '== before')
    if args.status:
        if os.path.exists(f'{args.out_root}/library.json'):
            print_library(json.load(open(f'{args.out_root}/library.json')), args.out_root)
        return
    t0 = time.time()
    if not complete:
        for mode in modes:
            a, srv, _ = gen_plans.start(args, mode)
            a.out = os.path.join(plans_root(args.out_root), '{mode}')
            a.envelope_dir = env_dirs.get(mode)
            if a.envelope_dir:
                print(f'   {mode}: envelopes from {a.envelope_dir}')
            plan_hints.collect(a)
    after = check_asked(args, modes, work)
    if not print_asked(after, f'== after ({(time.time() - t0) / 3600:.2f} h)'):
        print('   not complete: rerun the same command (it plans the failed and missing ones)')
    print_library(build_library(args.out_root), args.out_root)


if __name__ == '__main__':
    main()
