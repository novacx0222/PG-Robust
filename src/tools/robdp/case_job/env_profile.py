"""Where the envelope rounds spend their time: macOS `sample` of a backend that plans one query over and over,
the samples under robust_envelope_rounds (or robust_envelope_replay) split by what they do.

    python3 env_profile.py --exp EXP --label NAME --pg m5 --conf PAPER.conf --names q1,q2,...
        [--seconds 10] [--env_config pen0] [--set_extra k=v,...] [--report]

Per query: a psql session sets --env_config (plus --set_extra), prints its backend pid and then runs the
EXPLAIN until --seconds have passed; `sample <pid> <seconds>` records its stacks meanwhile.  The call
graph is cut to the subtree of robust_envelope_rounds or _replay (the envelope pass; allpaths.c keeps them out of line
for this) and each sample goes to the category of its deepest frame that has one (CATEGORIES below;
deeper frames without one, such as palloc or a selectivity function, count for the category above them).
So a final_cost_hashjoin under create_hashjoin_path counts as 'cost_final', the rest of
create_hashjoin_path as 'construct'.

EXP/profile/<label>/<query>.sample.txt (raw), <query>.json (counts), report.md (per query and summed: the
share of each category in the rounds, the rounds' share of the sampled planning, the top functions by
self samples per category).  Categories, grouped by what the stage-2 plan can share across scenarios:
  per pair, once with the loop interchange:  pairs, buildrel, joinctx (the join's context and querylets,
                                             now built anew in every round)
  once per group of scenarios (2a):          joinpath, construct
  once per group with vector costs (2b):     cost_initial, cost_final, cost_other
  per scenario in any case:                  precheck, add_path, robust, finish, round_setup, other
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import gen_plans  # noqa: E402
import m1m3  # noqa: E402
import plan_hints  # noqa: E402

CATEGORIES = {
    # enumeration of join pairs and their relations
    'join_search_one_level': 'pairs', 'make_rels_by_clause_joins': 'pairs',
    'make_rels_by_clauseless_joins': 'pairs', 'make_join_rel': 'pairs', 'join_is_legal': 'pairs',
    'have_join_order_restriction': 'pairs', 'have_relevant_joinclause': 'pairs',
    'populate_joinrel_with_paths': 'pairs', 'replay_join_rel': 'pairs', 'build_join_rel': 'buildrel',
    'set_joinrel_size_estimates': 'buildrel',
    # PostgreSQL's choice of candidates (joinpath.c), and the paths built
    'add_paths_to_joinrel': 'joinpath',
    'create_nestloop_path': 'construct', 'create_mergejoin_path': 'construct',
    'create_hashjoin_path': 'construct', 'create_sort_path': 'construct',
    'create_incremental_sort_path': 'construct', 'create_material_path': 'construct',
    'create_memoize_path': 'construct', 'create_unique_path': 'construct',
    'get_joinrel_parampathinfo': 'construct', 'build_join_pathkeys': 'construct',
    'robust_cost_join_context': 'joinctx', 'robust_join_querylets_ec': 'joinctx',
    'touched_querylets': 'construct',
    # the cost functions
    'initial_cost_nestloop': 'cost_initial', 'initial_cost_mergejoin': 'cost_initial',
    'initial_cost_hashjoin': 'cost_initial',
    'final_cost_nestloop': 'cost_final', 'final_cost_mergejoin': 'cost_final',
    'final_cost_hashjoin': 'cost_final',
    'cost_sort': 'cost_other', 'cost_incremental_sort': 'cost_other', 'cost_material': 'cost_other',
    'cost_memoize_rescan': 'cost_other', 'cost_rescan': 'cost_other', 'cost_gather': 'cost_other',
    'cost_gather_merge': 'cost_other', 'cost_qual_eval': 'cost_other',
    # per scenario: pruning, RobDP's bookkeeping, a relation's end, the round itself
    'add_path_precheck': 'precheck', 'add_partial_path_precheck': 'precheck',
    'add_path': 'add_path', 'add_partial_path': 'add_path',
    'robust_cost_add_path': 'robust',
    'robust_search_finish_rel': 'finish', 'generate_useful_gather_paths': 'finish',
    'generate_gather_paths': 'finish', 'set_cheapest': 'finish', 'robust_round_record': 'finish',
    'generate_partitionwise_join_paths': 'finish',
    'robust_round_begin': 'round_setup', 'robust_round_end': 'round_setup', 'MemoryContextDelete': 'round_setup',
    'robust_search_replay_reset': 'round_setup',
}
GROUPS = [('per pair (interchange)', ('pairs', 'buildrel', 'joinctx')),
          ('per group: enumerate/build (2a)', ('joinpath', 'construct')),
          ('per group: vector cost (2b)', ('cost_initial', 'cost_final', 'cost_other')),
          ('per scenario', ('precheck', 'add_path', 'robust', 'finish', 'round_setup', 'other'))]
ORDER = [c for _, cs in GROUPS for c in cs]
ROOT_FNS = ('robust_envelope_rounds', 'robust_envelope_replay')
PLAN_FN = 'standard_planner'

LINE = re.compile(r'^([ +!:|]*)(\d+) (.*)$')


def parse_tree(path):
    """sample's call graph -> list of (depth, count, function name), in order"""
    out, on = [], False
    for line in open(path, errors='replace'):
        if line.startswith('Call graph:'):
            on = True
            continue
        if not on:
            continue
        if not line.strip():
            if out:
                break
            continue
        m = LINE.match(line.rstrip('\n'))
        if not m:
            continue
        depth = len(m.group(1))
        name = m.group(3).split('  (in ')[0].strip()
        out.append((depth, int(m.group(2)), name))
    return out


def analyze(nodes):
    """counts per category under ROOT_FNS, the samples under ROOT_FNS and under PLAN_FN, self samples per
    (category, function)"""
    cats, selfs, vias = {}, {}, {}
    total_root = total_plan = 0
    # (depth, count, name, category or None if outside ROOT_FNS, child sum, via: the frame right below the
    # nearest anchor, or the anchor itself)
    stack = []
    def close(upto):
        while stack and stack[-1][0] >= upto:
            d, c, n, cat, kids, via = stack.pop()
            if cat is not None:
                own = c - kids
                cats[cat] = cats.get(cat, 0) + own
                selfs[(cat, n)] = selfs.get((cat, n), 0) + own
                vias[(cat, via)] = vias.get((cat, via), 0) + own
    for depth, count, name in nodes:
        close(depth)
        parent = stack[-1] if stack else None
        if parent is not None:
            stack[-1] = parent[:4] + (parent[4] + count,) + parent[5:]
        in_root = parent is not None and parent[3] is not None
        via = name
        if name in ROOT_FNS and not in_root:
            total_root += count
            cat = 'other'
        elif in_root:
            cat = CATEGORIES.get(name, parent[3])
            if name not in CATEGORIES:
                via = name if parent[5] == parent[2] else parent[5]
        else:
            cat = None
        if name == PLAN_FN and not any(s[2] == PLAN_FN for s in stack):
            total_plan += count
        stack.append((depth, count, name, cat, 0, via))
    close(-1)
    return cats, selfs, vias, total_root, total_plan


def profile(args, mode, queries, d):
    a, srv, _ = gen_plans.start(args, mode)
    for t, q, sql in queries:
        prof = f'{args.profiles}/{args.workload}/{t}'
        sets = "SET max_parallel_workers_per_gather = %s;\n" % a.par
        sets += ''.join("SET %s = '%s';\n" % tuple(x.split('=', 1)) for x in a.base_gucs.split(',') if x)
        sets += bench.tag_sets(mode, args.env_config, prof, a)
        sets += ''.join("SET %s = '%s';\n" % tuple(x.split('=', 1)) for x in args.set_extra.split(',') if x)
        explain = "EXPLAIN (SUMMARY, FORMAT JSON) %s;\n" % sql.rstrip().rstrip(';')
        # a DO block would plan it as a nested query: repeat the statement in the script instead, enough
        # times for --seconds (timed once first)
        b = m1m3.INSTALL[mode]
        cmd = [f'{b}/psql', '-h', a.host, '-p', str(a.port), '-U', a.user, '-X', '-q', '-At', '-d', a.db]
        t0 = time.time()
        r = subprocess.run(cmd, input=sets + explain, capture_output=True, text=True)
        if r.returncode != 0 or not r.stdout.strip():
            print(f'{q}: ERROR {r.stderr[-300:]}')
            continue
        one = max(time.time() - t0, 0.01)
        reps = int(args.seconds * 1.5 / one) + 5
        # the script from a file and its output to /dev/null but the pid (\o): with pipes, psql would block
        # writing results nobody reads while this process blocks writing the script
        script_f, pid_f = f'{d}/{q}.script.sql', f'{d}/{q}.pid'
        if os.path.exists(pid_f):
            os.remove(pid_f)
        with open(script_f, 'w') as f:
            f.write(sets + f"\\o {pid_f}\nSELECT pg_backend_pid();\n\\o /dev/null\nSELECT pg_sleep(0.5);\n"
                    + explain * reps)
        p = subprocess.Popen(cmd + ['-f', script_f], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        pid = None
        for _ in range(200):
            if os.path.exists(pid_f) and open(pid_f).read().strip():
                pid = int(open(pid_f).read().strip())
                break
            time.sleep(0.05)
        if pid is None:
            p.kill()
            print(f'{q}: no backend pid')
            continue
        out = f'{d}/{q}.sample.txt'
        subprocess.run(['sample', str(pid), str(args.seconds), '-mayDie', '-file', out],
                       capture_output=True, text=True)
        p.kill()
        p.wait()
        os.remove(script_f)
        nodes = parse_tree(out)
        cats, selfs, vias, root, plan = analyze(nodes)
        top = sorted(selfs.items(), key=lambda kv: -kv[1])[:80]
        topv = sorted(vias.items(), key=lambda kv: -kv[1])[:80]
        res = dict(query=q, template=t, one_run_s=round(one, 3), reps=reps, rounds=root, planning=plan,
                   categories=cats, top=[[c, n, v] for (c, n), v in top],
                   via=[[c, n, v] for (c, n), v in topv])
        with open(f'{d}/{q}.json', 'w') as f:
            json.dump(res, f, indent=1)
        print(f'{q}: {root} samples in the rounds, {plan} in planning; '
              + ', '.join(f'{c} {100 * cats.get(c, 0) / max(root, 1):.0f}%' for c in ORDER if cats.get(c)),
              flush=True)


def report(d, names):
    rs = [json.load(open(f'{d}/{q}.json')) for q in names if os.path.exists(f'{d}/{q}.json')]
    if not rs:
        return
    head = '| category | ' + ' | '.join(r['query'] for r in rs) + ' | sum |'
    lines = ['Share of the samples in robust_envelope_rounds, %.', '', head,
             '|---' * (len(rs) + 2) + '|']
    tot = {}
    for r in rs:
        for c, v in r['categories'].items():
            tot[c] = tot.get(c, 0) + v
    troot = sum(r['rounds'] for r in rs)
    for g, cs in GROUPS:
        for c in cs:
            vals = [100 * r['categories'].get(c, 0) / max(r['rounds'], 1) for r in rs]
            lines.append(f'| {c} | ' + ' | '.join(f'{v:.1f}' for v in vals) +
                         f' | {100 * tot.get(c, 0) / max(troot, 1):.1f} |')
        vals = [100 * sum(r['categories'].get(c, 0) for c in cs) / max(r['rounds'], 1) for r in rs]
        lines.append(f'| **{g}** | ' + ' | '.join(f'**{v:.1f}**' for v in vals) +
                     f' | **{100 * sum(tot.get(c, 0) for c in cs) / max(troot, 1):.1f}** |')
    vals = [100 * r['rounds'] / max(r['planning'], 1) for r in rs]
    tplan = sum(r['planning'] for r in rs)
    lines.append('| rounds / planning | ' + ' | '.join(f'{v:.1f}' for v in vals) +
                 f' | {100 * troot / max(tplan, 1):.1f} |')
    lines.append('| samples in the rounds | ' + ' | '.join(str(r['rounds']) for r in rs) + f' | {troot} |')
    lines.append('')
    lines.append('Top functions by self samples (all queries), per category:')
    agg = {}
    for r in rs:
        for c, n, v in r['top']:
            agg[(c, n)] = agg.get((c, n), 0) + v
    for c in ORDER:
        items = sorted(((n, v) for (cc, n), v in agg.items() if cc == c), key=lambda x: -x[1])[:6]
        if items:
            lines.append(f'- {c}: ' + ', '.join(f'{n} {100 * v / max(troot, 1):.1f}%' for n, v in items))
    lines.append('')
    lines.append('By the frame right below the category\'s anchor (inclusive of what it calls without an anchor):')
    aggv = {}
    for r in rs:
        for c, n, v in r.get('via', []):
            aggv[(c, n)] = aggv.get((c, n), 0) + v
    for c in ORDER:
        items = sorted(((n, v) for (cc, n), v in aggv.items() if cc == c), key=lambda x: -x[1])[:8]
        if items and sum(v for _, v in items) > 0.01 * troot:
            lines.append(f'- {c}: ' + ', '.join(f'{n} {100 * v / max(troot, 1):.1f}%' for n, v in items))
    text = '\n'.join(lines)
    print(text)
    with open(f'{d}/report.md', 'w') as f:
        f.write(text + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen_plans.add_args(ap, out=False)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--names', required=True, help='query names, e.g. 22-0_testing_0,...')
    ap.add_argument('--seconds', type=int, default=10)
    ap.add_argument('--env_config', default='pen0')
    ap.add_argument('--set_extra', default='', help='more SETs, k=v,...')
    ap.add_argument('--report', action='store_true')
    args = ap.parse_args()
    args.configs = args.env_config
    modes = gen_plans.finish_args(args, args.exp)
    mode = modes[0]
    if not plan_hints.tag_needs_envelope(mode, args.env_config):
        sys.exit(f'--env_config {args.env_config} does not run the envelope rounds')
    names = [x for x in args.names.split(',') if x]
    d = os.path.join(args.out_root, 'profile', args.label)
    os.makedirs(d, exist_ok=True)
    if not args.report:
        args.per = 200
        found = []
        for q in names:
            t = q.split('_')[0]
            qs = dict(bench.queries_for(args, t))
            if q not in qs:
                sys.exit(f'{q}: not among the test queries of {t}')
            found.append((t, q, qs[q]))
        profile(args, mode, found, d)
    report(d, names)


if __name__ == '__main__':
    main()
