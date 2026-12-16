"""Which plan nodes m2/m7 models per scenario on DSB (experiments/dsb/DSB_PLAN.md section 11).

    dsb_nodes.py [--templates spj|mb|all|013,023,...] [--port 55504] [--extra_gucs a=b,...]

Per template, one query (SPJ: <t>_testing_200_0 from the staged PAR2QO SQL; multi-block:
queries-mb/<t>/query_0.sql, 039: its second statement) is planned twice by the running server:
  1. robust_dump_qlets: the querylets (key, level);
  2. with a synthetic profile for every key (points with multipliers 2 and 1/2, so that every
     querylet varies) and robust_debug_dump: the "path" events.
It reports, per template: the querylet levels, the paths by status (const / replay / unsupported /
mismatch / nocontext) and type, grouping paths whose groups are 'frozen', semi-join factors kept at
the point ('semi_frozen'), and which relations (base, subquery, CTE ...) got row vectors that vary.
Needs a server with robust_dump_qlets (dev/dsb_dump_qlets or later).
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.environ.get('ROBDP_HOME', os.path.expanduser('~/RobDP'))
SPJ = ['013', '018', '019', '025', '027', '040', '050', '072', '084', '085', '091', '099', '100']
# All 22 multi-block templates of DSB's query_templates_pg/multi_block_queries.  MB_PAPER: the 15
# that appear in the paper's per-block tables (18-20, which omit blocks without improvement).
# Per-template notes (experiments/dsb/RUN_M7B.md, "多块实验前必读"):
# - 064 IS SLOW TO PLAN.  Its cross_sales CTE joins 18 relations in one block.  With geqo = off (as all
#   these tools and m1m3.py set) PostgreSQL and RobDP run a full DP over them: stock plans one 064 query
#   in ~2 s, m7/m7b (ep, 20 samples, 2 bins) in ~60 s, the qlet dump in ~48 s (backend ~750 MB).
#   statement_timeout includes planning.  Turning geqo on is no way out: GEQO then plans that block and
#   RobDP's join search does not run.
# - 081: only 95 of its 200 test queries are distinct and not training queries (42 distinct of 50
#   training).  plan_collect.py (the DSB experiments) keeps them all; m1m3.py would skip the others.
# - 039: the second sub-template (39b) only, as the paper.
MB = ['001', '010', '014', '023', '030', '031', '032', '038', '039', '054', '058', '059', '064', '065',
      '069', '075', '080', '081', '083', '087', '092', '094']
MB_PAPER = ['010', '014', '023', '030', '031', '038', '039', '054', '058', '075', '080', '083', '087', '092',
            '094']
ROBUST = """SET enable_rows_dist = on; SET error_sample_count = 20; SET error_bin_count = 1;
SET error_sample_seed = 42; SET error_sample_kde_bandwidth = 0; SET robust_search = on;
SET robust_select = on; SET robust_final_path_limit = 1; SET robust_dominance = off;
SET robust_penalty_tau = 0.2; SET robust_envelope = on; SET add_path_limit = 1;
SET retain_path_limit = 0; SET main_objective_id = 1; SET retain_strategy_id = 0;
SET geqo = off; SET enable_bitmapscan = off; SET max_parallel_workers_per_gather = 4;
"""


def psql(args, sql):
    p = subprocess.run([args.psql, '-X', '-q', '-At', '-h', '/tmp', '-p', str(args.port), '-U', 'postgres',
                        '-d', args.db], input=sql, capture_output=True, text=True)
    return p.stdout, p.stderr, p.returncode


def events(err):
    for line in err.splitlines():
        i = line.find('ROBDP {')
        if i >= 0:
            yield json.loads(line[i + 6:])


def query_of(t):
    if t in SPJ:
        f = f'{ROOT}/data/dsb-ep/queries/{t}-0_gaussian/raw_data/{t}-0_testing.json'
        return json.load(open(f))[f'{t}_testing_200_0']
    stmts = [s.strip() for s in open(f'{ROOT}/data/dsb/queries-mb/{t}/query_0.sql').read().split(';')]
    stmts = [s for s in stmts if re.search(r'\bselect\b', s, re.I)]
    return stmts[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--templates', default='all')
    ap.add_argument('--port', default='55504')
    ap.add_argument('--db', default='dsb')
    ap.add_argument('--psql', default=f'{ROOT}/install/v2-release/bin/psql')
    ap.add_argument('--extra_gucs', default='')
    ap.add_argument('--json', help='write the per-template summary here')
    ap.add_argument('--block_files', action='store_true',
                    help='also write <key>@<block> profiles (other synthetic points), for robust_block_keys')
    args = ap.parse_args()
    ts = {'spj': SPJ, 'mb': MB, 'all': SPJ + MB}.get(args.templates) or args.templates.split(',')
    extra = ''.join("SET %s = '%s';\n" % tuple(x.split('=', 1)) for x in args.extra_gucs.split(',') if x)
    out = {}
    for t in ts:
        sql = query_of(t).rstrip(';')
        o, err, rc = psql(args, "SET enable_rows_dist = on; SET error_profile_path = ''; SET robust_dump_qlets = on;"
                                "SET geqo = off; SET client_min_messages = log;\nEXPLAIN " + sql + ';\n')
        if rc != 0:
            print(f'{t}: ERROR {err.strip()[-300:]}')
            continue
        keys, blocks = collections.Counter(), collections.Counter()
        for ev in events(err):
            if ev['ev'] == 'qlet':
                keys[(ev['level'], ev['key'])] += 1
                blocks[(ev.get('block', 'main'), ev['key'])] += 1
        prof = tempfile.mkdtemp(prefix=f'dsbnodes_{t}_')
        for _, k in keys:
            with open(f'{prof}/{k}.txt', 'w') as f:
                f.write('0.2 0.1\n0.05 0.1\n')
        if args.block_files:
            for b, k in blocks:
                with open(f'{prof}/{k}@{b}.txt', 'w') as f:
                    f.write('0.4 0.1\n0.02 0.1\n')
        o, err, rc = psql(args, ROBUST + extra + f"SET error_profile_path = '{prof}';\nSET robust_debug_dump = on;"
                                "SET client_min_messages = log;\nEXPLAIN (FORMAT JSON) " + sql + ';\n')
        if rc != 0:
            print(f'{t}: ERROR (robust) {err.strip()[-300:]}')
            continue
        st, typ, frozen, semi, rels = collections.Counter(), collections.Counter(), 0, 0, collections.Counter()
        draws = collections.Counter()
        for ev in events(err):
            if ev['ev'] == 'draw':
                draws['block' if '@' in ev['key'] else 'plain'] += 1
            if ev['ev'] == 'path' and ev.get('pass') != 'envelope':
                st[ev['status']] += 1
                if ev['status'] in ('unsupported', 'mismatch', 'nocontext'):
                    typ[(ev['type'], ev['status'], ev.get('upper'))] += 1
                if ev.get('groups') == 'frozen':
                    frozen += 1
                if ev.get('semi_frozen'):
                    semi += 1
            if ev['ev'] == 'rel':
                v = ev.get('rows')
                varies = isinstance(v, list) and len(set(v)) > 1
                rels[(ev.get('kind'), varies)] += 1
        plan = json.loads(o)[0]['Plan']
        nodes = collections.Counter()

        def walk(n):
            nodes[n['Node Type'] + (('/' + n['Join Type']) if 'Join Type' in n else '')
                  + (('/' + n['Strategy']) if 'Strategy' in n else '')] += 1
            for c in n.get('Plans', []):
                walk(c)
        walk(plan)
        levels = collections.Counter(l for l, _ in keys)
        dup = [k for k, n in collections.Counter(k for _, k in keys).items() if n > 1]
        nblocks = sorted({b for b, _ in blocks})
        out[t] = dict(levels=dict(levels), blocks=nblocks, draws=dict(draws),
                      keys_in_several_levels=dup, status=dict(st),
                      bad={f'{a}/{b}/{c}': n for (a, b, c), n in typ.items()}, groups_frozen=frozen,
                      semi_frozen=semi, rels={f'{k}{"" if v else "(point)"}': n for (k, v), n in rels.items()},
                      plan_nodes=dict(nodes))
        print(f"{t}: querylets by level {dict(levels)}, blocks {nblocks}, profile draws {dict(draws)}"
              + (f", same key in several levels {dup}" if dup else '')
              + f"\n    paths {dict(st)}" + (f" bad {out[t]['bad']}" if typ else '')
              + (f" groups frozen {frozen}" if frozen else '') + (f" semi_frozen {semi}" if semi else '')
              + f"\n    rels {out[t]['rels']}\n    plan {dict(nodes)}", flush=True)
    if args.json:
        json.dump(out, open(args.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
