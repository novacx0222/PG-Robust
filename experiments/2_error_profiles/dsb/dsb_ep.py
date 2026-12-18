"""DSB error profiles from m2's own querylets (experiments/dsb/DSB_PLAN.md S2).

    dsb_ep.py stage            copy PAR2QO's DSB SQL into <out>/queries/<t>-0_<w>/raw_data/
    dsb_ep.py dump             plan every training query with robust_dump_qlets: its querylets
    dsb_ep.py count            count(*) every distinct querylet SQL (resumable)
    dsb_ep.py write            <out>/m3/<w>/<t>-0/<key>.txt and <out>/m3/<w>/manifest.json
    dsb_ep.py all              stage, dump, count, write
    dsb_ep.py check            coverage: the querylets of test queries without a profile file

Templates: --templates spj (default: the 13 single-block ones, from PAR2QO's split), mb (the 15
multi-block ones, from dsqgen: <ROOT>/data/dsb/queries-mb/<t>/query_<i>.sql, i = 0..199 testing,
200..249 training, the last statement of a file), all, or a list.

A querylet is what m2 multiplies (robustrows.c): a base relation's restriction clauses
(key = alias) or the join clauses between two relations (key = "a=b", sorted).  The
server logs each one it looks up, with PostgreSQL's estimate sel_est and its clauses as
SQL (GUC robust_dump_qlets, needs the m2 build with that GUC).  So the querylets are
exactly the ones m2 meets -- clauses PostgreSQL derives (single-table ORs pulled out of
a join OR, equivalence-class clauses) included -- and sel_est is the very number m2
bins on, not an estimate of a rewritten query.  Only the truth is measured here:

    base   sel_true = |sigma_a(A)| / tuples(A)
    pair   sel_true = |sigma_a(A) join_c sigma_b(B)| / (|sigma_a(A)| * |sigma_b(B)|)

where sigma_x is x's base querylet in the same query (no restriction: tuples), and
tuples is the planner's rel->tuples, so that m2's rows in the scenario equal the true
counts (base: tuples * sel_est * m; inner join: o * i * jsel * m).  One profile line
"sel_true sel_est" per training query and distinct clause set: with equivalence classes,
a pair can be met with different subsets of its clauses (e.g. ss=sr with 3 or 2 of its
columns), each a point of its own, binned apart by sel_est.  A pair with an empty side
(|sigma_a(A)| = 0) has no point.

Multi-block queries (the m2 build with robust_block_keys): every query level PostgreSQL plans
on its own is a block -- "main", a CTE's name, a FROM subquery's alias, "sl<k>" for a sublink
planned as a SubPlan, nested as "x.sl1" (robust_block_begin) -- and the dump gives each
querylet's block.  A querylet is counted when all its relations are tables and its clauses
(and its sides' restrictions) have no Param or SubPlan: a correlated subquery's clause on the
outer row, or a comparison with an initplan's value, has no single truth.  `write` writes
each key's points from every block to <key>.txt (what m7 reads), and when the key is met in
two or more blocks of the template, each block's to <key>@<block>.txt too (what
robust_block_keys reads first).  A key met in one block only has no @-file, so
robust_block_keys draws it as m7 does (same file, same seed).

Statistics: run every step on the database the experiments use, with no ANALYZE in
between (sel_est depends on pg_statistic); `dump` records the pg_stats md5.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.environ.get('ROBDP_HOME', os.path.expanduser('~/RobDP'))
PAR2QO = f'{ROOT}/PG-PAR2QO/code/carver/dsb_cardrange_workload'
SPJ = ['013', '018', '019', '025', '027', '040', '050', '072', '084', '085', '091', '099', '100']
# All 22 multi-block templates of DSB's query_templates_pg/multi_block_queries.  MB_PAPER: the 15
# that appear in the paper's per-block tables (18-20, which omit blocks without improvement).
# Per-template notes (experiments/dsb/RUN_M7B.md, "read before the multi-block runs"):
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
MB_DIR = f'{ROOT}/data/dsb/queries-mb'
MB_TEST, MB_TRAIN = range(0, 200), range(200, 250)
FINGERPRINT = ("SELECT md5(string_agg(tablename || '.' || attname || ':' || null_frac || ':' || n_distinct || ':' || "
               "coalesce(most_common_vals::text, '') || coalesce(most_common_freqs::text, '') || "
               "coalesce(histogram_bounds::text, ''), '|' order by tablename, attname)) "
               "FROM pg_stats WHERE schemaname = 'public'")


# ------------------------------------------------------------------ psql

def psql(args, sql, timeout=None):
    """Run sql in one psql session; (stdout, stderr, returncode)."""
    cmd = [args.psql, '-X', '-q', '-At', '-v', 'ON_ERROR_STOP=1', '-h', args.host, '-p', str(args.port),
           '-U', args.user, '-d', args.db]
    env = dict(os.environ, PGAPPNAME='dsb_ep')
    p = subprocess.run(cmd, input=sql, capture_output=True, text=True, timeout=timeout, env=env)
    return p.stdout, p.stderr, p.returncode


def fingerprint(args):
    out, err, rc = psql(args, FINGERPRINT + ';\n')
    if rc != 0:
        sys.exit(f'pg_stats fingerprint: {err.strip()}')
    return out.strip()


# ------------------------------------------------------------------ stage

def wdir(args, t):
    return f'{args.out}/queries/{t}-0_{args.workload}/raw_data'


def mb_sql(t, i):
    """The last statement of dsqgen's query_<i>.sql (039 has two: 39a, 39b)."""
    stmts = [x.strip() for x in open(f'{MB_DIR}/{t}/query_{i}.sql').read().split(';')]
    stmts = [x for x in stmts if re.search(r'\bselect\b', x, re.I)]
    return stmts[-1]


def cmd_stage(args):
    for t in args.templates:
        d = wdir(args, t)
        os.makedirs(d, exist_ok=True)
        if t in MB:
            if args.workload != 'gaussian':
                sys.exit(f'{t}: the multi-block queries are dsqgen\'s gaussian ones, not {args.workload}')
            train = {f'{t}_training_50_{i - MB_TRAIN[0]}': mb_sql(t, i) for i in MB_TRAIN}
            test = {f'{t}_testing_200_{i}': mb_sql(t, i) for i in MB_TEST}
        else:
            src = f'{PAR2QO}/dsb_{t}_original/{args.workload}/inputs/PQO'
            train = json.load(open(f'{src}/{t}_training_50.json'))
            test = json.load(open(f'{src}/{t}_testing_200.json'))
        json.dump(train, open(f'{d}/{t}-0_training_50.json', 'w'), indent=1)
        json.dump(test, open(f'{d}/{t}-0_testing.json', 'w'), indent=1)
        norm = lambda s: ' '.join(s.split())
        tr = set(map(norm, train.values()))
        same = sum(norm(s) in tr for s in test.values())
        print(f'{t}: {len(train)} training ({len(tr)} distinct), {len(test)} testing, '
              f'{same} testing identical to a training query')


# ------------------------------------------------------------------ dump

DUMP_SETS = """SET enable_rows_dist = on;
SET error_profile_path = '';
SET robust_dump_qlets = on;
SET geqo = off;
SET client_min_messages = log;
"""


def dump_query(args, sql):
    """The querylets m2 looks up when planning sql, without duplicates, in order."""
    out, err, rc = psql(args, DUMP_SETS + 'EXPLAIN ' + sql.strip().rstrip(';') + ';\n')
    if rc != 0:
        raise RuntimeError(err.strip()[-500:])
    seen, qlets = set(), []
    for line in err.splitlines():
        i = line.find('ROBDP {')
        if i < 0:
            continue
        ev = json.loads(line[i + 6:])
        if ev.get('ev', ev.get('event')) != 'qlet':
            continue
        if 'block' not in ev:           # a build from before the block field: one block only
            if ev['level'] != 1:
                raise RuntimeError('a querylet below the top query level without its block: the server '
                                   'must run the dev/dsb_m7 build (install/dsb-release) for multi-block queries')
            ev['block'] = 'main'
        sig = (ev['level'], ev['block'], ev['kind'], ev['key'], tuple(r['relid'] for r in ev['rels']),
               tuple(ev['clauses']), ev['sel_est'])
        if sig in seen:
            continue
        seen.add(sig)
        qlets.append({k: ev[k] for k in ('level', 'block', 'kind', 'key', 'fallback', 'sel_est', 'rels',
                                         'clauses')})
    if not qlets:
        raise RuntimeError('no qlet events: is the server the m2 build with robust_dump_qlets?')
    return qlets


def qlet_path(args, t):
    return f'{args.out}/qlets/{args.workload}/{t}.json'


def cmd_dump(args):
    fp = fingerprint(args)
    os.makedirs(f'{args.out}/qlets/{args.workload}', exist_ok=True)
    for t in args.templates:
        p = qlet_path(args, t)
        if os.path.exists(p) and not args.force:
            print(f'{t}: kept {p}')
            continue
        train = json.load(open(f'{wdir(args, t)}/{t}-0_training_50.json'))
        res, t0 = {}, time.time()
        for name, sql in train.items():
            res[name] = dump_query(args, sql)
        json.dump({'pg_stats_md5': fp, 'queries': res}, open(p + '.tmp', 'w'), indent=1)
        os.replace(p + '.tmp', p)       # a template is kept only when complete
        n = sum(len(v) for v in res.values())
        print(f'{t}: {len(res)} queries, {n} querylets, {time.time() - t0:.1f}s')


# ------------------------------------------------------------------ SQL of a querylet

def side_sql(rel):
    return f'{rel["table"]} AS {rel["name"]}'


def block(q):
    return q.get('block', 'main')


def base_of(qlets):
    """(block, relid) -> the base querylet of that relation in one query (relids are a block's)."""
    return {(block(q), q['rels'][0]['relid']): q for q in qlets if q['kind'] == 'base'}


# a clause on an outer query's row or an initplan's value ($n), or with a subquery: no single truth
UNCOUNTABLE = re.compile(r'\$\d+|\bSubPlan\b|\bInitPlan\b')


def countable(q):
    return (all(r['table'] for r in q['rels'])
            and not any(UNCOUNTABLE.search(c) for c in q['clauses']))


EQ = re.compile(r'^\(([A-Za-z_][\w$]*)\.([A-Za-z_][\w$]*) = ([A-Za-z_][\w$]*)\.([A-Za-z_][\w$]*)\)$')


def equi_keys(clauses, na, nb):
    """For join clauses that are all "(x.c = y.d)" between the two sides: ([a cols], [b cols])."""
    ka, kb = [], []
    for c in clauses:
        m = EQ.match(c)
        if m is None:
            return None
        x, xc, y, yc = m.groups()
        if (x, y) == (na, nb):
            ka.append(xc), kb.append(yc)
        elif (x, y) == (nb, na):
            ka.append(yc), kb.append(xc)
        else:
            return None
    return ka, kb


def grouped(rel, cols, where):
    sel = ', '.join(f'{rel["name"]}.{c} AS k{i}' for i, c in enumerate(cols))
    w = (' WHERE ' + ' AND '.join(where)) if where else ''
    return (f'SELECT {sel}, count(*) AS n FROM {side_sql(rel)}{w} GROUP BY '
            + ', '.join(str(i + 1) for i in range(len(cols))))


def qlet_sqls(q, bases):
    """{'all': SQL counting the querylet's rows, 'a'/'b': SQL of its sides (pairs)}, or None."""
    if not countable(q):
        return None
    if q['kind'] == 'base':
        r = q['rels'][0]
        return {'all': f'SELECT count(*) FROM {side_sql(r)} WHERE ' + ' AND '.join(q['clauses'])}
    if len(q['rels']) != 2:
        return None
    a, b = q['rels']
    where, out, side_where = [], {}, {}
    for k, r in (('a', a), ('b', b)):
        bq = bases.get((block(q), r['relid']))
        if bq is not None and not countable(bq):
            return None
        side_where[k] = bq['clauses'] if bq is not None else []
        if bq is not None:
            where += bq['clauses']
            out[k] = f'SELECT count(*) FROM {side_sql(r)} WHERE ' + ' AND '.join(bq['clauses'])
        else:
            out[k] = None       # no restriction: tuples
    keys = equi_keys(q['clauses'], a['name'], b['name'])
    if keys is not None and a['name'] != b['name']:
        # Equality join: sum over the key of count_a(k) * count_b(k), without
        # enumerating the join (two unrestricted fact tables joined on a
        # customer key would be ~1e11 rows).  NULL keys never match, as in the
        # join.  numeric: the sum can exceed bigint.
        ga, gb = grouped(a, keys[0], side_where['a']), grouped(b, keys[1], side_where['b'])
        on = ' AND '.join(f'ga.k{i} = gb.k{i}' for i in range(len(keys[0])))
        out['all'] = f'SELECT coalesce(sum(ga.n::numeric * gb.n), 0) FROM ({ga}) ga JOIN ({gb}) gb ON {on}'
    else:
        out['all'] = (f'SELECT count(*) FROM {side_sql(a)}, {side_sql(b)} WHERE '
                      + ' AND '.join(where + q['clauses']))
    return out


def sql_id(sql):
    return hashlib.sha1(sql.encode()).hexdigest()[:16]


# ------------------------------------------------------------------ count

def counts_path(args):
    return f'{args.out}/counts/{args.workload}.jsonl'


def load_counts(args):
    c = {}
    p = counts_path(args)
    if os.path.exists(p):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue                # empty, or cut short by a crash
            c[r['id']] = r              # the last record of an SQL wins
    return c


def all_sqls(args):
    """Every distinct count SQL of the dumped templates, in order."""
    out = {}
    for t in args.templates:
        p = qlet_path(args, t)
        if not os.path.exists(p):
            sys.exit(f'{t}: no {p}; run dump first')
        for qlets in json.load(open(p))['queries'].values():
            bases = base_of(qlets)
            for q in qlets:
                s = qlet_sqls(q, bases)
                for k in ('all', 'a', 'b'):
                    if s and s.get(k):
                        out.setdefault(sql_id(s[k]), (t, q['key'], s[k]))
    return out


COUNT_SETS = """SET enable_rows_dist = off;
SET jit = off;
SET max_parallel_workers_per_gather = {par};
SET temp_file_limit = '{tfl}';
SET statement_timeout = '{to}s';
"""


def cmd_count(args):
    todo = all_sqls(args)
    done = load_counts(args)
    def finished(r):
        return r is not None and ('count' in r or (r.get('timeout') and not args.retry_timeouts))

    # an SQL that failed (an error, or cancelled by Ctrl-C) is counted again
    work = [(i, t, k, s) for i, (t, k, s) in todo.items() if not finished(done.get(i))]
    print(f'{len(todo)} distinct count SQLs, {len(todo) - len(work)} counted before, {len(work)} to count'
          f' ({args.jobs} at a time, timeout {args.timeout}s)')
    os.makedirs(os.path.dirname(counts_path(args)), exist_ok=True)
    lock = threading.Lock()
    f = open(counts_path(args), 'a')
    t0 = time.time()
    n = [0]
    stop = threading.Event()

    def one(item):
        i, t, k, s = item
        if stop.is_set():
            return None
        sets = COUNT_SETS.format(par=args.par, tfl=args.temp_file_limit, to=args.timeout)
        s0 = time.time()
        out, err, rc = psql(args, sets + s + ';\n')
        if rc != 0 and stop.is_set():
            return None                 # cancelled by Ctrl-C: not recorded
        r = {'id': i, 't': t, 'key': k, 'sql': s, 'sec': round(time.time() - s0, 3)}
        if rc == 0:
            r['count'] = int(out.strip().splitlines()[-1].split('.')[0])
        elif 'statement timeout' in err:
            r['timeout'] = True
        else:
            r['error'] = err.strip()[-300:]
        with lock:
            f.write(json.dumps(r) + '\n')
            f.flush()
            n[0] += 1
            tag = r.get('count', 'TIMEOUT' if r.get('timeout') else 'ERROR')
            print(f'[{n[0]}/{len(work)} {time.time() - t0:.0f}s] {t} {k}: {tag} ({r["sec"]}s)', flush=True)
        return r

    ex = cf.ThreadPoolExecutor(args.jobs)
    futs = [ex.submit(one, w) for w in work]
    try:
        res = [fu.result() for fu in futs]
    except KeyboardInterrupt:
        # Ctrl-C also reaches the running psql processes, which cancel their
        # queries; wait for them, start no new one.
        stop.set()
        print('\ninterrupted: waiting for the running queries to be cancelled ...', flush=True)
        ex.shutdown(wait=True, cancel_futures=True)
        f.close()
        sys.exit(f'stopped after {n[0]} of {len(work)}; rerun the same command to continue '
                 '(finished counts are kept)')
    ex.shutdown()
    f.close()
    bad = [r for r in res if 'count' not in r]
    print(f'done in {time.time() - t0:.0f}s; {len(bad)} without a count'
          + (' (rerun count with --retry_timeouts for the timeouts)' if bad else ''))


# ------------------------------------------------------------------ write

def cmd_write(args):
    counts = load_counts(args)
    root = f'{args.out}/m3/{args.workload}'
    manifest = {'workload': args.workload, 'templates': {}}

    def cnt(sql):
        r = counts.get(sql_id(sql)) if sql else None
        return r.get('count') if r else None

    for t in args.templates:
        dump = json.load(open(qlet_path(args, t)))
        manifest.setdefault('pg_stats_md5', dump['pg_stats_md5'])
        if dump['pg_stats_md5'] != manifest['pg_stats_md5']:
            sys.exit(f'{t}: dumped with pg_stats md5 {dump["pg_stats_md5"]}, others {manifest["pg_stats_md5"]}')
        pts, info = {}, {}
        bpts = {}                       # (key, block) -> points
        for qname, qlets in dump['queries'].items():
            bases = base_of(qlets)
            for q in qlets:
                key, blk = q['key'], block(q)
                inf = info.setdefault(key, {'kind': q['kind'], 'fallback': q['fallback'], 'blocks': {},
                                            'clause_sets': set(), 'points': 0, 'skipped': {}})
                inf['blocks'].setdefault(blk, 0)
                inf['clause_sets'].add(tuple(re.sub(r"'[^']*'|\b\d+(\.\d+)?\b", '?', c) for c in q['clauses']))
                s = qlet_sqls(q, bases)
                why = None
                if s is None:
                    why = ('not countable' if not countable(q) else
                           'not 2 relations' if len(q['rels']) != 2 else 'side not countable')
                elif cnt(s['all']) is None:
                    why = 'not counted'
                elif q['kind'] == 'base':
                    sel = cnt(s['all']) / q['rels'][0]['tuples']
                else:
                    sides = []
                    for k, r in (('a', q['rels'][0]), ('b', q['rels'][1])):
                        sides.append(r['tuples'] if s[k] is None else cnt(s[k]))
                    if None in sides:
                        why = 'side not counted'
                    elif sides[0] * sides[1] == 0:
                        why = 'empty side'
                    else:
                        sel = cnt(s['all']) / (sides[0] * sides[1])
                if why:
                    inf['skipped'][why] = inf['skipped'].get(why, 0) + 1
                    continue
                sel = min(max(sel, 0.0), 1.0)
                pts.setdefault(key, []).append((sel, q['sel_est'], qname))
                bpts.setdefault((key, blk), []).append((sel, q['sel_est'], qname))
                inf['points'] += 1
                inf['blocks'][blk] += 1
        d = f'{root}/{t}-0'
        os.makedirs(d, exist_ok=True)
        for old in os.listdir(d):
            if old.endswith('.txt'):
                os.remove(f'{d}/{old}')
        files = {key: p for key, p in pts.items()}
        for (key, blk), p in bpts.items():
            if len(info[key]['blocks']) >= 2:        # met in two or more blocks: a file per block
                if len(f'{key}@{blk}') >= 128:       # robustrows.c does not look such a key up
                    info[key].setdefault('block_keys_too_long', []).append(blk)
                    continue
                files[f'{key}@{blk}'] = p
        for name, p in files.items():
            with open(f'{d}/{name}.txt', 'w') as f:
                for st, se, _ in p:
                    f.write(f'{st!r} {se!r}\n')
        for key, p in pts.items():
            lr = [math.log10(st / se) for st, se, _ in p if st > 0 and se > 0]
            info[key]['median_log10_true_over_est'] = round(statistics.median(lr), 3) if lr else None
            info[key]['zero_true'] = sum(st == 0 for st, _, _ in p)
        for v in info.values():
            v['clause_sets'] = len(v['clause_sets'])
        blocks = sorted({b for v in info.values() for b in v['blocks']})
        nb = sum(1 for f in files if '@' in f)
        manifest['templates'][t] = {'queries': len(dump['queries']), 'blocks': blocks,
                                    'profiles': len(pts), 'block_profiles': nb, 'querylets': info}
        miss = sorted(k for k, v in info.items() if v['points'] == 0)
        print(f'{t}: {len(pts)} profiles' + (f' + {nb} per block ({len(blocks)} blocks)' if nb else '')
              + f', {sum(len(p) for p in pts.values())} points'
              + (f'; no points: {", ".join(miss)}' if miss else ''))
    os.makedirs(root, exist_ok=True)
    json.dump(manifest, open(f'{root}/manifest.json', 'w'), indent=1)
    print(f'wrote {root}/<t>-0/*.txt and manifest.json')


# ------------------------------------------------------------------ check

def cmd_check(args):
    """Plan the first --check_n test queries of each template and list the querylets that
    have no profile: by <key>@<block> (robust_block_keys), key or fallback."""
    root = f'{args.out}/m3/{args.workload}'
    tot = [0, 0, 0]
    for t in args.templates:
        have = {f[:-4] for f in os.listdir(f'{root}/{t}-0') if f.endswith('.txt')} \
            if os.path.isdir(f'{root}/{t}-0') else set()
        test = json.load(open(f'{wdir(args, t)}/{t}-0_testing.json'))
        miss, n, own = {}, 0, 0
        for name in list(test)[:args.check_n]:
            seen = set()
            for q in dump_query(args, test[name]):
                sig = (block(q), q['key'], tuple(q['clauses']))
                if sig in seen:
                    continue
                seen.add(sig)
                n += 1
                own += f"{q['key']}@{block(q)}" in have
                if q['key'] not in have and q['fallback'] not in have:
                    k = q['key'] if block(q) == 'main' else f"{q['key']}@{block(q)}"
                    miss[k] = miss.get(k, 0) + 1
        tot[0] += n
        tot[1] += sum(miss.values())
        tot[2] += own
        print(f'{t}: {n} querylet uses in {min(args.check_n, len(test))} test queries, '
              f'{sum(miss.values())} without a profile' + (f' {miss}' if miss else '')
              + (f'; {own} with a profile of their block' if own else ''))
    print(f'all: {tot[1]} of {tot[0]} without a profile, {tot[2]} with one of their block')


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['stage', 'dump', 'count', 'write', 'all', 'check'])
    ap.add_argument('--templates', default='spj', help='spj (default: the 13 single-block templates), mb (the 15 '
                    'multi-block ones), all, or a comma-separated list')
    ap.add_argument('--workload', default='gaussian', help='PAR2QO workload directory (default gaussian)')
    ap.add_argument('--out', default=f'{ROOT}/data/dsb-ep')
    ap.add_argument('--psql', default=os.environ.get('PSQL', f'{ROOT}/install/v2-release/bin/psql'))
    ap.add_argument('--host', default=os.environ.get('PGHOST', '/tmp'))
    ap.add_argument('--port', default=os.environ.get('PGPORT', '55504'))
    ap.add_argument('--user', default=os.environ.get('PGUSER', 'postgres'))
    ap.add_argument('--db', default=os.environ.get('DB', 'dsb'))
    ap.add_argument('--jobs', type=int, default=2, help='count: concurrent queries')
    ap.add_argument('--par', type=int, default=4, help='count: max_parallel_workers_per_gather')
    ap.add_argument('--timeout', type=int, default=1800, help='count: seconds per query (as QLET_TIMEOUT)')
    ap.add_argument('--temp_file_limit', default='20GB')
    ap.add_argument('--retry_timeouts', action='store_true')
    ap.add_argument('--check_n', type=int, default=20, help='check: test queries per template')
    ap.add_argument('--force', action='store_true', help='dump: redo templates already dumped')
    args = ap.parse_args()
    args.templates = {'spj': SPJ, 'mb': MB, 'mb15': MB_PAPER, 'all': SPJ + MB}.get(args.templates) or args.templates.split(',')
    steps = ['stage', 'dump', 'count', 'write'] if args.step == 'all' else [args.step]
    for s in steps:
        print(f'== {s}')
        globals()[f'cmd_{s}'](args)


if __name__ == '__main__':
    main()
