"""DSB multi-block error profiles (experiments/dsb/DSB_PLAN.md S5, RUN_M7B.md).

The multi-block counterpart of dsb_ep.py (which stays the tool for the 13 single-block
templates), for the 22 multi-block templates (dsb_ep.MB).  Same steps, same output layout,
so m1m3.py --profiles reads both:

    dsb_ep_mb.py stage     copy dsqgen's queries into <out>/queries/<t>-0_gaussian/raw_data/
    dsb_ep_mb.py dump      plan every training query with robust_dump_qlets: its querylets,
                           with their block, planning ("root"), relation kinds and join type
    dsb_ep_mb.py count     count(*) every distinct querylet SQL (resumable, Ctrl-C safe)
    dsb_ep_mb.py write     <out>/m3/gaussian/<t>-0/<key>.txt (+ <key>@<block>.txt) and
                           merge the templates into <out>/m3/gaussian/manifest.json
    dsb_ep_mb.py all       stage, dump, count, write
    dsb_ep_mb.py check     coverage of the test queries' querylets

The server must run the dev/dsb_m7 build with the "root"/"inst"/"rtekind"/"jointype"
fields and the "subq" event (install/dsb-release or dsb-debug of 12-10 or later).

What a profile point means is the same as in dsb_ep.py:

    base   sel_true = |sigma_a(A)| / |A|
    pair   sel_true = |sigma_a(A) join_c sigma_b(B)| / (|sigma_a(A)| * |sigma_b(B)|)
    sel_est = m2's own estimate of the querylet (the number it bins on)

What is new for multi-block queries:

1. Blocks.  Each query level PostgreSQL plans on its own is a block (robust_block_begin).
   Points of a key go to <key>.txt; when the key is met in two or more blocks of the
   template, each block's points also go to <key>@<block>.txt (robust_block_keys reads
   that first).  Same rule as dsb_ep.py.
2. Plannings.  A sublink planned twice (AlternativeSubPlan: per-row and hashed) gives two
   plannings with the same block name and the same relids but different restrictions.
   A pair's sides are therefore looked up by (planning, relid), not by (block, relid).
3. Relations that are not tables.  A CTE scan or a subquery in FROM (CTEs referenced once
   are inlined into one) is counted over its rows:
       WITH <the query's CTEs> SELECT count(*) FROM <cte> AS x WHERE ...
       WITH <the query's CTEs> SELECT count(*) FROM (<subquery>) AS x WHERE ...
   The subquery's SQL is the one PostgreSQL planned (the "subq" event, after outer
   restrictions were pushed down into it).  |A| of such a relation is its true row count
   (counted), not the planner's rel->tuples, which is an estimate here: m2 scales the
   relation's rows (tuples[s], the scanned block's output in scenario s with
   robust_block_rows) by sel * m, so m must be the error of the selectivity alone.
4. Semi and anti joins.  m2 multiplies a semi/anti pair's multiplier onto PostgreSQL's
   semi selectivity, while the pair's sel_est is the inner-join one (robustrows.c).  An
   inner-join ratio is therefore not the right point.  --semi skip (default) writes no
   point (m = 1, PostgreSQL's estimate); --semi inner writes the inner-join ratio as
   dsb_ep.py does.  LEFT joins' ON clauses are measured as inner joins (DSB_PLAN.md 7.1).
5. Not countable (no point, m = 1), reported per reason in the manifest:
   - a clause with a Param ($n: an initplan's value or an outer row's column) or a
     SubPlan (a correlated subquery): its SQL text cannot be run on its own;
   - a pair whose side's restriction is not countable;
   - a CTE defined below the top level (DSB has none).
6. Key collisions.  The profile key is the alias; a query level can hold several
   relations with one alias (subqueries pulled up next to a table of the same name: 059's
   store and d of its two wss scans, 069's three date_dim, 083's date_dim=date_dim pairs).  Their points share the key's file (m2 looks them up
   under one key); the manifest lists such keys under "inst_collisions".
7. Non-equality join clauses (<>, ranges, ORs over both sides) are counted grouped as well
   (grouped_as): exact, and fast where a plain count is not (064's cd1.ms <> cd2.ms pair).
8. 064 is slow to plan (18 relations in its cross_sales block, full DP with geqo = off): the
   dump takes ~48 s a query, m7/m7b planning ~60 s against stock's ~2 s.  See dsb_ep.MB.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import statistics
import sys
import threading
import time

import dsb_ep as E

WORKLOAD = 'gaussian'           # the multi-block queries are dsqgen's Gaussian ones

# ------------------------------------------------------------------ WITH clause


def split_with(sql):
    """(prefix, names) of the top-level WITH clause of sql: prefix is the text from WITH up
    to (not including) the main statement, names the CTE names.  ('', []) without one."""
    s = sql.lstrip()
    m = re.match(r'(?is)with\s+(recursive\s+)?', s)
    if not m:
        return '', []
    i, names = m.end(), []
    while True:
        m = re.compile(r'(?is)\s*("?[\w$]+"?)\s*(\([^)]*\))?\s*as\s+((not\s+)?materialized\s+)?\(').match(s, i)
        if not m:
            raise ValueError(f'cannot parse the WITH clause near: {s[i:i + 80]!r}')
        names.append(m.group(1).strip('"').lower())
        i = match_paren(s, m.end() - 1)
        m2 = re.compile(r'\s*,').match(s, i)
        if not m2:
            return s[:i], names
        i = m2.end()


def match_paren(s, i):
    """Index just past the parenthesis that closes s[i] == '(' (quotes and comments aware)."""
    depth, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in "'\"":                      # a literal or quoted identifier
            j = s.index(c, i + 1)
            while j + 1 < n and s[j + 1] == c:  # doubled quote inside
                j = s.index(c, j + 2)
            i = j + 1
            continue
        if s.startswith('--', i):
            i = s.index('\n', i) + 1 if '\n' in s[i:] else n
            continue
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError('unbalanced parentheses')


# ------------------------------------------------------------------ dump


def dump_query(args, sql):
    """The querylets m2 looks up when planning sql (all fields kept, duplicates removed) and
    the planned SQL of its FROM subqueries: (qlets, {"<root>/<relid>": sql})."""
    out, err, rc = E.psql(args, E.DUMP_SETS + 'EXPLAIN ' + sql.strip().rstrip(';') + ';\n')
    if rc != 0:
        raise RuntimeError(err.strip()[-500:])
    seen, qlets, subq = set(), [], {}
    for line in err.splitlines():
        i = line.find('ROBDP {')
        if i < 0:
            continue
        ev = json.loads(line[i + 6:])
        if ev.get('ev') == 'subq':
            subq[f"{ev['root']}/{ev['relid']}"] = ev['sql']
            continue
        if ev.get('ev') != 'qlet':
            continue
        if 'root' not in ev:
            raise RuntimeError('a qlet event without "root": the server must run the dev/dsb_m7 build '
                               'of 12-10 or later (install/dsb-release)')
        sig = (ev['root'], ev['kind'], ev['key'], tuple(r['relid'] for r in ev['rels']),
               tuple(ev['clauses']), ev['sel_est'])
        if sig in seen:
            continue
        seen.add(sig)
        ev.pop('ev', None)
        qlets.append(ev)
    if not qlets:
        raise RuntimeError('no qlet events: is the server the dsb_m7 build with robust_dump_qlets?')
    return qlets, subq


def qlet_path(args, t):
    return f'{args.out}/qlets/{WORKLOAD}/{t}.mb.json'


def cmd_dump(args):
    fp = E.fingerprint(args)
    os.makedirs(f'{args.out}/qlets/{WORKLOAD}', exist_ok=True)
    for t in args.templates:
        p = qlet_path(args, t)
        if os.path.exists(p) and not args.force:
            print(f'{t}: kept {p}')
            continue
        train = json.load(open(f'{E.wdir(args, t)}/{t}-0_training_50.json'))
        res, t0 = {}, time.time()
        for name, sql in train.items():
            qlets, subq = dump_query(args, sql)
            res[name] = {'qlets': qlets, 'subq': subq, 'with': split_with(sql)[0]}
        json.dump({'pg_stats_md5': fp, 'queries': res}, open(p + '.tmp', 'w'), indent=1)
        os.replace(p + '.tmp', p)       # a template is kept only when complete
        n = sum(len(v['qlets']) for v in res.values())
        print(f'{t}: {len(res)} queries, {n} querylets, {time.time() - t0:.1f}s')


# ------------------------------------------------------------------ SQL of a querylet

UNCOUNTABLE = re.compile(r'\$\d+|\bSubPlan\b|\bInitPlan\b')


class Query:
    """One dumped training (or test) query: its querylets and how to name its relations."""

    def __init__(self, d):
        self.qlets = d['qlets']
        self.subq = d['subq']
        self.with_prefix = d['with']
        self.with_names = set(split_with(d['with'] + ' SELECT 1')[1]) if d['with'] else set()
        # (planning, relid) -> base querylet: a pair's sides come from its own planning
        self.bases = {(q['root'], q['rels'][0]['relid']): q for q in self.qlets if q['kind'] == 'base'}

    def rel_from(self, q, r):
        """(FROM item for relation r of querylet q, needs the WITH prefix) or (None, reason)."""
        kind = r.get('rtekind', 'relation' if r['table'] else 'other')
        if kind == 'relation':
            return f'{r["table"]} AS {r["name"]}', False
        if kind == 'cte':
            if r.get('ctelevelsup') is None or r['cte'].lower() not in self.with_names:
                return None, 'CTE not at the top level'
            return f'{r["cte"]} AS {r["name"]}', True
        if kind == 'subquery':
            sql = self.subq.get(f"{q['root']}/{r['relid']}", r.get('subquery'))
            if not sql:
                return None, 'subquery without SQL'
            if UNCOUNTABLE.search(sql):
                return None, 'subquery with a Param'
            return f'({sql.strip()}) AS {r["name"]}', True
        return None, f'{kind} relation'

    def size_sql(self, q, r):
        """SQL counting relation r's rows, or None for a table (|A| = rel->tuples, as in
        dsb_ep.py, i.e. the analyzed row count)."""
        frm, w = self.rel_from(q, r)
        if frm is None or not w:
            return None
        return self.wrap(f'SELECT count(*) FROM {frm}', w)

    def wrap(self, sql, need_with):
        return f'{self.with_prefix} {sql}' if need_with and self.with_prefix else sql


def grouped(frm, name, cols, where):
    sel = ', '.join(f'{name}.{c} AS k{i}' for i, c in enumerate(cols))
    w = (' WHERE ' + ' AND '.join(where)) if where else ''
    return f'SELECT {sel}, count(*) AS n FROM {frm}{w} GROUP BY ' + ', '.join(str(i + 1) for i in range(len(cols)))


def columns_of(clauses, name):
    """The columns of relation name that clauses use ("name.col" references), sorted."""
    pat = rf'(?<![\w$."]){re.escape(name)}\.("?[A-Za-z_][\w$]*"?)'
    return sorted(set(re.findall(pat, ' '.join(clauses))))


def grouped_as(frm, name, cols, where):
    """sigma(rel) grouped by cols, with the columns under their own names and the count as
    robdp_n, to be aliased as the relation itself, so that join clauses apply unchanged."""
    sel = ', '.join(f'{name}.{c} AS {c}' for c in cols)
    w = (' WHERE ' + ' AND '.join(where)) if where else ''
    return (f'SELECT {sel}, count(*) AS robdp_n FROM {frm}{w} GROUP BY '
            + ', '.join(str(i + 1) for i in range(len(cols))))


def qlet_sqls(Q, q, semi):
    """({'all': SQL counting the querylet's rows, 'a'/'b': its sides' rows (pairs),
    'na'/'nb': the sides' unrestricted sizes when not tables}, None) or (None, reason)."""
    if any(UNCOUNTABLE.search(c) for c in q['clauses']):
        return None, 'Param/SubPlan in clause'
    if q['kind'] == 'pair' and q.get('jointype') in ('semi', 'anti') and semi == 'skip':
        return None, f'{q["jointype"]} join'
    froms = []
    for r in q['rels']:
        frm, w = Q.rel_from(q, r)
        if frm is None:
            return None, w
        froms.append((frm, w))
    need_with = any(w for _, w in froms)
    if q['kind'] == 'base':
        r = q['rels'][0]
        return {'all': Q.wrap(f'SELECT count(*) FROM {froms[0][0]} WHERE ' + ' AND '.join(q['clauses']), need_with),
                'na': Q.size_sql(q, r)}, None
    if len(q['rels']) != 2:
        return None, 'not 2 relations'
    a, b = q['rels']
    out, where, side_where = {}, [], {}
    for k, r, (frm, w) in (('a', a, froms[0]), ('b', b, froms[1])):
        bq = Q.bases.get((q['root'], r['relid']))
        if bq is not None and any(UNCOUNTABLE.search(c) for c in bq['clauses']):
            return None, 'side not countable'
        side_where[k] = bq['clauses'] if bq is not None else []
        where += side_where[k]
        out[k] = Q.wrap(f'SELECT count(*) FROM {frm} WHERE ' + ' AND '.join(side_where[k]), w) \
            if side_where[k] else None
        # the unrestricted size, needed only for a side without a restriction (None: a table)
        out['n' + k] = None if side_where[k] else Q.size_sql(q, r)
    keys = E.equi_keys(q['clauses'], a['name'], b['name'])
    if keys is not None and a['name'] != b['name']:
        # equality join: sum over the key of count_a(k) * count_b(k) (dsb_ep.py)
        ga = grouped(froms[0][0], a['name'], keys[0], side_where['a'])
        gb = grouped(froms[1][0], b['name'], keys[1], side_where['b'])
        on = ' AND '.join(f'ga.k{i} = gb.k{i}' for i in range(len(keys[0])))
        out['all'] = Q.wrap(f'SELECT coalesce(sum(ga.n::numeric * gb.n), 0) FROM ({ga}) ga JOIN ({gb}) gb ON {on}',
                            need_with)
    else:
        # any other join clause (<>, ranges, ORs over both sides): the same trick over the columns
        # the clauses use, sum of count_a(x) * count_b(y) over the pairs (x, y) that satisfy them.
        # Exact, and never more rows to join than the plain count (064's cd1.ms <> cd2.ms joins
        # 5 x 5 groups instead of ~1e10 rows).
        ca, cb = columns_of(q['clauses'], a['name']), columns_of(q['clauses'], b['name'])
        if ca and cb and a['name'] != b['name']:
            ga = grouped_as(froms[0][0], a['name'], ca, side_where['a'])
            gb = grouped_as(froms[1][0], b['name'], cb, side_where['b'])
            out['all'] = Q.wrap(f'SELECT coalesce(sum({a["name"]}.robdp_n::numeric * {b["name"]}.robdp_n), 0) '
                                f'FROM ({ga}) AS {a["name"]}, ({gb}) AS {b["name"]} WHERE '
                                + ' AND '.join(q['clauses']), need_with)
        else:
            out['all'] = Q.wrap(f'SELECT count(*) FROM {froms[0][0]}, {froms[1][0]} WHERE '
                                + ' AND '.join(where + q['clauses']), need_with)
    return out, None


def load_dump(args, t):
    p = qlet_path(args, t)
    if not os.path.exists(p):
        sys.exit(f'{t}: no {p}; run dump first')
    return json.load(open(p))


# ------------------------------------------------------------------ count


def counts_path(args):
    return f'{args.out}/counts/{WORKLOAD}-mb.jsonl'


def load_counts(args):
    c, p = {}, counts_path(args)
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
        for qd in load_dump(args, t)['queries'].values():
            Q = Query(qd)
            for q in Q.qlets:
                s, _ = qlet_sqls(Q, q, args.semi)
                for k in ('all', 'a', 'b', 'na', 'nb'):
                    if s and s.get(k):
                        out.setdefault(E.sql_id(s[k]), (t, q['key'], s[k]))
    return out


def cmd_count(args):
    """As dsb_ep.py count, into counts/gaussian-mb.jsonl."""
    todo, done = all_sqls(args), load_counts(args)

    def finished(r):
        return r is not None and ('count' in r or (r.get('timeout') and not args.retry_timeouts))

    work = [(i, t, k, s) for i, (t, k, s) in todo.items() if not finished(done.get(i))]
    print(f'{len(todo)} distinct count SQLs, {len(todo) - len(work)} counted before, {len(work)} to count'
          f' ({args.jobs} at a time, timeout {args.timeout}s)')
    os.makedirs(os.path.dirname(counts_path(args)), exist_ok=True)
    lock, stop, n, t0 = threading.Lock(), threading.Event(), [0], time.time()
    f = open(counts_path(args), 'a')

    def one(item):
        i, t, k, s = item
        if stop.is_set():
            return None
        sets = E.COUNT_SETS.format(par=args.par, tfl=args.temp_file_limit, to=args.timeout)
        s0 = time.time()
        out, err, rc = E.psql(args, sets + s + ';\n')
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
        stop.set()
        print('\ninterrupted: waiting for the running queries to be cancelled ...', flush=True)
        ex.shutdown(wait=True, cancel_futures=True)
        f.close()
        sys.exit(f'stopped after {n[0]} of {len(work)}; rerun the same command to continue')
    ex.shutdown()
    f.close()
    bad = [r for r in res if r is not None and 'count' not in r]
    for r in bad:
        if 'error' in r:
            print(f'ERROR {r["t"]} {r["key"]}: {r["error"]}')
    print(f'done in {time.time() - t0:.0f}s; {len(bad)} without a count'
          + (' (rerun count with --retry_timeouts for the timeouts)' if bad else ''))


# ------------------------------------------------------------------ write


def cmd_write(args):
    counts = load_counts(args)
    root = f'{args.out}/m3/{WORKLOAD}'
    mpath = f'{root}/manifest.json'
    # Merge into the manifest dsb_ep.py writes for the single-block templates
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {'workload': WORKLOAD, 'templates': {}}

    def cnt(sql):
        r = counts.get(E.sql_id(sql)) if sql else None
        return r.get('count') if r else None

    for t in args.templates:
        dump = load_dump(args, t)
        manifest.setdefault('pg_stats_md5', dump['pg_stats_md5'])
        if dump['pg_stats_md5'] != manifest['pg_stats_md5']:
            sys.exit(f'{t}: dumped with pg_stats md5 {dump["pg_stats_md5"]}, manifest {manifest["pg_stats_md5"]}')
        pts, bpts, info = {}, {}, {}
        for qname, qd in dump['queries'].items():
            Q = Query(qd)
            insts = {}                                  # (block, key) -> instance names
            for q in Q.qlets:
                key, blk = q['key'], q['block']
                insts.setdefault((blk, key), set()).add(tuple(r.get('inst', r['name']) for r in q['rels']))
                inf = info.setdefault(key, {'kind': q['kind'], 'fallback': q['fallback'], 'blocks': {},
                                            'jointypes': {}, 'rtekinds': set(), 'points': 0, 'skipped': {}})
                inf['blocks'].setdefault(blk, 0)
                if q['kind'] == 'pair':
                    jt = q.get('jointype', 'inner')
                    inf['jointypes'][jt] = inf['jointypes'].get(jt, 0) + 1
                inf['rtekinds'] |= {r.get('rtekind', '?') for r in q['rels']}
                s, why = qlet_sqls(Q, q, args.semi)
                sel = None
                if s is not None:
                    c_all = cnt(s['all'])
                    # unrestricted sizes: rel->tuples for a table, counted otherwise
                    sizes = [r['tuples'] if s.get('n' + k) is None else cnt(s['n' + k])
                             for k, r in zip('ab', q['rels'])]
                    if c_all is None or None in sizes:
                        why = 'not counted'
                    elif q['kind'] == 'base':
                        sel = c_all / sizes[0] if sizes[0] > 0 else None
                        why = None if sel is not None else 'empty relation'
                    else:
                        sides = [sz if s[k] is None else cnt(s[k]) for k, sz in zip('ab', sizes)]
                        if None in sides:
                            why = 'side not counted'
                        elif sides[0] * sides[1] == 0:
                            why = 'empty side'
                        else:
                            sel = c_all / (sides[0] * sides[1])
                if why:
                    inf['skipped'][why] = inf['skipped'].get(why, 0) + 1
                    continue
                sel = min(max(sel, 0.0), 1.0)
                pts.setdefault(key, []).append((sel, q['sel_est'], qname))
                bpts.setdefault((key, blk), []).append((sel, q['sel_est'], qname))
                inf['points'] += 1
                inf['blocks'][blk] += 1
            for (blk, key), s in insts.items():
                if len(s) > 1:          # one key, several relations of a level (see 6.)
                    info[key].setdefault('inst_collisions', {})[blk] = sorted('='.join(x) for x in s)

        d = f'{root}/{t}-0'
        os.makedirs(d, exist_ok=True)
        for old in os.listdir(d):
            if old.endswith('.txt'):
                os.remove(f'{d}/{old}')
        files = dict(pts)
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
            v['rtekinds'] = sorted(v['rtekinds'])
        blocks = sorted({b for v in info.values() for b in v['blocks']})
        nb = sum(1 for f in files if '@' in f)
        manifest['templates'][t] = {'queries': len(dump['queries']), 'blocks': blocks, 'semi': args.semi,
                                    'profiles': len(pts), 'block_profiles': nb, 'querylets': info}
        skipped = {}
        for v in info.values():
            for w, c in v['skipped'].items():
                skipped[w] = skipped.get(w, 0) + c
        print(f'{t}: {len(pts)} profiles' + (f' + {nb} per block' if nb else '') + f' ({len(blocks)} blocks), '
              f'{sum(len(p) for p in pts.values())} points; skipped {skipped or "none"}')
    os.makedirs(root, exist_ok=True)
    json.dump(manifest, open(mpath + '.tmp', 'w'), indent=1)
    os.replace(mpath + '.tmp', mpath)
    print(f'wrote {root}/<t>-0/*.txt and merged {mpath}')


# ------------------------------------------------------------------ check


def cmd_check(args):
    """Plan the first --check_n test queries of each template and count the querylet uses
    without a profile, by reason (none of a countable querylet means the training queries
    never met it)."""
    root = f'{args.out}/m3/{WORKLOAD}'
    tot = {}
    for t in args.templates:
        have = {f[:-4] for f in os.listdir(f'{root}/{t}-0') if f.endswith('.txt')} \
            if os.path.isdir(f'{root}/{t}-0') else set()
        test = json.load(open(f'{E.wdir(args, t)}/{t}-0_testing.json'))
        n, own, miss = 0, 0, {}
        for name in list(test)[:args.check_n]:
            qlets, subq = dump_query(args, test[name])
            Q = Query({'qlets': qlets, 'subq': subq, 'with': split_with(test[name])[0]})
            seen = set()
            for q in qlets:
                sig = (q['block'], q['key'], tuple(q['clauses']))
                if sig in seen:
                    continue
                seen.add(sig)
                n += 1
                own += f"{q['key']}@{q['block']}" in have
                if q['key'] in have or q['fallback'] in have:
                    continue
                _, why = qlet_sqls(Q, q, args.semi)
                why = why or 'not met in training'
                miss[why] = miss.get(why, 0) + 1
        for w, c in miss.items():
            tot[w] = tot.get(w, 0) + c
        tot['uses'] = tot.get('uses', 0) + n
        print(f'{t}: {n} querylet uses in {min(args.check_n, len(test))} test queries, '
              f'{sum(miss.values())} without a profile {miss or ""}'
              + (f'; {own} with a profile of their block' if own else ''))
    print(f'all: {tot}')


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['stage', 'dump', 'count', 'write', 'all', 'check'])
    ap.add_argument('--templates', default='mb', help='mb (default: all 22 multi-block templates), mb15 (the '
                    "15 in the paper's tables) or a comma-separated list of them")
    ap.add_argument('--semi', choices=['skip', 'inner'], default='skip',
                    help='semi/anti join pairs: skip (default, no point: m = 1) or inner (the inner-join '
                         'ratio, as dsb_ep.py)')
    ap.add_argument('--out', default=f'{E.ROOT}/data/dsb-ep')
    ap.add_argument('--psql', default=os.environ.get('PSQL', f'{E.ROOT}/install/dsb-release/bin/psql'))
    ap.add_argument('--host', default=os.environ.get('PGHOST', '/tmp'))
    ap.add_argument('--port', default=os.environ.get('PGPORT', '55504'))
    ap.add_argument('--user', default=os.environ.get('PGUSER', 'postgres'))
    ap.add_argument('--db', default=os.environ.get('DB', 'dsb'))
    ap.add_argument('--jobs', type=int, default=2, help='count: concurrent queries')
    ap.add_argument('--par', type=int, default=4, help='count: max_parallel_workers_per_gather')
    ap.add_argument('--timeout', type=int, default=1800, help='count: seconds per query')
    ap.add_argument('--temp_file_limit', default='20GB')
    ap.add_argument('--retry_timeouts', action='store_true')
    ap.add_argument('--check_n', type=int, default=20, help='check: test queries per template')
    ap.add_argument('--force', action='store_true', help='dump: redo templates already dumped')
    args = ap.parse_args()
    args.workload = WORKLOAD
    args.templates = {'mb': E.MB, 'mb15': E.MB_PAPER}.get(args.templates) or args.templates.split(',')
    bad = [t for t in args.templates if t not in E.MB]
    if bad:
        sys.exit(f'not multi-block templates: {bad} (single-block ones: dsb_ep.py)')
    steps = ['stage', 'dump', 'count', 'write'] if args.step == 'all' else [args.step]
    for s in steps:
        print(f'== {s}')
        if s == 'stage':
            E.cmd_stage(args)           # the same staging as dsb_ep.py --templates mb
        else:
            globals()[f'cmd_{s}'](args)


if __name__ == '__main__':
    main()
