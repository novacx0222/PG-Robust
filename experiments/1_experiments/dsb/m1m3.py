"""m1 vs m3 (vs stock) on JOB test queries with the regenerated PAR2QO
error profiles (train-50 profiles, test queries only).

Per mode (m0 = stock PostgreSQL 16.2, m1 = PG-Robust robdp/m1, m3 =
robdp/m2) the script (re)starts the server on --pgdata with that mode's
binaries (one data directory serves all three: same catalog version), then
for every selected query:
  1. one stock EXPLAIN ANALYZE to warm the cache (not recorded),
  2. stock: plan (cost, shape, planning time) and execution, --repeat times,
  3. each robust configuration: EXPLAIN (SUMMARY) for plan, point cost and
     planning time, then EXPLAIN ANALYZE --repeat times unless a plan of the
     same shape was already timed for this query in this mode.
Execution = median of the --repeat runs; a run that hits --timeout is
recorded as timeout.  Mode m0 runs stock only (its configurations are
ignored).

Paths default to the layout under $ROBDP_HOME (default ~/RobDP):
install/<m0|m1|m3>/bin (locally install/p0-release and v2-release for m1 and
m3), data/par2qo-ep/{m3,imdb,pgdata} and PG-PAR2QO/code/data/imdb-new.

Queries: the test set (<q>-0_testing.json, testing_0..199) in id order,
leaving out every query whose SQL (whitespace-normalized) occurs in the
training data (training_50, which the profiles come from, and training_400)
and repeats of an earlier test query; the first --per that remain.

Results go to --out (JSON) after every query; a rerun with the same --out
skips the (mode, query) pairs already there, so an interrupted run resumes.
--report prints the summary of an --out file, --dry_run lists the queries
and the configurations without running anything.

    python3 m1m3.py --out res.json [--templates 1,2,...] [--per 20] [--repeat 1]
        [--modes m3,m1] [--configs cost0,pen0] [--workload cardinality]
        [--port 55503] [--pgdata DIR] [--timeout 30s] [--samples 20] [--bins 2]
        [--par 8] [--base_gucs enable_bitmapscan=off,geqo=off]
Defaults: 8 workers per Gather, no bitmap plans and no GEQO in any run, all
templates but 29.
    python3 m1m3.py --out res.json --report

--scores DIR: every robust configuration's EXPLAIN also writes the planner's score line
(score_filename) to DIR/<mode>/<template>/<query>.<tag>.jsonl, and the row keeps score (the
final relation's, by the main objective), score_complete (the top join's best complete path
against C*) and obj; --report then prints the scores too.  A mode's scores are against its own
error model (its envelope): m7 and m7b have different ones on multi-block queries.

DSB (experiments/dsb): m7b is m7 with robust_block_keys and robust_block_rows (branch
dev/dsb_m7); with --m7_bin and --m7b_bin the same dev/dsb_m7 build, m7 is m7 bit for bit
(the two GUCs are off) and the server is not restarted between them.
"""
import argparse
import fcntl
import json
import math
import os
import re
import statistics
import shlex
import subprocess
import sys
import time

ROOT = os.environ.get('ROBDP_HOME', os.path.expanduser('~/RobDP'))


def default_bin(mode):
    """<ROOT>/install/<mode>/bin, else the local build names of m1 / m3"""
    legacy = {'m1': 'p0-release', 'm3': 'v2-release', 'm4': 'v2-release', 'm5': 'v2-release', 'm6': 'v2-release',
              'm7': 'v2-release', 'm7b': 'dsb-release'}
    for name in (mode, legacy.get(mode)):
        if name and os.path.isdir(f'{ROOT}/install/{name}/bin'):
            return f'{ROOT}/install/{name}/bin'
    return f'{ROOT}/install/{mode}/bin'


INSTALL = {}   # mode -> bin directory, from --m0_bin / --m1_bin / --m3_bin / --m4_bin
# m0: stock PostgreSQL; m1: v20 (p0); m3: m2 at tag robdp-m3; m4: robdp-m4, m3 with
# robust_ppi_anchor = point as its default; m5: robdp-m5, m4 with the top-join scores, C* for a missing C*_p
# and the envelope files (robust_envelope_save_file / _load_file); m6: m5 with the GUC robust_keep_features (on:
# m5 bit for bit; off: a complete selection keeps exactly add_path_limit + retain_path_limit paths, as v20);
# m7: robdp-m7, m6 with robust_tie_break = original (MODE_GUCS: ties as v20 but reproducible, no Path
# pointers; robust_tie_break = cost, the binary's default, is m6 bit for bit).  m3 ... m7 take the same settings.
MODES = ('m0', 'm1', 'm3', 'm4', 'm5', 'm6', 'm7', 'm7b')
MODE_GUCS = {'m6': {'robust_keep_features': 'on'},   # robust_keep_features: default off since the envelope merge; m6/m7 ran with on
             'm7': {'robust_tie_break': 'original', 'robust_keep_features': 'on'},   # mode -> {GUC: value} for every robust configuration
             # m7b: m7 with the query blocks (dev/dsb_m7): per-block profiles, rows through CTE / subquery scans
             'm7b': {'robust_tie_break': 'original', 'robust_keep_features': 'on', 'robust_block_keys': 'on', 'robust_block_rows': 'on'}}
TEMPLATES = ','.join(str(t) for t in range(1, 34) if t != 29)   # 29: its released sample-50.csv is another script's
LOCAL16 = '1,2,3,4,5,11,12,13,14,21,22,23,27,28,32,33'   # the templates of the laptop's 14-table imdb
# name: (main objective, retain strategy, retain_path_limit, add_path_limit), as case_job/ep8.py
CONFIGS = {'cost0': (3, 0, 0, 1), 'cost8': (3, 0, 0, 8), 'pen0': (1, 0, 0, 1),
           'pen8': (1, 1, 8, 1), 'mix8': (1, 14, 8, 1),
           'prob0': (6, 0, 0, 1)}   # objective 6: ProbNoPenalty (m2: count of scenarios with a penalty)
# The objective grid: <K><o>, K = add_path_limit (1, 4, 8; no prefix: 1), no retain; o = ec: E[total cost] (3),
# ep: E[penalty] (1), wc: worst total cost (2), wp: worst penalty (0), rc: the penalty count, N (1 -
# ProbNoPenalty) (6).  The score is the main objective's.
GRID_OBJECTIVES = {'ec': 3, 'ep': 1, 'wc': 2, 'wp': 0, 'rc': 6}
for _k in (1, 4, 8):
    for _n, _o in GRID_OBJECTIVES.items():
        CONFIGS[f"{'' if _k == 1 else _k}{_n}"] = (_o, 0, 0, _k)
GRID = ','.join(f"{'' if k == 1 else k}{n}" for k in (1, 4, 8) for n in GRID_OBJECTIVES)
# The paper's Table 1 grid (RobDP Section 6.1.1, Algorithm 1: P(U) = P_local(U) + DV(Pi(U), K)): a main
# objective <m> without diversification (add_path_limit 1), or its best path plus K = 8 more by the
# diversification <d> (add_path_limit 1, retain_path_limit 8, retain_strategy_id <d>; <d> = <m>: the 9 best by
# <m>).  Tags <m>, <m>_8<d>; the suffix _off adds robust_keep_features = off (m6 or later): no best
# unparameterized / parallel-safe path beyond the 1 + K, as v20.  The score is the main objective's.
#   <m>: ec E[Cost] (3), ep E[Penalty] (1), eps E[Penalty] + lambda Stdev (11, robust_penalty_lambda),
#        qp Quant_alpha[Penalty] (12, robust_quantile_alpha), rc ProbNoPenalty as the penalty count (6)
#   <d>: those five, sim Similarity (13), ecj E[Cost]-Join (16), mix Mix (14), rand Rand (7),
#        qs Quant_alpha[startup cost] (18), es E[startup cost] (5)
PAPER_MAIN = {'ec': 3, 'ep': 1, 'eps': 11, 'qp': 12, 'rc': 6}
PAPER_DV = {'ec': 3, 'ep': 1, 'eps': 11, 'qp': 12, 'rc': 6, 'sim': 13, 'ecj': 16, 'mix': 14, 'rand': 7,
            'qs': 18, 'es': 5}
TAG_GUCS = {}   # tag -> {GUC: value} beyond CONFIGS' four (robust modes m3 ... m7 only)
for _m, _o in PAPER_MAIN.items():
    CONFIGS.setdefault(_m, (_o, 0, 0, 1))
    CONFIGS[f'{_m}_off'] = (_o, 0, 0, 1)
    TAG_GUCS[f'{_m}_off'] = {'robust_keep_features': 'off'}
    for _d, _s in PAPER_DV.items():
        CONFIGS[f'{_m}_8{_d}'] = CONFIGS[f'{_m}_8{_d}_off'] = (_o, _s, 8, 1)
        TAG_GUCS[f'{_m}_8{_d}_off'] = {'robust_keep_features': 'off'}
# --configs paper: per main objective, no diversification with the switch off, then each <d> on and off;
# eps and qp also without diversification and the switch on (m5's grid has ec, ep and rc, not those two)
PAPER = ','.join([t for _m in PAPER_MAIN for t in
                  ([_m] if _m in ('eps', 'qp') else []) + [f'{_m}_off'] +
                  [f'{_m}_8{_d}{x}' for _d in PAPER_DV for x in ('', '_off')]])
# --configs paper_all: PAPER with ec, ep and rc without diversification and the switch on too (120 tags), for a
# mode whose own baselines those are (m7: its ties are not m5's)
PAPER_ALL = ','.join([t for _m in PAPER_MAIN for t in
                      [_m, f'{_m}_off'] + [f'{_m}_8{_d}{x}' for _d in PAPER_DV for x in ('', '_off')]])
CONFIG_SETS = {'grid': GRID, 'paper': PAPER, 'paper_all': PAPER_ALL}


def norm(sql):
    return ' '.join(sql.split())


# EXP/workload.json: the workload of an experiment directory's queries (cardinality, kepler, csv).  Query
# names do not say it (22-0_testing_1 is in every workload), so a step with another --workload would plan /
# run other SQL under the same names, and plan_run.py would reuse another workload's times: every step checks.
WORKLOAD_FILE = 'workload.json'
# what an experiment directory holds once a step ran in it (before workload.json: all CARVER, cardinality)
EXP_PARTS = ('library.json', 'plans', 'envelopes', 'runs')


def exp_workload(exp, workload=None, write=True):
    """the workload of the experiment directory exp: EXP/workload.json's, else (a directory from before that
    file) cardinality, else (a new one) workload.  workload (the step's --workload; None: not given) must be it,
    else exit.  write: save it when the file is missing (not for a new directory without workload)."""
    p = os.path.join(exp, WORKLOAD_FILE)
    if os.path.exists(p):
        have, src = json.load(open(p))['workload'], p
    elif any(os.path.exists(os.path.join(exp, x)) for x in EXP_PARTS):
        have, src = 'cardinality', f'{exp} (from before {WORKLOAD_FILE}: cardinality)'
    else:
        have, src = workload, None
    if workload is not None and have != workload:
        sys.exit(f'--workload {workload}, but the experiment {exp} is {have} ({src}): use another --exp for '
                 f'{workload} (its query names are the same, its SQL and profiles are not)')
    if write and have is not None and not os.path.exists(p):
        os.makedirs(exp, exist_ok=True)
        with open(p, 'w') as f:
            json.dump(dict(workload=have, written=time.strftime('%Y-%m-%d %H:%M:%S')), f)
            f.write('\n')
    return have


def select_queries(qdir, w, t, per, released=None):
    d = f'{qdir}/{t}_{w}/raw_data'
    test = json.load(open(f'{d}/{t}_testing.json'))
    train = set()
    for f in (f'{d}/{t}_training_50.json', f'{d}/{t}_training_400.json',
              f'{released or ROOT + "/PG-PAR2QO/code/data/imdb-new"}/{t}_{w}/raw_data/{t}_training_400.json'):
        if os.path.exists(f):
            train |= set(map(norm, json.load(open(f)).values()))
    out, seen = [], set()
    for name, sql in test.items():
        s = norm(sql)
        if s in train or s in seen:
            continue
        seen.add(s)
        out.append((name, sql))
    return out[:per]


def robust_sets(mode, prof, cfg, args):
    o, strat, ret, add = CONFIGS[cfg]
    kv = dict(enable_rows_dist='on', error_sample_count=str(args.samples), error_bin_count=str(args.bins),
              error_sample_seed=str(args.seed), error_sample_kde_bandwidth='0', error_profile_path=prof,
              add_path_limit=str(add), retain_path_limit=str(ret), main_objective_id=str(o),
              retain_strategy_id=str(strat))
    if mode == 'm1':
        kv['final_score_id'] = str(o)   # see grid20.py: no forced envelope pass
    else:
        kv.update(robust_search='on', robust_select='on', robust_final_path_limit='1',
                  robust_dominance='off', robust_penalty_tau='0.2', robust_envelope='on')
    kv.update(MODE_GUCS.get(mode, {}))
    if cfg in TAG_GUCS:
        if mode == 'm1':
            sys.exit(f'configuration {cfg} needs m6 or later (its GUCs {TAG_GUCS[cfg]}), not m1')
        kv.update(TAG_GUCS[cfg])
    for x in args.extra_gucs.split(','):
        if x:
            k, v = x.split('=', 1)
            kv[k] = v
    return ''.join("SET %s = '%s';\n" % x for x in kv.items())


LOCKS = {}   # lock file -> open file, held by this process (Server.lock)


class Server:
    def __init__(self, args):
        self.args = args
        self.mode = None

    def psql(self, text, timeout=None):
        b = INSTALL[self.mode or 'm3']
        return subprocess.run([f'{b}/psql', '-h', self.args.host, '-p', str(self.args.port), '-U', self.args.user, '-X', '-q',
                               '-At', '-d', self.args.db], input=text, capture_output=True, text=True,
                              timeout=timeout)

    def running_binary(self):
        pidf = f'{self.args.pgdata}/postmaster.pid'
        if not os.path.exists(pidf):
            return None
        pid = open(pidf).readline().strip()
        p = subprocess.run(['ps', '-o', 'command=', '-p', pid], capture_output=True, text=True)
        return p.stdout.split()[0] if p.stdout.strip() else None

    def running_opts(self):
        """the running postmaster's options after -D (postmaster.opts), e.g. ['-p', '55503', '-c', 'x=y']"""
        f = f'{self.args.pgdata}/postmaster.opts'
        if not os.path.exists(f):
            return None
        argv = shlex.split(open(f).read())[1:]
        if '-D' in argv:
            i = argv.index('-D')
            del argv[i:i + 2]
        return argv

    def lock(self):
        """one run per server: an exclusive lock on <pgdata>.lock for this process's lifetime, so that a second
        script on the same --pgdata stops here instead of restarting the server under the first"""
        path = os.path.abspath(f"{self.args.pgdata.rstrip('/')}.lock")
        if path in LOCKS:      # this process holds it already (another Server object)
            return
        f = open(path, 'a+')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            raise SystemExit(f'{f.name} is held by another run ({f.read().strip() or "?"}): '
                             'it uses this server; wait for it or use another --pgdata')
        f.truncate(0)
        f.write(f'pid {os.getpid()}: {" ".join(sys.argv)}\n')
        f.flush()
        LOCKS[path] = f

    def use(self, mode):
        self.lock()
        want = f'{INSTALL[mode]}/postgres'
        cur = self.running_binary()
        opts = shlex.split(f'-p {self.args.port} {self.args.server_opts}')
        if cur != want or (cur and self.running_opts() != opts):   # another binary, or other options
            if cur:
                subprocess.run([os.path.join(os.path.dirname(cur), 'pg_ctl'), '-D', self.args.pgdata, '-w',
                                'stop', '-m', 'fast'], check=True, capture_output=True)
            subprocess.run([f'{INSTALL[mode]}/pg_ctl', '-D', self.args.pgdata, '-w', '-l', self.args.pglog,
                            '-o', f'-p {self.args.port} {self.args.server_opts}', 'start'],
                           check=True, capture_output=True)
        self.mode = mode
        r = self.psql('SELECT version();')
        if r.returncode != 0:
            raise RuntimeError(r.stderr)

    def explain(self, sql, sets, analyze):
        pre = "SET max_parallel_workers_per_gather = %s;\n" % self.args.par
        for x in self.args.base_gucs.split(','):   # every statement, stock included
            if x:
                pre += "SET %s = '%s';\n" % tuple(x.split('=', 1))
        if analyze:
            pre += "SET statement_timeout = '%s';\n" % self.args.timeout
        q = pre + sets + "EXPLAIN (%sSUMMARY, FORMAT JSON) %s;\n" % ('ANALYZE, ' if analyze else '',
                                                                   sql.rstrip().rstrip(';'))
        r = self.psql(q, timeout=3600)
        if not r.stdout.strip():
            if 'statement timeout' in r.stderr:
                return None
            raise RuntimeError(r.stderr[-500:])
        return json.loads(r.stdout)[0]


def shape(n):
    kids = [shape(c) for c in n.get('Plans', [])]
    rel = n.get('Alias', '')
    return n['Node Type'] + (('(' + rel + ')') if rel else '') + (('[' + ', '.join(kids) + ']') if kids else '')


def score_file(args, mode, t, name, tag):
    """--scores: <dir>/<mode>/<template>/<query>.<tag>.jsonl, emptied; None without --scores"""
    if not args.scores:
        return None
    d = os.path.abspath(f'{args.scores}/{mode}/{t}')
    os.makedirs(d, exist_ok=True)
    f = f'{d}/{name}.{tag}.jsonl'
    open(f, 'w').close()
    return f


def run_query(srv, sql, configs, prof, args, t=None, name=None):
    srv.explain(sql, '', True)   # warm-up, not recorded
    row, timed = {}, {}
    for tag in ['pg'] + ([] if srv.mode == 'm0' else configs):
        try:
            st = '' if tag == 'pg' else robust_sets(srv.mode, prof, tag, args)
            sf = None if tag == 'pg' else score_file(args, srv.mode, t, name, tag)
            if sf:
                st += "SET score_filename = '%s';\n" % sf
            p = srv.explain(sql, st, False)
            sh = shape(p['Plan'])
            d = dict(cost=p['Plan']['Total Cost'], shape=sh, plan_ms=p['Planning Time'])
            if sf:
                lines = [x for x in open(sf) if x.strip()]
                if lines:
                    rec = json.loads(lines[-1])
                    d.update(score=rec.get('score'), score_complete=rec.get('score_complete'),
                             obj=rec.get('obj'))
            if sh not in timed:
                ms = []
                for _ in range(args.repeat):
                    r = srv.explain(sql, st, True)
                    ms.append(math.inf if r is None else r['Execution Time'])
                timed[sh] = statistics.median(ms)
            d['ms'] = timed[sh]
            d['same_as_pg'] = sh == row.get('pg', d)['shape']
            row[tag] = d
        except Exception as e:
            row[tag] = dict(err=str(e)[-300:])
    return row


def gm(xs):
    xs = [x for x in xs if x and math.isfinite(x) and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def report(res):
    rows = res['rows']
    modes = sorted({k.split('|')[0] for k in rows})
    cfgs = res['meta']['configs']
    print(f"{len(rows)} (mode, query) rows; meta: {json.dumps(res['meta'], ensure_ascii=False)}")
    for cfg in cfgs:
        print(f'\n== {cfg}: stock/robust execution (geomean, >1 = faster than stock), sums in s, planning sums in s')
        print('template  n  ' + '  '.join(f'{m}:speedup  {m}:exec  {m}:pg_exec  {m}:plan  {m}:pg_plan  {m}:same' for m in modes))
        temps = sorted({k.split('|')[1].rsplit('_testing', 1)[0] for k in rows}, key=lambda t: int(t.split('-')[0]))
        tot = {m: [[], 0, 0, 0, 0, 0] for m in modes}
        for t in temps + ['ALL']:
            line = [f'{t:8s}']
            for m in modes:
                rs = [v for k, v in rows.items() if k.startswith(m + '|') and (t == 'ALL' or k.split('|')[1].startswith(t + '_'))]
                rs = [r for r in rs if 'ms' in r.get(cfg, {}) and 'ms' in r.get('pg', {})]
                if t == 'ALL':
                    pass
                sp = gm([r['pg']['ms'] / r[cfg]['ms'] for r in rs if r[cfg]['ms'] > 0])
                line.append(f"{len(rs):3d} {sp:8.2f} {sum(r[cfg]['ms'] for r in rs) / 1e3:9.2f} {sum(r['pg']['ms'] for r in rs) / 1e3:9.2f}"
                            f" {sum(r[cfg]['plan_ms'] for r in rs) / 1e3:8.2f} {sum(r['pg']['plan_ms'] for r in rs) / 1e3:8.2f}"
                            f" {sum(r[cfg]['same_as_pg'] for r in rs):4d}")
            print('  '.join(line))
    scored = [c for c in cfgs if any('score' in v.get(c, {}) for v in rows.values())]
    for cfg in scored:
        print(f'\n== {cfg}: planner scores (each mode against its own error model): mean score (final relation, '
              f'main objective), mean score_complete (top join, against C*), and n')
        temps = sorted({k.split('|')[1].rsplit('_testing', 1)[0] for k in rows}, key=lambda t: int(t.split('-')[0]))
        print('template  ' + '  '.join(f'{m}:score  {m}:score_c  {m}:n' for m in modes if m != 'm0'))
        for t in temps + ['ALL']:
            line = [f'{t:8s}']
            for m in modes:
                if m == 'm0':
                    continue
                rs = [v[cfg] for k, v in rows.items() if k.startswith(m + '|') and cfg in v
                      and (t == 'ALL' or k.split('|')[1].startswith(t + '_'))]
                sc = [r['score'] for r in rs if r.get('score') is not None]
                scc = [r['score_complete'] for r in rs if r.get('score_complete') is not None]
                line.append(f"{statistics.mean(sc) if sc else float('nan'):10.4g} "
                            f"{statistics.mean(scc) if scc else float('nan'):10.4g} {len(sc):4d}")
            print('  '.join(line))
    errs = [(k, c) for k, v in rows.items() for c, d in v.items() if isinstance(d, dict) and 'err' in d]
    tos = [(k, c) for k, v in rows.items() for c, d in v.items() if isinstance(d, dict) and d.get('ms') == math.inf]
    print(f'\nerrors: {len(errs)} {errs[:5]}\ntimeouts: {len(tos)} {tos[:10]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--templates', default=TEMPLATES)
    ap.add_argument('--per', type=int, default=20)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--modes', default='m3,m1')
    ap.add_argument('--configs', default='cost0,cost8,pen0,pen8')
    ap.add_argument('--workload', default='cardinality')
    ap.add_argument('--profiles', default=f'{ROOT}/data/par2qo-ep/m3', help='<dir>/<workload>/<q>-0/')
    ap.add_argument('--queries', default=f'{ROOT}/data/par2qo-ep/imdb', help='<dir>/<q>-0_<workload>/raw_data/')
    ap.add_argument('--released', default=f'{ROOT}/PG-PAR2QO/code/data/imdb-new',
                    help='the released PAR2QO data (its training_400 queries are left out too)')
    ap.add_argument('--pgdata', default=f'{ROOT}/data/par2qo-ep/pgdata')
    ap.add_argument('--pglog', default=f'{ROOT}/data/par2qo-ep/pgdata.log')
    for m in MODES:
        ap.add_argument(f'--{m}_bin', default=default_bin(m), help=f'bin directory of the {m} installation')
    ap.add_argument('--host', default='/tmp')
    ap.add_argument('--user', default='postgres')
    ap.add_argument('--server_opts', default='-c max_worker_processes=16 -c allow_in_place_tablespaces=on')
    ap.add_argument('--port', type=int, default=55503)
    ap.add_argument('--db', default='imdb')
    ap.add_argument('--timeout', default='30s', help='statement_timeout of every timed execution')
    ap.add_argument('--par', default='8', help='max_parallel_workers_per_gather')
    ap.add_argument('--base_gucs', default='enable_bitmapscan=off,geqo=off',
                    help='a=b,c=d set for every statement (stock, warm-up and robust); default: no bitmap plans, '
                         'no GEQO (RobDP\'s join search does not run under GEQO)')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--bins', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--extra_gucs', default='', help='a=b,c=d added to every robust configuration')
    ap.add_argument('--scores', default='', help='record the planner\'s score lines (score_filename) under this '
                    'directory, and keep score / score_complete / obj in the rows')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()
    INSTALL.update({m: getattr(args, f'{m}_bin') for m in MODES})
    configs = args.configs.split(',')
    for c in configs:
        if c not in CONFIGS:
            sys.exit(f'unknown configuration {c}; known: {", ".join(CONFIGS)}')

    res = json.load(open(args.out)) if os.path.exists(args.out) else {'meta': {}, 'rows': {}}
    if args.report:
        report(res)
        return
    res['meta'] = dict(templates=args.templates, per=args.per, repeat=args.repeat, configs=configs,
                       workload=args.workload, samples=args.samples, bins=args.bins, timeout=args.timeout,
                       par=args.par, base_gucs=args.base_gucs, extra_gucs=args.extra_gucs, profiles=args.profiles,
                       scores=args.scores, mode_gucs={m: MODE_GUCS.get(m, {}) for m in args.modes.split(',')},
                       modes=args.modes, bins_dirs={m: INSTALL[m] for m in args.modes.split(',')})
    work = []
    for q in args.templates.split(','):
        t = f'{q}-0'
        for name, sql in select_queries(args.queries, args.workload, t, args.per, args.released):
            work.append((t, name, sql))
    if args.dry_run:
        for t in args.templates.split(','):
            names = [n for tt, n, _ in work if tt == f'{t}-0']
            print(f'{t}-0: {len(names)} queries: {", ".join(n.rsplit("_", 1)[1] for n in names)}')
        print(f'{len(work)} queries x modes {args.modes} x configs pg,{args.configs}')
        return

    srv = Server(args)
    t0 = time.time()
    for mode in args.modes.split(','):
        todo = [w for w in work if f'{mode}|{w[1]}' not in res['rows']]
        if not todo:
            continue
        srv.use(mode)
        for i, (t, name, sql) in enumerate(todo):
            q0 = time.time()
            prof = f'{args.profiles}/{args.workload}/{t}'
            row = run_query(srv, sql, configs, prof, args, t, name)
            row['wall_s'] = round(time.time() - q0, 2)
            res['rows'][f'{mode}|{name}'] = row
            tmp = args.out + '.tmp'
            json.dump(res, open(tmp, 'w'), indent=1)
            os.replace(tmp, args.out)
            print('%s %-18s %3d/%d %6.0fs | %s' % (mode, name, i + 1, len(todo), time.time() - t0, ' | '.join(
                '%s %s' % (k, ('%.1f' % v['ms']) if 'ms' in v else 'ERR') for k, v in row.items() if isinstance(v, dict))),
                flush=True)


if __name__ == '__main__':
    main()
