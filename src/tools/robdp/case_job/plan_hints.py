"""pg_hint_plan hints of the plans each planner picks, so that every plan can later be
run on one binary (stock PostgreSQL 16.2 with pg_hint_plan 1.6) and planning and
execution are measured apart.

    python3 plan_hints.py --out DIR [--modes m0,m1,m4] [--configs cost0,pen8]
        [--plan_repeat 3] [--analyze] [bench.py's query, server and robust options]
    python3 plan_hints.py --out DIR --from_plans BENCH_DIR [--modes ...]
    python3 plan_hints.py --hint PLAN.json [--rows]

Collection (the first form): the queries, profiles and settings are bench.py's
(template-major; the first --per leak-free test queries).  For every template and
mode the server on --pgdata is restarted with that mode's binaries; for every query
and tag (m0: pg = stock; the robust modes: --configs, plus pg with --stock_in_modes)
--warmup untimed EXPLAINs (default 0), then --plan_repeat EXPLAIN (SUMMARY, FORMAT
JSON) runs give the planning time (median) and the plan.  --analyze runs the first
of them as EXPLAIN ANALYZE (the same plan, plus one execution; not needed for the
hints).  A DIR containing {mode} gives every mode a directory of its own (e.g.
--out ~/experiments/{mode}-plans-1128); in each:
  hints.jsonl   one line per query: mode, query, template and, per tag, hint,
                hint_rows (the same with Rows hints; hint_rows_div: a partial node's 1 row too
                times the parallel divisor), core (see core_shape), shape,
                plan_ms, plan_runs, cost, stable (the same shape in every run),
                workers, warnings; or error
  plans/<template>/<query>.<tag>.json   the plan: EXPLAIN (SUMMARY, FORMAT JSON)
                output of the first run, as PostgreSQL prints it
  notes.md      what was collected, with which binary, source commit, settings,
                profiles and queries; a line per start and end of a run
  meta.jsonl    the command-line settings of every start
A rerun plans, per (mode, query), only the tags hints.jsonl does not have yet
(new --configs) or that failed (--keep_errors: not those); it appends a line with
the old tags and the new ones, and readers take the last line of a query.

Scores: with binaries that have the score_filename GUC (m1 and m4 from 2026-11-30),
every EXPLAIN of a robust tag appends the plan's score to
scores/<template>/<query>.<tag>.jsonl (one JSON line per run), and the tag's entry
in hints.jsonl gets score (the last line: score by the main objective, obj = the
scores by objectives 0..6 (m4: and 8), point_cost, level: m1 top_join / m4 final)
and score_stable (the same score in every run).  --no_scores: none.
--scores_only: no new plans; one EXPLAIN per planned tag without a score, which
gets score and score_shape_match (the plan of this EXPLAIN has the saved shape).

--from_plans: the same lines from a bench.py run's plan logs, without a server
(run 0 of each tag; a tag whose plan was reused from another tag of the same shape
takes that tag's plan, from_tag says which).  --hint: print the hint of one plan
(EXPLAIN (FORMAT JSON) output).

What a hint pins (pg_hint_plan 1.6 on PostgreSQL 16):
  - the join tree with outer and inner sides: Leading((outer inner)), nested;
  - every join's method: NestLoop / HashJoin / MergeJoin(rels);
  - Memoize or NoMemoize(rels) for every nested loop;
  - every scan: SeqScan(a) / IndexScan(a index) / IndexOnlyScan(a index) /
    BitmapScan(a indexes) / TidScan(a);
  - parallelism: Set(max_parallel_workers_per_gather W), W = the plan's largest
    Workers Planned (0 without Gather); with W > 0 Parallel(a W hard) for the
    parallel-aware scans and Parallel(a 0 hard) for the others;
  - Set(enable_X off) for what the plan does not use: Materialize, Memoize,
    Incremental Sort, Gather Merge, hashed aggregation;
  - hint_rows only: Rows(rels #n) for every join, so that the hinted planner sees
    the picking planner's row estimates (hash batches, Memoize sizes, Gather costs);
    a partial node under Gather counts its rows per process, the joinrel's are
    that times the parallel divisor.
What it cannot pin: where Gather / Gather Merge, Materialize and Sort go, whether
a nested loop memoizes its inner side (Memoize only allows it: run_hinted.py
repairs that with Rows), and everything else the executing planner derives from
its own estimates.  Whether a hinted
plan came out as picked is for the run: compare core_shape of both plans.
"""
import argparse
import gzip
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import m1m3  # noqa: E402
from m1m3 import CONFIGS, Server, shape  # noqa: E402

JOINS = {'Nested Loop': 'NestLoop', 'Hash Join': 'HashJoin', 'Merge Join': 'MergeJoin'}
SCANS = {'Seq Scan': 'SeqScan', 'Index Scan': 'IndexScan', 'Index Only Scan': 'IndexOnlyScan',
         'Bitmap Heap Scan': 'BitmapScan', 'Tid Scan': 'TidScan', 'Tid Range Scan': 'TidScan'}
# Set(... off) when the plan has none of these node types (hashed aggregation: below)
OFF_UNLESS = {'Materialize': 'enable_material', 'Memoize': 'enable_memoize',
              'Incremental Sort': 'enable_incremental_sort', 'Gather Merge': 'enable_gathermerge'}


def rels_str(rels):
    return ' '.join(sorted(rels))


def index_names(n):
    """the indexes under a bitmap heap scan"""
    out = [n['Index Name']] if 'Index Name' in n else []
    for c in n.get('Plans', []):
        out += index_names(c)
    return out


def parallel_divisor(workers):
    """get_parallel_divisor of costsize.c (parallel_leader_participation on): a partial path's rows are
    its rel's rows over this"""
    return workers + max(0.0, 1.0 - 0.3 * workers) if workers else 1.0


def is_partial(n):
    """whether n (under a Gather) is a partial path, whose Plan Rows are per process: a parallel-aware
    node, a join whose outer side is partial, a wrapper over a partial node; an inner side replicated
    in every process is not"""
    t = n['Node Type']
    if t in ('Gather', 'Gather Merge') or not n.get('Plans'):
        return bool(n.get('Parallel Aware'))
    if n.get('Parallel Aware'):
        return True
    kids = [c for c in n['Plans'] if c.get('Parent Relationship') not in ('InitPlan', 'SubPlan')]
    if t in JOINS:
        return is_partial(kids[0])
    return any(is_partial(c) for c in kids)


def unwrap(n):
    """the node below single-input wrappers (Hash, Materialize, Memoize, Sort, Gather, ...)"""
    while n['Node Type'] not in JOINS and n['Node Type'] not in SCANS and len(n.get('Plans', [])) == 1:
        n = n['Plans'][0]
    return n


class PlanHints:
    """walks one plan; hint() assembles the hint string"""

    def __init__(self, plan, rows=False):
        self.rows = rows
        self.joins, self.memo, self.scans, self.warnings = [], [], [], []
        self.outer = {}   # join rels -> rels of its outer side
        self.types, self.agg = set(), set()
        self.workers = 0
        root = plan['Plan'] if 'Plan' in plan else plan
        self.tree, self.rels = self.walk(root)

    def walk(self, n, div=1.0):
        """div: the parallel divisor of the Gather above n (Plan Rows of a partial node are per process)"""
        t = n['Node Type']
        self.types.add(t)
        if t == 'Aggregate':
            self.agg.add(n.get('Strategy'))
        if t in ('Gather', 'Gather Merge'):
            self.workers = max(self.workers, n.get('Workers Planned', 0))
            div = parallel_divisor(n.get('Workers Planned', 0))
        kids = [c for c in n.get('Plans', []) if c.get('Parent Relationship') not in ('InitPlan', 'SubPlan')]
        if len(kids) != len(n.get('Plans', [])):
            self.warnings.append(f'{t}: InitPlan/SubPlan not hinted')
        if t in JOINS:
            (lo, ro), (li, ri) = self.walk(kids[0], div), self.walk(kids[1], div)
            rels = ro | ri
            # the joinrel's rows, as Rows() sets them: per-process rows times the parallel divisor; but a
            # per-process 1 is a clamped estimate of anything up to 3.6, about 1 (rows) or the divisor (rows_div)
            mult = div if div > 1 and is_partial(n) else 1.0
            r = n['Plan Rows']
            self.joins.append((JOINS[t], rels, r * mult if r > 1 else r, r * mult))
            self.outer[frozenset(rels)] = ro
            if t == 'Nested Loop':
                self.memo.append((rels, kids[1]['Node Type'] == 'Memoize'))
            return (lo, li), rels
        if t in SCANS and 'Alias' in n:
            a = n['Alias']
            if t == 'Bitmap Heap Scan':
                hint = f"BitmapScan({a} {' '.join(index_names(n))})"
                self.types |= {c['Node Type'] for c in n.get('Plans', [])}
            elif 'Index Name' in n:
                hint = f"{SCANS[t]}({a} {n['Index Name']})"
            else:
                hint = f'{SCANS[t]}({a})'
            self.scans.append((a, hint, bool(n.get('Parallel Aware'))))
            return a, {a}
        if 'Alias' in n and not kids:      # function, values, CTE scans ...
            self.warnings.append(f'{t} on {n["Alias"]}: scan not hinted')
            return n['Alias'], {n['Alias']}
        if len(kids) == 1:
            return self.walk(kids[0], div)
        if not kids:
            return None, set()
        self.warnings.append(f'{t} with {len(kids)} inputs: only the first is hinted')
        for c in kids[1:]:
            self.walk(c, div)
        return self.walk(kids[0], div)

    def leading(self, tr):
        return tr if isinstance(tr, str) else f'({self.leading(tr[0])} {self.leading(tr[1])})'

    def hint(self):
        h = []
        if isinstance(self.tree, tuple):
            h.append(f'Leading({self.leading(self.tree)})')
        h += [f'{m}({rels_str(r)})' for m, r, *_ in self.joins]
        h += [f"{'Memoize' if m else 'NoMemoize'}({rels_str(r)})" for r, m in self.memo]
        h += [s for _, s, _ in self.scans]
        if self.workers:
            h += [f'Parallel({a} {self.workers if p else 0} hard)' for a, _, p in self.scans]
        if self.rows:
            h += [f'Rows({rels_str(r)} #{max(1, round(j[3] if self.rows == "div" else j[2]))})'
                  for j in self.joins for r in [j[1]]]
        h.append(f'Set(max_parallel_workers_per_gather {self.workers})')
        h += [f'Set({g} off)' for t, g in OFF_UNLESS.items() if t not in self.types]
        if 'Aggregate' in self.types and 'Hashed' not in self.agg and 'Mixed' not in self.agg:
            h.append('Set(enable_hashagg off)')
        return '/*+ ' + ' '.join(h) + ' */'


def core_shape(n):
    """the joins and scans of a plan with their methods, indexes, Memoize and parallel flags, without the
    wrappers: two plans with the same core_shape are the same plan as far as a hint can say"""
    n = unwrap(n['Plan'] if 'Plan' in n else n)
    t = n['Node Type']
    if t in JOINS:
        kids = [c for c in n['Plans'] if c.get('Parent Relationship') not in ('InitPlan', 'SubPlan')]
        memo = '+M' if t == 'Nested Loop' and kids[1]['Node Type'] == 'Memoize' else ''
        return f'{JOINS[t]}{memo}[{core_shape(kids[0])}, {core_shape(kids[1])}]'
    if 'Alias' in n:
        idx = ' '.join(index_names(n)) if t == 'Bitmap Heap Scan' else n.get('Index Name', '')
        return f"{SCANS.get(t, t)}{'*' if n.get('Parallel Aware') else ''}({n['Alias']}{' ' + idx if idx else ''})"
    return t


def describe(plan):
    ph = PlanHints(plan)
    hint = ph.hint()
    ph.rows = True
    hint_rows = ph.hint()
    ph.rows = 'div'
    return dict(hint=hint, hint_rows=hint_rows, hint_rows_div=ph.hint(), core=core_shape(plan), shape=shape(plan['Plan']),
                workers=ph.workers, cost=plan['Plan']['Total Cost'], warnings=ph.warnings)


DESC = {'m0': 'stock PostgreSQL 16.2', 'm1': 'v20, the robust planner of the paper (PG-Robust, branch old)',
        'm3': 'the m2 rewrite at tag robdp-m3', 'm4': 'the m2 rewrite at tag robdp-m4: m3 with robust_ppi_anchor = point',
        'm5': 'the m2 rewrite at tag robdp-m5: m4 with the top-join scores, C* for a missing C*_p, envelope files',
        'm6': 'm5 with robust_keep_features (on: m5; off: exactly add_path_limit + retain_path_limit paths, as v20)',
        'm7': 'm6 with robust_tie_break = original (tag robdp-m7): ties as v20 but reproducible (an objective\'s by '
              'a seeded random key, ProbNoPenalty\'s and the diversifications\' by the candidate order, Similarity '
              'from the least E[Cost])',
        'm8': 'm7 with the envelope speedup (tag robdp-m8: round replay + memo, the same envelope) and '
              'robust_keep_features off'}


def outdir(args, mode):
    return args.out.replace('{mode}', mode)


def build_info(bindir):
    """binary version, configure line and source commit of an install (via <ROOT>/build/<name>/config.log)"""
    info = dict(bin=bindir)
    try:
        info['version'] = subprocess.run([f'{bindir}/postgres', '--version'], capture_output=True,
                                         text=True).stdout.strip()
    except OSError as e:
        info['version'] = f'? ({e})'
    cl = f'{m1m3.ROOT}/build/{os.path.basename(os.path.dirname(bindir))}/config.log'
    src = None
    if os.path.exists(cl):
        for line in open(cl):
            if line.startswith('  $ ') and 'configure' in line:
                info['configure'] = line.strip()[2:]
                src = os.path.dirname(line.split()[1])
                break
    if src and os.path.exists(f'{src}/.git'):
        g = lambda *a: subprocess.run(['git', '-C', src] + list(a), capture_output=True, text=True).stdout.strip()  # noqa: E731
        info.update(src=src, commit=g('rev-parse', 'HEAD'), describe=g('describe', '--tags', '--always'),
                    branch=g('rev-parse', '--abbrev-ref', 'HEAD'),
                    modified=[x[3:] for x in subprocess.run(['git', '-C', src, 'status', '--short', '--untracked-files=no'],
                                                            capture_output=True, text=True).stdout.splitlines()][:20])
    return info


def write_notes(d, mode, args, work):
    """notes.md: written on the first start, a line appended on every later one (and the settings of a tag
    the notes do not describe yet)"""
    first = not os.path.exists(f'{d}/notes.md')
    known = '' if first else open(f'{d}/notes.md').read()
    with open(f'{d}/notes.md', 'a') as f:
        if not first:
            prof = f'{args.profiles}/{args.workload}/<template>'
            for tag in tags_of(mode, args):
                if f'tag `{tag}`' not in known:
                    st = bench.tag_sets(mode, tag, prof, args).strip().replace('\n', ' ')
                    f.write(f"- {time.strftime('%F %T')} new tag `{tag}`: {st}; first {args.per} test queries "
                            f"per template\n")
        if first:
            b = build_info(m1m3.INSTALL[mode])
            fp = f'{args.profiles}/{args.workload}/stats_fingerprint.txt'
            prof = f'{args.profiles}/{args.workload}/<template>'
            counts = ', '.join(f"{t.split('-')[0]}: {len(qs)}" for t, qs in work)
            f.write(f"# {mode} plans ({time.strftime('%Y-%m-%d')})\n\n"
                    f"Plans picked by **{mode}** ({DESC.get(mode, mode)}) for the PAR2QO JOB test queries "
                    f"({args.workload} workload), saved as JSON, with the pg_hint_plan hint that pins each plan, "
                    f"so that all plans can be run later on one binary (stock PostgreSQL 16.2 + pg_hint_plan). "
                    f"Collected by plan_hints.py (PG-Robust-v2/src/tools/robdp/case_job); nothing was executed"
                    f"{' (except one EXPLAIN ANALYZE per plan: --analyze)' if args.analyze else ''}.\n\n"
                    f"## Binary\n\n- bin: `{b['bin']}`\n- version: {b.get('version')}\n"
                    f"- configure: `{b.get('configure', '?')}`\n- source: `{b.get('src', '?')}`, branch "
                    f"{b.get('branch', '?')}, {b.get('describe', '?')} ({b.get('commit', '?')})\n"
                    + (f"- modified files at collection time: {', '.join(b['modified'])}\n" if b.get('modified') else '')
                    + "\n## Settings\n\n" + getattr(args, 'notes_extra', '')
                    + f"- every statement: max_parallel_workers_per_gather = {args.par}; "
                    + '; '.join(x.replace('=', ' = ') for x in args.base_gucs.split(',') if x) + '\n')
            for tag in tags_of(mode, args):
                st = bench.tag_sets(mode, tag, prof, args).strip().replace('\n', ' ')
                f.write(f"- tag `{tag}`: {st or 'stock planner, no robust settings'}\n")
            if mode != 'm0':
                f.write(f"- error profiles: `{prof}/` (the same profiles for every robust mode; "
                        f"{args.samples} scenarios, {args.bins} bins, seed {args.seed})\n")
                if os.path.exists(fp):
                    f.write(f"- profile statistics fingerprint (`{fp}`): "
                            + ' / '.join(open(fp).read().splitlines()[:2]) + '\n')
            f.write(f"- planning time: median of {args.plan_repeat} EXPLAIN runs after {args.warmup} warm-up(s)\n"
                    f"\n## Queries\n\n- templates {','.join(t.split('-')[0] for t, _ in work)} "
                    f"(skipped: {args.skip or 'none'})\n"
                    f"- per template the first {args.per} test queries of `<template>_testing.json`"
                    + ('' if args.keep_leaked else ', after dropping test queries whose SQL also occurs in the '
                       'training data (training_50/400 and the released training_400)')
                    + f"\n- {sum(len(qs) for _, qs in work)} queries; per template: {counts}\n"
                    "\n## Files\n\n"
                    "- `hints.jsonl`: one line per query: mode, query, template and, per tag, hint (pg_hint_plan "
                    "comment), hint_rows (the same plus Rows hints with this planner's join estimates), hint_rows_div (Rows with a partial "
                    "node's 1 row times the parallel divisor), core "
                    "(joins/scans/methods/indexes, for checking a hinted plan), shape, plan_ms (median), plan_runs, "
                    "cost, stable (same plan in every run), workers, warnings, score, score_stable; or error\n"
                    "- `plans/<template>/<query>.<tag>.json`: EXPLAIN (SUMMARY, FORMAT JSON) output of the first run\n"
                    "- `scores/<template>/<query>.<tag>.jsonl`: the planner's score of the plan, one line per EXPLAIN "
                    "(score_filename): score (main objective), obj (objectives 0..6, m4 also 8), point_cost, "
                    "level (m1: the top join relation against the pass-1 envelope; m4: the final relation)\n"
                    "- `meta.jsonl`: the command-line settings of every start\n\n## Runs\n\n")
        f.write(f"- {time.strftime('%F %T')} start: {sum(len(qs) for _, qs in work)} queries, modes {args.modes}, "
                f"tags {','.join(tags_of(mode, args))}\n")


def notes_end(d, n, errors, unstable, hours):
    with open(f'{d}/notes.md', 'a') as f:
        f.write(f"- {time.strftime('%F %T')} end: {n} queries planned in {hours:.2f} h; {errors} tag errors, "
                f"{unstable} unstable plans\n")


# A plan's description (describe()): in a hints.jsonl line only the first tag of a query with that plan carries
# it; a later tag with the same plan has 'plan_of': that tag instead (with 100+ tags per query, as m1m3.PAPER,
# the lines would otherwise be ~1 MB).  unpack_row restores the fields (the same string objects).
PLAN_FIELDS = ('hint', 'hint_rows', 'hint_rows_div', 'core', 'shape', 'workers', 'cost', 'warnings')


def pack_row(row):
    """the hints.jsonl line of a row: repeated plan descriptions replaced by 'plan_of'"""
    out, first = {}, {}
    for k, v in row.items():
        if isinstance(v, dict) and 'error' not in v and 'plan_of' not in v and all(f in v for f in PLAN_FIELDS[:5]):
            key = json.dumps([v.get(f) for f in PLAN_FIELDS])
            if key in first:
                v = dict({f: x for f, x in v.items() if f not in PLAN_FIELDS}, plan_of=first[key])
            else:
                first[key] = k
        out[k] = v
    return out


def unpack_row(row):
    """a hints.jsonl line with its 'plan_of' tags given their plan's fields again"""
    for k, v in row.items():
        if isinstance(v, dict) and 'plan_of' in v:
            ref = row[v['plan_of']]
            row[k] = dict({f: ref[f] for f in PLAN_FIELDS if f in ref},
                          **{f: x for f, x in v.items() if f != 'plan_of'})
    return row


def load_last(out):
    """the last hints.jsonl line of every (mode, query): {'mode|query': row}, unpacked"""
    last = {f"{r['mode']}|{r['query']}": r for r in bench.jsonl(f'{out}/hints.jsonl')}
    return {k: unpack_row(r) for k, r in last.items()}


def missing_tags(row, tags, redo_errors):
    """the tags a query still needs: not planned yet, or (redo_errors) failed"""
    return [g for g in tags if not isinstance((row or {}).get(g), dict) or (redo_errors and 'error' in row[g])]


def load_done(out, redo_errors=False):
    """the (mode, query) pairs in hints.jsonl; with redo_errors not those whose last line has a tag error
    (a rerun plans them again and appends a line: readers take the last line of a query)"""
    err = {f"{r['mode']}|{r['query']}": any(isinstance(v, dict) and 'error' in v for v in r.values())
           for r in bench.jsonl(f'{out}/hints.jsonl')}
    return {k for k, e in err.items() if not (redo_errors and e)}


def score_tags(row, tags):
    """--scores_only: the planned tags of a query without a score"""
    return [g for g in tags if isinstance((row or {}).get(g), dict) and 'error' not in row[g] and 'score' not in row[g]]


def has_score_guc(srv):
    r = srv.psql("SELECT count(*) FROM pg_settings WHERE name = 'score_filename';")
    return r.returncode == 0 and r.stdout.strip() == '1'


def score_file(d, t, name, tag):
    """scores/<template>/<query>.<tag>.jsonl, emptied"""
    os.makedirs(f'{d}/scores/{t}', exist_ok=True)
    f = os.path.abspath(f'{d}/scores/{t}/{name}.{tag}.jsonl')
    open(f, 'w').close()
    return f


def read_scores(f):
    """(the last score line, the same score in every line) of a score file"""
    recs = [json.loads(x) for x in open(f) if x.strip()]
    if not recs:
        raise RuntimeError(f'no score line in {f}')
    return recs[-1], len({json.dumps(r, sort_keys=True) for r in recs}) == 1


def tags_of(mode, args):
    return ['pg'] if mode == 'm0' else (['pg'] if args.stock_in_modes else []) + args.configs.split(',')


def save_plan(d, t, name, tag, p):
    os.makedirs(f'{d}/plans/{t}', exist_ok=True)
    with open(f'{d}/plans/{t}/{name}.{tag}.json', 'w') as f:
        json.dump([p], f)


# robustselect.c robust_objective_needs_envelope: the main objectives without a penalty / excess loss, and the
# retain strategies (those, or diversifiers 7 and 16) that do not compare to the envelope
NO_ENVELOPE = {2, 3, 4, 5, 8, 17, 18}
NO_ENVELOPE_RETAIN = NO_ENVELOPE | {7, 16}
ENVELOPE_MODES = ('m5', 'm6', 'm7', 'm8')   # binaries with robust_envelope_load_file


def tag_needs_envelope(mode, tag):
    """does (mode, tag) run the envelope rounds (and so can load them from a file)?"""
    if mode not in ENVELOPE_MODES or tag not in CONFIGS:
        return False
    o, strat, ret, _ = CONFIGS[tag]
    return o not in NO_ENVELOPE or (ret > 0 and strat not in NO_ENVELOPE_RETAIN)


def envelope_file(args, mode, t, name, tag):
    """with args.envelope_dir (env_collect.py's <exp>/envelopes/<mode>): the query's envelope file, for the
    tags that need one; None otherwise"""
    d = getattr(args, 'envelope_dir', None)
    if not d or not tag_needs_envelope(mode, tag):
        return None
    return f'{d}/{t}/{name}.jsonl'


def check_profiles(args, modes, temps):
    """robust modes plan on the error profiles: stop unless every template has its directory, non-empty"""
    if all(m == 'm0' for m in modes):
        return
    base = f'{args.profiles}/{args.workload}'
    missing = [t for t in temps if not os.path.isdir(f'{base}/{t}') or not os.listdir(f'{base}/{t}')]
    if missing:
        sys.exit(f"no error profiles for {', '.join(missing)} in {base}/ (expected {base}/<template>/, "
                 f"--profiles is the directory that holds {args.workload}/)")


def collect(args):
    skip = set(args.skip.split(',')) - {''}
    temps = [q for q in args.templates.split(',') if q and q not in skip]
    modes = args.modes.split(',')
    work = [(f'{q}-0', bench.queries_for(args, f'{q}-0')) for q in temps]
    for m in modes:
        if not os.path.exists(f'{m1m3.INSTALL[m]}/postgres'):
            sys.exit(f'no {m} binaries in {m1m3.INSTALL[m]} (--{m}_bin)')
    check_profiles(args, modes, [t for t, _ in work])
    last, res = {}, {}
    for m in modes:
        d = outdir(args, m)
        os.makedirs(d, exist_ok=True)
        with open(f'{d}/meta.jsonl', 'a') as f:
            f.write(json.dumps(dict(vars(args), templates=','.join(temps), started=time.strftime('%F %T'),
                                    bin_dirs={x: m1m3.INSTALL[x] for x in modes})) + '\n')
        write_notes(d, m, args, work)
        last.update(load_last(d))
        res[m] = bench.open_append(f'{d}/hints.jsonl')
    scores_only = getattr(args, 'scores_only', False)
    if scores_only:
        need = {f'{m}|{name}': score_tags(last.get(f'{m}|{name}'), [g for g in tags_of(m, args) if g != 'pg'])
                for _, qs in work for m in modes for name, _ in qs}
    else:
        need = {f'{m}|{name}': missing_tags(last.get(f'{m}|{name}'), tags_of(m, args), not args.keep_errors)
                for _, qs in work for m in modes for name, _ in qs}
    todo_total = sum(1 for v in need.values() if v)
    print(f'{sum(len(qs) for _, qs in work)} queries x modes {",".join(modes)}; {todo_total} (mode, query) pairs '
          f'to plan; hints in ' + ', '.join(f'{outdir(args, m)}/hints.jsonl' for m in modes), flush=True)
    srv = Server(args)
    t0, n = time.time(), 0
    stats = {m: [0, 0, 0] for m in modes}   # queries, tag errors, unstable
    for t, qs in work:
        prof = f'{args.profiles}/{args.workload}/{t}'
        for mode in modes:
            todo = [(name, sql) for name, sql in qs if need[f'{mode}|{name}']]
            if not todo:
                continue
            srv.use(mode)
            d_out = outdir(args, mode)
            scores = not getattr(args, 'no_scores', False) and has_score_guc(srv)
            if scores_only and not scores:
                sys.exit(f'--scores_only: the {mode} binaries in {m1m3.INSTALL[mode]} have no score_filename')
            for name, sql in todo:
                # the line carries the tags planned before too: readers take the last line of a query
                row = dict(last.get(f'{mode}|{name}') or dict(mode=mode, query=name, template=t))
                for tag in need[f'{mode}|{name}']:
                    try:
                        st = bench.tag_sets(mode, tag, prof, args)
                        ef = envelope_file(args, mode, t, name, tag)
                        if ef:   # the envelope rounds read from env_collect.py's file
                            if not os.path.exists(ef):
                                raise RuntimeError(f'no envelope file {ef}: run env_collect.py first')
                            st += f"SET robust_envelope_load_file = '{ef}';\n"
                        sf = None
                        if scores and tag != 'pg':
                            sf = score_file(d_out, t, name, tag)
                            st += f"SET score_filename = '{sf}';\n"
                        if scores_only:
                            p = srv.explain(sql, st, False)
                            d = dict(row[tag])
                            d['score'], _ = read_scores(sf)
                            d['score_shape_match'] = shape(p['Plan']) == d['shape']
                            row[tag] = d
                            continue
                        for _ in range(args.warmup):
                            srv.explain(sql, st, False)
                        runs, shapes, d = [], set(), None
                        if args.analyze:
                            p = srv.explain(sql, st, True)
                            if p is None:
                                raise RuntimeError(f'EXPLAIN ANALYZE hit the {args.timeout} timeout')
                            d = describe(p)
                            d['exec_ms'] = p['Execution Time']
                            runs.append(p['Planning Time'])
                            shapes.add(d['shape'])
                            save_plan(d_out, t, name, tag, p)
                        while len(runs) < args.plan_repeat:
                            p = srv.explain(sql, st, False)
                            if d is None:
                                d = describe(p)
                                save_plan(d_out, t, name, tag, p)
                            runs.append(p['Planning Time'])
                            shapes.add(shape(p['Plan']))
                        d.update(plan_ms=statistics.median(runs), plan_runs=runs, stable=len(shapes) == 1)
                        if ef:
                            d['envelope_file'] = ef
                        if sf:
                            d['score'], d['score_stable'] = read_scores(sf)
                        row[tag] = d
                        stats[mode][2] += not d['stable']
                    except Exception as e:  # noqa: BLE001 (recorded per tag)
                        if scores_only:   # keep the plan; a rerun tries the score again
                            row[tag] = dict(row[tag], score_error=str(e)[-500:])
                        else:
                            row[tag] = dict(error=str(e)[-500:])
                        stats[mode][1] += 1
                res[mode].write(json.dumps(pack_row(row)) + '\n')
                res[mode].flush()
                stats[mode][0] += 1
                n += 1
                el = time.time() - t0
                eta = el / n * (todo_total - n)
                cells = ' | '.join((f"{k} score {v['score']['score']:.6g}{'' if v.get('score_shape_match') else ' OTHER PLAN'}"
                                    if scores_only and 'score' in v and v['score'].get('score') is not None else
                                    f"{k} {v['plan_ms']:.0f}ms{'' if v['stable'] else ' UNSTABLE'}"
                                    + (f" score {v['score']['score']:.6g}" if (v.get('score') or {}).get('score') is not None else ''))
                                   if 'plan_ms' in v else f"{k} ERR {v['error'][-80:]!r}"
                                   for k, v in row.items() if isinstance(v, dict) and k in need[f'{mode}|{name}'])
                print('%s %-16s %5d/%d %s ETA %dh%02dm | %s' % (mode, name, n, todo_total,
                                                             time.strftime('%H:%M:%S', time.gmtime(el)),
                                                             eta // 3600, eta % 3600 // 60, cells), flush=True)
    for m in modes:
        res[m].close()
        notes_end(outdir(args, m), *stats[m], (time.time() - t0) / 3600)
    print(f'done in {(time.time() - t0) / 3600:.2f} h', flush=True)


def from_plans(args):
    """hints.jsonl lines from a bench.py run (its plans/ and results.jsonl)"""
    modes = args.modes.split(',')
    rows = bench.load_rows(args.from_plans)
    n = 0
    for mode in modes:
        d = f'{args.from_plans}/plans/{mode}'
        if not os.path.isdir(d):
            print(f'no plans for {mode} in {d}')
            continue
        os.makedirs(outdir(args, mode), exist_ok=True)
        done = load_done(outdir(args, mode))
        res = bench.open_append(f'{outdir(args, mode)}/hints.jsonl')
        for fn in sorted(os.listdir(d)):
            first = {}
            for line in gzip.open(f'{d}/{fn}', 'rt'):
                r = json.loads(line)
                if r['run'] == 0:
                    first.setdefault((r['query'], r['tag']), r['plan'])
            for q in sorted({q for q, _ in first}):
                if f'{mode}|{q}' in done:
                    continue
                bench_row = rows.get(f'{mode}|{q}', {})
                row = dict(mode=mode, query=q, template=fn.split('.')[0])
                for tag in tags_of(mode, args):
                    b = bench_row.get(tag, {})
                    src = b.get('reused_from') or tag
                    if (q, src) not in first:
                        row[tag] = dict(error=f'no plan of {src} in {d}/{fn}')
                        continue
                    x = describe(first[(q, src)])
                    x.update(plan_ms=b.get('plan_ms'), from_tag=src, exec_ms=b.get('exec_ms'))
                    row[tag] = x
                res.write(json.dumps(row) + '\n')
                n += 1
        res.close()
    print(f'{n} (mode, query) lines added under {args.out}')


def compact(d, drop):
    """rewrite DIR/hints.jsonl with one line per (mode, query), its last, without the tags in drop (so that a
    rerun plans them again); the old file stays as hints.jsonl.bak"""
    path = f'{d}/hints.jsonl'
    last = load_last(d)
    n_drop = 0
    with open(path + '.tmp', 'w') as f:
        for r in last.values():
            for g in drop:
                n_drop += r.pop(g, None) is not None
            f.write(json.dumps(r) + '\n')
    os.replace(path, path + '.bak')
    os.replace(path + '.tmp', path)
    with open(f'{d}/notes.md', 'a') as f:
        f.write(f"- {time.strftime('%F %T')} compacted hints.jsonl: {len(last)} queries"
                + (f", dropped tags {','.join(drop)} ({n_drop} plans) to plan them again" if drop else '') + '\n')
    print(f'{path}: {len(last)} lines (old file: {path}.bak); dropped {n_drop} tag plans ({",".join(drop) or "none"})')


def add_score_args(ap):
    ap.add_argument('--no_scores', action='store_true', help='do not record the planner\'s score (score_filename)')
    ap.add_argument('--scores_only', action='store_true', help='no new plans: one EXPLAIN per planned tag without a '
                    'score records its score (binaries with score_filename)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if '--compact' in sys.argv:
        ap.add_argument('--compact', required=True, help='a plans directory with hints.jsonl, e.g. .../plans-1128/m1')
        ap.add_argument('--drop_tags', default='', help='tags to remove, e.g. prob0 (a rerun plans them again)')
        args = ap.parse_args()
        compact(args.compact, [g for g in args.drop_tags.split(',') if g])
        return
    if '--hint' in sys.argv:
        ap.add_argument('--hint', required=True)
        ap.add_argument('--rows', action='store_true')
        args = ap.parse_args()
        p = json.load(open(args.hint))
        p = p[0] if isinstance(p, list) else p
        d = describe(p)
        print(d['hint_rows' if args.rows else 'hint'])
        print('core:', d['core'])
        for w in d['warnings']:
            print('warning:', w)
        return
    bench.add_common_args(ap)
    ap.set_defaults(modes='m0,m1,m4', warmup=0, skip='7,19,24,29')
    ap.add_argument('--plan_repeat', type=int, default=3, help='EXPLAIN runs per tag; planning time = their median')
    ap.add_argument('--analyze', action='store_true', help='the first run is EXPLAIN ANALYZE (records exec_ms)')
    ap.add_argument('--keep_errors', action='store_true', help='a rerun skips queries with tag errors too '
                    '(default: plans them again)')
    ap.add_argument('--from_plans', help='a bench.py --out directory: hints from its plan logs, no server')
    add_score_args(ap)
    args = ap.parse_args()
    m1m3.INSTALL.update({m: getattr(args, f'{m}_bin') for m in m1m3.MODES})
    for c in args.configs.split(','):
        if c not in CONFIGS:
            sys.exit(f'unknown configuration {c}; known: {", ".join(CONFIGS)}')
    if args.from_plans:
        from_plans(args)
    else:
        collect(args)


if __name__ == '__main__':
    main()
