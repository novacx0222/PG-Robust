"""Step 1 of 3: the envelope of every query, computed once and saved as files (m5 binaries).

    python3 env_collect.py --exp EXP --pg m5 --conf PAPER.conf --profiles DIR
        [--templates 1,2,...] [--skip 29] [--per 200] [--parallel 4] [--set k=v,...]
        [--env_config pen0] [--status]

The envelope (C*(U, s) and C*_p(U, s) of every relation U and scenario s) comes from the
envelope rounds: one plain dynamic program per error scenario, which select nothing.  So it
does not depend on the configuration (objective, add_path_limit, retain, tau): one file per
query serves pen0, pen8, prob0, ... (plan_collect.py, step 2, loads it in place of the
rounds).  It does depend on the binary, the server configuration, the parallel workers, the
error scenarios (profiles, --samples, --bins, --seed) and the robust GUCs: those make the
fingerprint, EXP/envelopes/<pg>/meta.json, which step 2 checks; a rerun with other settings
stops (use another --exp).

Per query (template by template), on the server on --pgdata, started as gen_plans.py does
(EXP/conf/<pg>.conf: the paper's conf with --parallel and --set):
  1. EXPLAIN with --env_config and robust_envelope_save_file: the rounds run and their
     envelope goes to <query>.jsonl.tmp, which is checked (every block complete) and renamed
     to EXP/envelopes/<pg>/<template>/<query>.jsonl;
  2. EXPLAIN with robust_envelope_load_file = that file: loading works, and gives the same
     plan (same_plan); env_ms = planning time 1 - planning time 2 (the rounds' cost).
EXP/envelopes/<pg>/index.jsonl: one line per query (the last one counts): query, template,
file, status (ok / error), searches, entries, bytes, plan_ms_rounds, plan_ms_load, env_ms,
same_plan, error.

Resumable: a query is done when its last index line is ok and its file has that size; a
rerun (also with a larger --per or more --templates) does the rest, errors included.  A run
killed midway leaves at most a .tmp file, which the rerun replaces.  Before: the settings
against meta.json, the profiles, the binary has the GUC, how many are done / to do.  After:
per template ok / expected, the errors, the files' total size.  --status: only the counts,
no server.
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import gen_plans  # noqa: E402
import m1m3  # noqa: E402
import plan_hints  # noqa: E402
from m1m3 import shape  # noqa: E402


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# Modes that plan with another mode's envelope files: m6 = m5 + robust_keep_features, which acts only in the
# main pass's selection; the envelope rounds select nothing, so m5's rounds and files are m6's too (m6 with
# the switch on plans as m5 bit for bit); m7 = m6 + robust_tie_break = original, the same (ties are the
# selection's).  env_collect.py does not run these modes; plan_collect.py checks
# and loads the source mode's envelopes, its fingerprint (the m5 binary's md5 included) as it was saved.
ENV_SOURCE = {'m6': 'm5', 'm7': 'm5'}


def fingerprint(args, mode):
    """what the envelope depends on (plan_collect.py compares it with meta.json); for a mode of ENV_SOURCE, its
    source mode's"""
    mode = ENV_SOURCE.get(mode, mode)
    return dict(
        mode=mode, postgres_md5=md5_file(f'{m1m3.INSTALL[mode]}/postgres'),
        paper_conf_md5=md5_file(args.conf), parallel=args.parallel, set=args.set,
        base_gucs=args.base_gucs, samples=args.samples, bins=args.bins, seed=args.seed,
        profiles=os.path.abspath(os.path.expanduser(args.profiles)), workload=args.workload,
        extra_gucs=args.extra_gucs, mode_gucs=getattr(args, f'{mode}_gucs'),
        queries=os.path.abspath(os.path.expanduser(args.queries)), keep_leaked=args.keep_leaked)


def env_dir(exp, mode):
    return os.path.join(exp, 'envelopes', ENV_SOURCE.get(mode, mode))


def check_meta(d, fp, write):
    """stop if d/meta.json has another fingerprint; write it if missing (write)"""
    path = f'{d}/meta.json'
    if os.path.exists(path):
        old = json.load(open(path))['fingerprint']
        diff = {k: (old.get(k), v) for k, v in fp.items() if old.get(k) != v}
        if diff:
            sys.exit(f'{path} was saved with other settings, so its envelopes do not fit these ones:\n'
                     + '\n'.join(f'  {k}: saved {a!r}, now {b!r}' for k, (a, b) in diff.items())
                     + '\nuse the same settings, or another --exp (a rebuilt binary counts as another one)')
    elif write:
        os.makedirs(d, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(dict(fingerprint=fp, created=time.strftime('%F %T')), f, indent=1)
    elif not os.path.isdir(d):
        sys.exit(f'no envelopes in {d}: run env_collect.py first')


def load_index(d):
    """{query: last index line}"""
    return {r['query']: r for r in bench.jsonl(f'{d}/index.jsonl')} if os.path.exists(f'{d}/index.jsonl') else {}


def is_done(d, r):
    """an ok index line whose file is there, with its size"""
    if not r or r.get('status') != 'ok':
        return False
    f = os.path.join(d, r['file'])
    return os.path.exists(f) and os.path.getsize(f) == r['bytes']


def check_file(path):
    """(searches, entries) of an envelope file; raises if a block is cut off or a line is not JSON"""
    searches = entries = remaining = 0
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            o = json.loads(line)
            if remaining == 0:
                if 'search' not in o or o['search'] != searches:
                    raise RuntimeError(f'{path} line {n}: header of search {searches} expected')
                remaining = o['entries']
                searches += 1
                continue
            if 'cost' not in o or 'relids' not in o:
                raise RuntimeError(f'{path} line {n}: not a relation line')
            remaining -= 1
            entries += 1
    if remaining:
        raise RuntimeError(f'{path}: cut off ({remaining} relation lines missing)')
    return searches, entries


def status(d, work):
    """per template [ok, error, todo]"""
    idx = load_index(d)
    out = {}
    for t, qs in work:
        c = out.setdefault(t, [0, 0, 0])
        for name, _ in qs:
            r = idx.get(name)
            c[0 if is_done(d, r) else 1 if r and r.get('status') == 'error' else 2] += 1
    return out


def print_status(d, work, title):
    st = status(d, work)
    tot = [sum(c[i] for c in st.values()) for i in range(3)]
    print(f'{title}: {tot[0]} ok, {tot[1]} with an error, {tot[2]} not done, of {sum(tot)} queries ({d})')
    print('   per template ok/queries: ' + ', '.join(f"{t.split('-')[0]}: {c[0]}/{sum(c)}" for t, c in st.items()))
    return tot


def collect(args, mode, work):
    d = env_dir(args.out_root, mode)
    a, srv, _ = gen_plans.start(args, mode)
    r = srv.psql("SELECT count(*) FROM pg_settings WHERE name IN ('robust_envelope_save_file', "
                 "'robust_envelope_load_file');")
    if r.returncode != 0 or r.stdout.strip() != '2':
        sys.exit(f'the {mode} binaries in {m1m3.INSTALL[mode]} have no robust_envelope_save_file / _load_file '
                 '(build robdp-m5 or later)')
    idx = load_index(d)
    todo = [(t, name, sql) for t, qs in work for name, sql in qs if not is_done(d, idx.get(name))]
    print(f'{len(todo)} queries to do', flush=True)
    out = bench.open_append(f'{d}/index.jsonl')
    t0, n, errors = time.time(), 0, 0
    for t, name, sql in todo:
        prof = f'{args.profiles}/{args.workload}/{t}'
        os.makedirs(f'{d}/{t}', exist_ok=True)
        rel = f'{t}/{name}.jsonl'
        final, tmp = f'{d}/{rel}', f'{d}/{rel}.tmp'
        rec = dict(query=name, template=t, file=rel)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
            sets = bench.tag_sets(mode, args.env_config, prof, a)
            p1 = srv.explain(sql, sets + f"SET robust_envelope_save_file = '{tmp}';\n", False)
            if not os.path.exists(tmp):      # no join search ran the rounds: nothing to load either
                open(tmp, 'w').close()
            searches, entries = check_file(tmp)
            os.replace(tmp, final)
            p2 = srv.explain(sql, sets + f"SET robust_envelope_load_file = '{final}';\n", False)
            rec.update(status='ok', searches=searches, entries=entries, bytes=os.path.getsize(final),
                       plan_ms_rounds=p1['Planning Time'], plan_ms_load=p2['Planning Time'],
                       env_ms=round(p1['Planning Time'] - p2['Planning Time'], 3),
                       same_plan=shape(p1['Plan']) == shape(p2['Plan']))
            if not rec['same_plan']:
                rec['warning'] = 'the plan with the loaded envelope differs from the one with the rounds'
        except Exception as e:  # noqa: BLE001 (recorded per query)
            rec.update(status='error', error=str(e)[-500:])
            errors += 1
        rec['at'] = time.strftime('%F %T')
        out.write(json.dumps(rec) + '\n')
        out.flush()
        n += 1
        el = time.time() - t0
        eta = el / n * (len(todo) - n)
        what = (f"env {rec['env_ms']:.0f}ms, load {rec['plan_ms_load']:.0f}ms, {rec['entries']} rels"
                + ('' if rec['same_plan'] else ' OTHER PLAN')) if rec['status'] == 'ok' else \
            f"ERR {rec['error'][-100:]!r}"
        print('%s %-18s %5d/%d %s ETA %dh%02dm | %s' % (mode, name, n, len(todo),
                                                       time.strftime('%H:%M:%S', time.gmtime(el)),
                                                       eta // 3600, eta % 3600 // 60, what), flush=True)
    out.close()
    return n, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen_plans.add_args(ap, out=False)
    ap.add_argument('--exp', required=True, help='experiment directory (envelopes go to EXP/envelopes/<pg>/)')
    ap.add_argument('--env_config', default='pen0', help='a configuration that runs the rounds (any: the '
                    'envelope is the same; pen0 has the cheapest main pass)')
    ap.add_argument('--status', action='store_true', help='print what is done, no server')
    args = ap.parse_args()
    args.configs = args.env_config
    modes = gen_plans.finish_args(args, args.exp)
    m1m3.exp_workload(args.out_root, args.workload, write=not args.status)
    for m in modes:
        if m not in plan_hints.ENVELOPE_MODES:
            sys.exit(f'--pg {m}: envelope files need {"/".join(plan_hints.ENVELOPE_MODES)} binaries')
        if m in ENV_SOURCE:
            sys.exit(f'--pg {m} plans with the envelopes of {ENV_SOURCE[m]}: run env_collect.py --pg {ENV_SOURCE[m]}')
    if not plan_hints.tag_needs_envelope(modes[0], args.env_config):
        sys.exit(f'--env_config {args.env_config} does not run the envelope rounds: take pen0, pen8 or prob0')
    skip = set(args.skip.split(',')) - {''}
    temps = [f'{q}-0' for q in args.templates.split(',') if q and q not in skip]
    plan_hints.check_profiles(args, modes, temps)
    work = [(t, bench.queries_for(args, t)) for t in temps]
    for mode in modes:
        d = env_dir(args.out_root, mode)
        if os.path.islink(d) and not args.status:
            sys.exit(f'{d} is a link to {os.path.realpath(d)} (exp_fork.py: read-only, from the source experiment)')
        check_meta(d, fingerprint(args, mode), write=not args.status)
        before = print_status(d, work, f'== {mode} before')
        if args.status or before[0] == sum(before):
            continue
        t0 = time.time()
        n, errors = collect(args, mode, work)
        after = print_status(d, work, f'== {mode} after ({n} done in {(time.time() - t0) / 3600:.2f} h, {errors} errors)')
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs)
        print(f'   files: {size / 1e6:.1f} MB in {d}')
        idx = load_index(d)
        bad = [r for t, qs in work for q, _ in qs for r in [idx.get(q)] if r and r.get('status') == 'error']
        for r in bad[:10]:
            print(f"   error {r['query']}: {r['error'][-200:]}")
        other = sum(1 for t, qs in work for q, _ in qs if (idx.get(q) or {}).get('same_plan') is False)
        if other:
            print(f'   WARNING: {other} queries planned differently with the loaded envelope')
        if after[0] != sum(after):
            print(f'   not complete: rerun the same command ({after[1]} errors, {after[2]} not done)')


if __name__ == '__main__':
    main()
