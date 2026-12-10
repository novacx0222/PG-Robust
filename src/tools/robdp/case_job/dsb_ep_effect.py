"""Do the DSB error profiles take effect?  EXPLAIN only (no execution, no restart).

    python3 dsb_ep_effect.py [--templates spj] [--per 3] [--config ep] [--port 55504]

For the first --per test queries of each template (m1m3.select_queries), plans each query
three times on the running server:
  pg      robust planning off (PostgreSQL's plan)
  noprof  the robust configuration with error_profile_path = '' (no profile: every
          scenario is the point estimate)
  prof    the same with the template's profiles (<profiles>/<workload>/<t>-0)
and reports, from the robust_debug_dump events of 'prof': the querylets that drew errors
(draw events: their profile files were found and read), the querylets without a profile,
the relations whose rows vary across the scenarios, and whether the plan differs from pg
and from noprof.  Profiles take effect when every querylet draws, rows vary, and some plans
change; noprof should draw nothing.
"""
import argparse
import collections
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsb_ep  # noqa: E402
import m1m3  # noqa: E402


def psql(args, sql):
    p = subprocess.run([args.psql, '-X', '-q', '-At', '-h', args.host, '-p', str(args.port), '-U', args.user,
                        '-d', args.db], input=sql, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[-400:])
    return p.stdout, p.stderr


def events(err):
    for line in err.splitlines():
        i = line.find('ROBDP {')
        if i >= 0:
            yield json.loads(line[i + 6:])


def explain(args, sql, sets, dump=False):
    pre = f"SET max_parallel_workers_per_gather = {args.par}; SET enable_bitmapscan = off; SET geqo = off;\n"
    if dump:
        sets += "SET robust_debug_dump = on; SET client_min_messages = log;\n"
    out, err = psql(args, pre + sets + 'EXPLAIN (FORMAT JSON) ' + sql.rstrip().rstrip(';') + ';\n')
    return m1m3.shape(json.loads(out)[0]['Plan']), list(events(err)) if dump else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--templates', default='spj')
    ap.add_argument('--per', type=int, default=3)
    ap.add_argument('--config', default='ep', help='an m1m3 configuration (ep, ec, ep_8ep, ...)')
    ap.add_argument('--mode', default='m7', help='m1m3 mode whose MODE_GUCS apply')
    ap.add_argument('--workload', default='gaussian')
    ap.add_argument('--queries', default=f'{dsb_ep.ROOT}/data/dsb-ep/queries')
    ap.add_argument('--profiles', default=f'{dsb_ep.ROOT}/data/dsb-ep/m3')
    ap.add_argument('--psql', default=f'{dsb_ep.ROOT}/install/dsb-release/bin/psql')
    ap.add_argument('--host', default='/tmp')
    ap.add_argument('--port', default='55504')
    ap.add_argument('--user', default='postgres')
    ap.add_argument('--db', default='dsb')
    ap.add_argument('--par', default='4')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--bins', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--extra_gucs', default='')
    args = ap.parse_args()
    temps = {'spj': dsb_ep.SPJ, 'mb': dsb_ep.MB, 'all': dsb_ep.SPJ + dsb_ep.MB}.get(args.templates) \
        or args.templates.split(',')
    tot = collections.Counter()
    print(f'config {args.config} ({args.mode}), samples {args.samples}, bins {args.bins}')
    print('template  queries  qlets  drew  no_profile  rels_vary  plan!=pg  plan!=noprof  noprof_draws')
    for t in temps:
        prof = f'{args.profiles}/{args.workload}/{t}-0'
        if not os.path.isdir(prof):
            print(f'{t}: no {prof}')
            continue
        c = collections.Counter()
        missing = collections.Counter()
        for name, sql in m1m3.select_queries(args.queries, args.workload, f'{t}-0', args.per, '/nonexistent'):
            st_prof = m1m3.robust_sets(args.mode, prof, args.config, args)
            st_none = m1m3.robust_sets(args.mode, '', args.config, args)
            pg, _ = explain(args, sql, '')
            shp, evs = explain(args, sql, st_prof, dump=True)
            shn, evn = explain(args, sql, st_none, dump=True)
            drawn = {(e['key'], e['inst']) for e in evs if e['ev'] == 'draw'}
            # querylets looked up: those on the 'rel' events (with a profile), vs the dump's qlets
            rels = [e for e in evs if e['ev'] == 'rel' and e.get('pass') != 'envelope']
            vary = sum(isinstance(e.get('rows'), list) and len(set(e['rows'])) > 1 for e in rels)
            _, qe = psql(args, "SET enable_rows_dist = on; SET error_profile_path = ''; SET robust_dump_qlets = on;"
                               "SET geqo = off; SET client_min_messages = log;\nEXPLAIN " + sql.rstrip().rstrip(';')
                               + ';\n')
            keys = {(e['key'], e['fallback']) for e in events(qe) if e['ev'] == 'qlet'}
            have = {f[:-4] for f in os.listdir(prof) if f.endswith('.txt')}
            for k, fb in keys:
                if k not in have and fb not in have:
                    missing[k] += 1
            c['queries'] += 1
            c['qlets'] += len(keys)
            c['drew'] += len({k for k, _ in drawn})
            c['no_profile'] += sum(k not in have and fb not in have for k, fb in keys)
            c['rels'] += len(rels)
            c['vary'] += vary
            c['diff_pg'] += shp != pg
            c['diff_noprof'] += shp != shn
            c['noprof_draws'] += sum(e['ev'] == 'draw' for e in evn)
        tot.update(c)
        print(f"{t:8s}  {c['queries']:7d}  {c['qlets']:5d}  {c['drew']:4d}  {c['no_profile']:10d}  "
              f"{c['vary']:4d}/{c['rels']:<4d}  {c['diff_pg']:8d}  {c['diff_noprof']:12d}  {c['noprof_draws']:12d}"
              + (f'   missing: {dict(missing)}' if missing else ''))
    print(f"ALL       {tot['queries']:7d}  {tot['qlets']:5d}  {tot['drew']:4d}  {tot['no_profile']:10d}  "
          f"{tot['vary']:4d}/{tot['rels']:<4d}  {tot['diff_pg']:8d}  {tot['diff_noprof']:12d}  {tot['noprof_draws']:12d}")


if __name__ == '__main__':
    main()
