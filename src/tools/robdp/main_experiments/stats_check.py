"""The database statistics must be the ones the error profiles were made with: plans and estimates
depend on them, and an ANALYZE changes them.  This compares the pg_stats fingerprint of the running
database (the same SQL as PAR2QO's run_error_profile.sh) with

  - the error profiles' (<profiles>/<par2qo name>/stats_fingerprint.txt), and
  - the experiment's own (EXP/stats_fingerprint.txt, written by the first run), so that every
    planner and every execution of one experiment saw the same statistics.

    python3 stats_check.py --workload carver      # check only
"""
import argparse
import os
import subprocess
import sys

import settings

FINGERPRINT_SQL = """
select 'server ' || version();
select 'pg_stats md5 ' || md5(string_agg(tablename || '.' || attname || ':' || null_frac || ':' || n_distinct || ':' ||
       coalesce(most_common_vals::text, '') || coalesce(most_common_freqs::text, '') || coalesce(histogram_bounds::text, ''),
       '|' order by tablename, attname)) from pg_stats where schemaname = 'public';
select 'reltuples ' || string_agg(relname || '=' || reltuples::bigint, ' ' order by relname)
  from pg_class where relkind = 'r' and relnamespace = 'public'::regnamespace;
"""


def md5_line(text):
    for line in text.splitlines():
        if line.startswith('pg_stats md5 '):
            return line.split()[-1]
    return None


def fingerprint(bin_dir):
    psql = os.path.join(bin_dir, 'psql')
    if not os.path.exists(psql):
        sys.exit(f'no {psql}: install the binaries there, or pass --bin / --exec_bin')
    r = subprocess.run([psql, '-h', settings.HOST, '-p', str(settings.PORT), '-U', settings.USER, '-d', settings.DB,
                        '-X', '-At', '-c', FINGERPRINT_SQL], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'cannot read the statistics ({r.stderr.strip()}).\nStart the database first:\n'
                 f'  {bin_dir}/pg_ctl -D {settings.PGDATA} -l {settings.PGDATA}.log -w -o '
                 f'"-p {settings.PORT} -k {settings.HOST} -c config_file={settings.CONF}" start')
    return r.stdout


def check(name, exp, bin_dir, write=True):
    """exit if the running database's statistics differ from the profiles' or the experiment's"""
    _, par2qo = settings.workload(name)
    now = fingerprint(bin_dir)
    md5 = md5_line(now)
    refs = [(os.path.join(settings.profiles_dir(name), par2qo, 'stats_fingerprint.txt'), 'the error profiles'),
            (os.path.join(exp, 'stats_fingerprint.txt'), 'this experiment')]
    for path, what in refs:
        if os.path.exists(path):
            ref = md5_line(open(path).read())
            if ref != md5:
                sys.exit(f'the database statistics (pg_stats md5 {md5}) are not those of {what} ({ref}, {path}).\n'
                         'Was the database ANALYZEd again?  Plans made now would not match the profiles.')
            print(f'statistics: pg_stats md5 {md5} = {what}')
        else:
            print(f'statistics: pg_stats md5 {md5} ({what}: no {path})')
    own = refs[1][0]
    if write and not os.path.exists(own):
        os.makedirs(exp, exist_ok=True)
        with open(own, 'w') as f:
            f.write(now)
    return md5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workload', required=True, help=', '.join(settings.WORKLOADS))
    ap.add_argument('--bin', default=settings.install_bin('m0'), help='psql from here')
    a = ap.parse_args()
    check(a.workload, settings.exp_dir(a.workload), a.bin, write=False)


if __name__ == '__main__':
    main()
