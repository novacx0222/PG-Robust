"""Settings of the main experiments, in one place: where things are, the workloads, how plans are
timed and executed.  collect_plans.py and execute_plans.py read them; command-line options override.

    python3 settings.py                 # print the settings and the directories of every workload
    python3 settings.py exp carver      # print one experiment directory (for shell scripts)

Directories (environment variables override the defaults):
  ROBDP_HOME        ~/robdp if it exists (the server), else ~/RobDP: install/<pg>/bin,
                    data/par2qo-ep/pgdata (the database), data/par2qo-ep/imdb (the test queries)
  EXPERIMENTS_HOME  ~/experiments if it exists (the server), else ROBDP_HOME/experiments:
                    conf/postgresql.paper.conf, error-prof-imdb-<workload>/, main/
  main experiment   EXPERIMENTS_HOME/main/imdb-<workload>/, one directory per workload
"""
import os
import sys


def _first_dir(*paths):
    for p in paths:
        if os.path.isdir(p):
            return p
    return paths[-1]


ROBDP_HOME = os.path.abspath(os.path.expanduser(
    os.environ.get('ROBDP_HOME') or _first_dir(os.path.expanduser('~/robdp'), os.path.expanduser('~/RobDP'))))
EXPERIMENTS_HOME = os.path.abspath(os.path.expanduser(
    os.environ.get('EXPERIMENTS_HOME') or _first_dir(os.path.expanduser('~/experiments'),
                                                     os.path.join(ROBDP_HOME, 'experiments'))))
CASE_JOB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'case_job')

# workload name used here (and in the directory names) -> PAR2QO's name (query and profile directories)
WORKLOADS = {'carver': 'cardinality', 'uniform': 'kepler', 'historical': 'csv'}

# the database (the error profiles were made on it; it must not be ANALYZEd again)
PGDATA = os.path.join(ROBDP_HOME, 'data', 'par2qo-ep', 'pgdata')
QUERIES = os.path.join(ROBDP_HOME, 'data', 'par2qo-ep', 'imdb')   # <q>-0_<par2qo>/raw_data/<q>-0_testing.json
HOST, PORT, USER, DB = '/tmp', 55503, 'postgres', 'imdb'

# the paper's postgresql.conf, unchanged (parallel 8, shared_buffers 8GB, bitmap/material/memoize/tidscan off,
# geqo off, pg_hint_plan preloaded); every planner and the execution use it
CONF = os.path.join(EXPERIMENTS_HOME, 'conf', 'postgresql.paper.conf')
PARALLEL = 8          # max_parallel_workers(_per_gather): the paper's value, the machine's 8 cores
CONF_OVERRIDES = ''   # k=v,... on top of the paper's conf: none

# queries: testing_0..99 of every template but 29, no leak filter
PER = 100
SKIP = '29'
TEMPLATES = ','.join(str(t) for t in range(1, 34))

# planning time: PLAN_WARMUP untimed EXPLAINs, then the median of PLAN_REPEAT
PLAN_WARMUP = 1
PLAN_REPEAT = 5
# execution (stock m0 with pg_hint_plan): EXEC_WARMUP untimed runs, then the median of EXEC_REPEAT;
# a run that hits EXEC_TIMEOUT counts as the timeout and ends the query's runs
EXEC_WARMUP = 1
EXEC_REPEAT = 5
EXEC_TIMEOUT = '60s'


def workload(name):
    """(our name, PAR2QO's name) of a workload given by either name"""
    for ours, theirs in WORKLOADS.items():
        if name in (ours, theirs):
            return ours, theirs
    sys.exit(f'unknown workload {name}: {", ".join(f"{a} ({b})" for a, b in WORKLOADS.items())}')


def exp_dir(name):
    return os.path.join(EXPERIMENTS_HOME, 'main', f'imdb-{workload(name)[0]}')


def profiles_dir(name):
    """the directory that holds <par2qo name>/<q>-0/ (the error profiles of the workload)"""
    return os.path.join(EXPERIMENTS_HOME, f'error-prof-imdb-{workload(name)[0]}')


def install_bin(pg):
    return os.path.join(ROBDP_HOME, 'install', pg, 'bin')


def use_case_job():
    """make case_job's modules (plan_collect, plan_run, ...) importable, with ROBDP_HOME set for them"""
    os.environ['ROBDP_HOME'] = ROBDP_HOME
    if CASE_JOB not in sys.path:
        sys.path.insert(0, CASE_JOB)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == 'exp':
        print(exp_dir(sys.argv[2]))
        return
    for k in ('ROBDP_HOME', 'EXPERIMENTS_HOME', 'PGDATA', 'QUERIES', 'CONF', 'PARALLEL', 'CONF_OVERRIDES', 'PER',
              'SKIP', 'PLAN_WARMUP', 'PLAN_REPEAT', 'EXEC_WARMUP', 'EXEC_REPEAT', 'EXEC_TIMEOUT'):
        print(f'{k:16} {globals()[k]!r}')
    for ours, theirs in WORKLOADS.items():
        print(f'{ours:10} ({theirs:11}) experiment {exp_dir(ours)}  profiles {profiles_dir(ours)}/{theirs}')


if __name__ == '__main__':
    main()
