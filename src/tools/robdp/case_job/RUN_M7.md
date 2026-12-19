# m7 paper grid (m6 with the original tie rules) on the server

The m6 paper grid again, with m7 = m6 + `robust_tie_break = original`. The run is forked from exp-m6-paper:
the m5 envelopes, every plan and every execution time are reused. Only m7's plans are new, and only plans
that never ran before get executed.

## What m7 is

m7 is tag `robdp-m7` on branch robdp (was robdp/m2). It adds the GUC `robust_tie_break` (enum) and `robust_tie_seed` (int, default 0).

- **cost** (the default): ties go by E[Cost], then the point cost. This is m6 bit for bit.
- **random**: every tie goes by a random key. The key is a hash of robust_tie_seed, the relation and the
  candidate's position, so it is the same in every run.
- **original**: v20's tie rules (the paper's code), made reproducible:
  - An objective's selection (main, retain, final plan) breaks ties with the random key. v20 used Path
    pointers here, which change from run to run.
  - ProbNoPenalty (rc) and the diversification functions (ecj, mix, ...) take the candidate order, which is
    point-cost order. v20 takes the first candidate in list order, so this is the same rule.
  - Similarity starts from the least E[Cost], as the paper says.

m7 is m6 with `original`: `m1m3.MODE_GUCS['m7']` sets it for every robust configuration.

The envelope rounds select nothing, so ties do not touch them, and m7 loads m5's envelope files
(`env_collect.ENV_SOURCE`).

Checks (local, 160 queries, bins 2, par 4):
- cost = m6 in 160/160 plans and scores.
- With random ties, ep's K0 score is 13–24% worse than with cost ties, and the K0 → K8 diversification
  gain is +10–12% instead of +4.8%. Exec times are about the same.
- ec, a continuous objective, is not affected.

## Configurations (`--configs paper_all`, m1m3.PAPER_ALL: 120 tags)

These are m6's 117 tags (RUN_M6_PAPER.md), plus `ec`, `ep` and `rc` without diversification and with the
switch on. In m6 those three came from exp-m5's m5 plans, but m7's ties differ from m5's, so m7 plans its
own on-baselines.

| tag | meaning | count |
|---|---|---|
| `<m>` | no diversification, switch on | 5 |
| `<m>_off` | no diversification, switch off | 5 |
| `<m>_8<d>` | diversification <d>, switch on | 55 |
| `<m>_8<d>_off` | diversification <d>, switch off | 55 |

## Directories

- `OLD = /home/ubuntu/experiments/exp-m6-paper`: the finished run. It is never written.
- `NEW = /home/ubuntu/experiments/exp-m7-paper`, made by exp_fork.py:
  - `envelopes/m5`, `plans/m0`, `plans/m5`, `plans/m6`: links to OLD's, read-only.
  - `conf/`, `runs/`: copies. runs/ holds every execution time of exp-m5 and exp-m6-paper.
  - `plans/m7/`: the new plans.

## Commands (in tmux, on the server)

```bash
cd /home/ubuntu/robdp/PG-Robust-v2/src/tools/robdp/case_job
export ROBDP_HOME=/home/ubuntu/robdp
OLD=/home/ubuntu/experiments/exp-m6-paper
NEW=/home/ubuntu/experiments/exp-m7-paper
COMMON=(--conf /home/ubuntu/experiments/plans-1128/conf/postgresql.paper.conf --profiles /home/ubuntu/experiments/error-prof)
```

0. **Check first.** Nothing may be running, because the scripts restart the server on pgdata.

   ```bash
   ps -eo etime,cmd | grep -E 'plan_collect|plan_run|env_collect|gen_plans|run_unique|bench' | grep -v grep
   df -h /home/ubuntu
   ```

1. **Code and the m7 build.** This writes install/m7 only. install/m5 must stay as it is, because the
   envelope check compares its md5.

   ```bash
   (cd /home/ubuntu/robdp/PG-Robust-v2 && git fetch --tags && git checkout robdp && git pull --ff-only && git describe --tags)
   bash ../server/build_m1_m4.sh /home/ubuntu/robdp 4 m7
   strings /home/ubuntu/robdp/install/m7/bin/postgres | grep -cx original     # 1
   python3 -c "import json,hashlib; m=json.load(open('$OLD/envelopes/m5/meta.json'))['fingerprint']['postgres_md5']; print('install/m5 unchanged:', m == hashlib.md5(open('/home/ubuntu/robdp/install/m5/bin/postgres','rb').read()).hexdigest())"
   ```

2. **Fork.**

   ```bash
   python3 exp_fork.py --from $OLD --to $NEW --dry_run
   python3 exp_fork.py --from $OLD --to $NEW
   cat $NEW/FORK.md
   ```

3. **Planning** (single-threaded, plan_repeat 1, as m6). Run a pilot of 2 per template first, then the same
   command with `--per 100` continues from where the pilot stopped.

   ```bash
   python3 plan_collect.py --exp $NEW --pg m7 "${COMMON[@]}" --configs paper_all --per 2 --plan_repeat 1 2>&1 | tee -a $NEW/step2.log
   python3 plan_collect.py --exp $NEW --pg m7 "${COMMON[@]}" --configs paper_all --per 100 --plan_repeat 1 2>&1 | tee -a $NEW/step2.log
   python3 plan_collect.py --exp $NEW --pg m7 "${COMMON[@]}" --configs paper_all --per 100 --status
   ```

4. **Execution.** Only plans with no result run; the others reuse the old times.

   ```bash
   python3 plan_run.py --exp $NEW --per 100 --status
   python3 plan_run.py --exp $NEW --per 100 2>&1 | tee -a $NEW/step3.log
   python3 plan_run.py --exp $NEW --per 100 --report
   ```

5. **Scores**: `python3 score_report.py --exp $NEW`, which writes NEW/report. Then Table 1 and the workbook:

   ```bash
   python3 paper_table.py --exp $NEW --mode m7 --per 100
   python3 paper_xlsx.py --scores $NEW/report/scores.csv --mode m7 --per 100 --out $NEW/m7_100.xlsx
   ```

## Time

- **Planning**: about the same as m6's run. Ties change which paths are kept, not how many.
- **Execution**: only new distinct (query, executed hint) pairs run, about 3 s each.
  `plan_run.py --status` gives the count before the run.
- Run step 4 after step 3, not at the same time, so the planning times are not disturbed.

## Another workload (kepler = Uniform, csv = Historical)

No script changes, only `--workload`. Query names are the same in every workload (e.g. `22-0_testing_1`),
so each workload needs its own experiment directory:

- **Its own error profiles**: `--profiles DIR` must hold `DIR/<workload>/<q>-0/`, built from that
  workload's training queries.
- **A new directory, not a fork of a cardinality experiment.** The fork would reuse cardinality's exec times
  for the same name and hint.
- **The envelopes again**: `env_collect.py --pg m5`, then m0's and m7's plans.

`EXP/workload.json` records the workload: env_collect.py or plan_collect.py writes it on the first run, and
exp_fork.py copies it. Every step then checks it:
- env_collect.py and plan_collect.py stop when `--workload` is another one.
- plan_run.py takes the experiment's by default, and stops when `--workload` is another one.
- A directory from before this file counts as cardinality.

```bash
W=kepler; NEW=/home/ubuntu/experiments/exp-m7-$W
COMMON=(--conf /home/ubuntu/experiments/plans-1128/conf/postgresql.paper.conf --profiles /home/ubuntu/experiments/error-prof --workload $W)
python3 env_collect.py --exp $NEW --pg m5 "${COMMON[@]}" --per 100
python3 plan_collect.py --exp $NEW --pg m0 "${COMMON[@]}" --per 100 --plan_repeat 1
python3 plan_collect.py --exp $NEW --pg m7 "${COMMON[@]}" --configs paper_all --per 100 --plan_repeat 1
python3 plan_run.py --exp $NEW --per 100
```

Queries are testing_0..99 (`--per 100`), all of them by default. With `--leak_filter` the ones whose SQL also
occurs in training_50 (or repeats an earlier one) are left out and not replaced, so a template has fewer
(csv: 2248 of 3200 left, T32 none, T16 5, T2 6; CARVER: 3142 of 3300, T32 14, T2 54). No other training file is read.
