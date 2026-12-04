# m6 paper grid (Table 1 of the RobDP paper) on the server

The paper's Table 1 grid with the K = 8 diversifications, on top of the finished exp-m5 run. The plans and
execution times of exp-m5 are reused, and the new run adds only what is missing.

## What m6 is

m6 is m5 plus the GUC `robust_keep_features` (bool, default `on`).

- **on**: m5 bit for bit.
  - A complete selection keeps its 1 + K paths.
  - It also keeps the best unparameterized path, and the best parallel-safe unparameterized path, when none of the 1 + K is one. This is the "per-feature Pareto" of Algorithm 1, line 11.
- **off**: exactly add_path_limit + retain_path_limit paths, as m1 (v20).

The envelope rounds select nothing, so the switch does not touch them. m6 therefore loads m5's envelope files (`env_collect.ENV_SOURCE`).

Checks (2026-12-04, local):
- make check 215/215.
- check_s8 G1–G8 PASS, with on and with off. With off, G3 counts the pathlists left without an unparameterized path: 11, all in the f5/f6_param_outer test queries.
- on: 429/429 plans identical to m5 (13 templates × 3 queries × 11 configurations).
- off: every join rel keeps exactly 1 + K paths (on: 1.87 for K = 0, 9.66 for K = 8 on average). The final plans were still the same in 429/429.

## Configurations (`--configs paper`, m1m3.PAPER: 117 tags)

Every configuration has add_path_limit = 1. With diversification, it also has retain_path_limit = 8 and retain_strategy_id = <d>. This is the paper's P(U) = P_local(U) ∪ DV(Π(U), 8). For <d> = <m>, it gives the 9 best paths by <m>.

| tag | meaning | count |
|---|---|---|
| `<m>_off` | no diversification, switch off (as m1) | 5 |
| `eps`, `qp` | no diversification, switch on (exp-m5 has `ec`, `ep`, `rc`, but not these two) | 2 |
| `<m>_8<d>` | diversification <d>, switch on | 55 |
| `<m>_8<d>_off` | diversification <d>, switch off | 55 |

Main objective <m> (main_objective_id):

| <m> | objective | id |
|---|---|---|
| `ec` | E[Cost] | 3 |
| `ep` | E[Penalty] | 1 |
| `eps` | E[Penalty] + λ Stdev, λ = robust_penalty_lambda = 1 | 11 |
| `qp` | Quant_α[Penalty], α = robust_quantile_alpha = 0.85 (the 4th worst of 20) | 12 |
| `rc` | ProbNoPenalty, as the count of scenarios with a penalty | 6 |

Note that `qp` (12) is the paper's quantile objective. exp-m5's `wp` is the worst penalty (0), a different objective.

Diversification <d> (retain_strategy_id): those five, plus:

| <d> | diversification | id |
|---|---|---|
| `sim` | Similarity | 13 |
| `ecj` | E[Cost]-Join | 16 |
| `mix` | Mix | 14 |
| `rand` | Rand | 7 |
| `qs` | Quant_α[startup cost] | 18 |
| `es` | E[startup cost] | 5 |

The no-diversification baselines with the switch on are exp-m5's `m5.ec`, `m5.ep` and `m5.rc`, plus the new `m6.eps` and `m6.qp`.

## Directories

- `OLD = /home/ubuntu/experiments/exp-m5`: the finished run. It is never written.
- `NEW = /home/ubuntu/experiments/exp-m6-paper`, made by exp_fork.py. NEW/FORK.md says where every part comes from:
  - `envelopes/m5`, `plans/m0`, `plans/m5`: links to OLD, read-only. plan_collect.py and env_collect.py refuse to write into them.
  - `conf/`, `runs/`: copies. runs/results.jsonl keeps OLD's execution times; FORK.md records its line count at fork time.
  - `plans/m6/`: the new plans, hints, scores and planning times.
  - `library.json`: m0 + m5 + m6.

## Commands (in tmux, on the server)

```bash
cd /home/ubuntu/robdp/PG-Robust-v2/src/tools/robdp/case_job
export ROBDP_HOME=/home/ubuntu/robdp
OLD=/home/ubuntu/experiments/exp-m5
NEW=/home/ubuntu/experiments/exp-m6-paper
COMMON=(--conf /home/ubuntu/experiments/plans-1128/conf/postgresql.paper.conf --profiles /home/ubuntu/experiments/error-prof)
```

0. **Check first.** Nothing of yours may be running (the scripts restart the server on pgdata). Check disk space too: at 50 per template, plans/m6 needs about 3–4 GB.

   ```bash
   ps -eo etime,cmd | grep -E 'plan_collect|plan_run|env_collect|gen_plans|run_unique|bench' | grep -v grep
   df -h /home/ubuntu; du -sh $OLD/plans/m5 $OLD/runs
   ```

1. **Code and the m6 build.** This writes install/m6 only; install/m5 must stay as it is, because the envelope check compares its md5.

   ```bash
   (cd /home/ubuntu/robdp/PG-Robust-v2 && git fetch && git checkout robdp/m2 && git pull --ff-only && git log --oneline -1)
   bash ../server/build_m1_m4.sh /home/ubuntu/robdp 4 m6
   strings /home/ubuntu/robdp/install/m6/bin/postgres | grep -c robust_keep_features    # > 0
   python3 -c "import json,hashlib; m=json.load(open('$OLD/envelopes/m5/meta.json'))['fingerprint']['postgres_md5']; print('install/m5 unchanged:', m == hashlib.md5(open('/home/ubuntu/robdp/install/m5/bin/postgres','rb').read()).hexdigest())"
   ```

2. **Fork**: link and copy the old results, then check FORK.md.

   ```bash
   python3 exp_fork.py --from $OLD --to $NEW --dry_run
   python3 exp_fork.py --from $OLD --to $NEW
   cat $NEW/FORK.md
   ```

3. **Planning**: single-threaded, plan_repeat 1 as in exp-m5. Run a pilot first, 2 queries per template; its ETA line gives the real speed. The same command with `--per 50` then continues from where the pilot stopped.

   ```bash
   python3 plan_collect.py --exp $NEW --pg m6 "${COMMON[@]}" --configs paper --per 2 --plan_repeat 1 2>&1 | tee -a $NEW/step2.log
   python3 plan_collect.py --exp $NEW --pg m6 "${COMMON[@]}" --configs paper --per 50 --plan_repeat 1 2>&1 | tee -a $NEW/step2.log
   python3 plan_collect.py --exp $NEW --pg m6 "${COMMON[@]}" --configs paper --per 50 --status
   ```

   - It stops if the envelope settings differ from exp-m5's: the conf, profiles, parallel, set or the m5 binary.
   - A stopped run continues with the same command.

4. **Execution**: only plans without a result run. The rest reuse exp-m5's times.

   ```bash
   python3 plan_run.py --exp $NEW --per 50 --status
   python3 plan_run.py --exp $NEW --per 50 2>&1 | tee -a $NEW/step3.log
   python3 plan_run.py --exp $NEW --per 50 --report
   ```

5. **Scores**: `python3 score_report.py --exp $NEW`, which writes NEW/report.

## Time (estimates, server)

- **Planning**, envelopes loaded, single thread:
  - From exp-m5, m5's 1 + 8 configurations plan in about 200 ms per query on the server.
  - Locally, Similarity and Mix take 2.5–3× an `8ep`; over all 117 tags, one query takes about 160 `8ep` plannings.
  - So about 30–35 s per query: **about 14–16 h for 50 per template** (1,600 queries). 200 per template would be about 2.5 days.
  - The pilot's ETA replaces this estimate.
- **Execution**:
  - Each distinct new (query, executed hint) costs about 3 s: 1 warm-up and 3 runs; exp-m5 averaged 3.2 s per plan.
  - Locally, the new configurations add about 0.6 new distinct plans per query over ec/ep/8ep, and the switch changed no final plan.
  - On the server, expect about 2–5 new plans per query: **about 3–7 h for 50 per template**. `plan_run.py --status` gives the exact number before the run.
- Run step 4 after step 3, not at the same time, so the planning times are not disturbed.

## Size

- hints.jsonl stores a plan's description once per query line: a later tag with the same plan has `plan_of` (plan_hints.pack_row / unpack_row). This brings a line from about 0.8 MB to 0.15–0.25 MB, about 0.3 GB at 50 per template.
- Plan JSONs are about 117 × 1,600 files, 8–30 kB each.
