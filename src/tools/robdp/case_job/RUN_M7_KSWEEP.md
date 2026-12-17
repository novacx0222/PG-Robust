# m7 K sweep (K = 1, 2, 4) on the server, JOB / CARVER (revision, 2026-12-16)

The diversification budget K for each main objective diversified by itself, to go with K = 0 and K = 8 of
exp-m7-paper (RUN_M7.md). Everything else is exp-m7-paper's: m7 (robdp-m7, `robust_tie_break = original`),
the same paper conf, the same CARVER (`cardinality`) error profiles, the first 100 test queries per template,
the m5 envelope files, planning single-threaded with plan_repeat 1, execution as pg_hint_plan hints on m0
(plan_run.py: warm-up 1 + 3 runs, median).

## Configurations (`--configs ksweep`, m1m3.KSWEEP: 12 tags, switch on)

| main | K = 1 | K = 2 | K = 4 | already in exp-m7-paper |
|---|---|---|---|---|
| E[Cost] | `ec_1ec` | `ec_2ec` | `ec_4ec` | `ec`, `ec_8ec` |
| E[Penalty] | `ep_1ep` | `ep_2ep` | `ep_4ep` | `ep`, `ep_8ep` |
| E[Penalty] + Stdev | `eps_1eps` | `eps_2eps` | `eps_4eps` | `eps`, `eps_8eps` |
| Quant[Penalty] | `qp_1qp` | `qp_2qp` | `qp_4qp` | `qp`, `qp_8qp` |

`<m>_<K><d>` = the best path by `<m>` plus K more by `<d>` (add_path_limit 1, retain_path_limit K). The
switch-off versions are `--configs ksweep_off` (not planned here).

## Where it goes

Into exp-m7-paper itself: its `plans/m7` is its own (not a fork link), and plan_collect.py plans only the
(query, tag) pairs it does not have yet, so the 120 tags there are not touched. plan_run.py runs only plans
with no result; a plan another tag already picked keeps its times. So K = 0, 1, 2, 4, 8 end up in one
library and one scores.csv, with shared PG times.

## Commands (on the server, in tmux)

```bash
tmux new -s ksweep
```

```bash
cd /home/ubuntu/robdp/PG-Robust-v2/src/tools/robdp/case_job && export ROBDP_HOME=/home/ubuntu/robdp && EXP=/home/ubuntu/experiments/exp-m7-paper && COMMON=(--conf /home/ubuntu/experiments/plans-1128/conf/postgresql.paper.conf --profiles /home/ubuntu/experiments/error-prof)
```

0. **Check.** Nothing else may run: the scripts restart the server on pgdata. Disk: about 1 GB more.

```bash
ps -eo etime,cmd | grep -E 'plan_collect|plan_run|env_collect|gen_plans|run_unique|bench|dsb_m7' | grep -v grep; df -h /home/ubuntu
```

1. **Code** (the ksweep tags) and a backup of what gets appended to.

```bash
git -C /home/ubuntu/robdp/PG-Robust-v2 pull --ff-only && git -C /home/ubuntu/robdp/PG-Robust-v2 log --oneline -1 && python3 -c "import m1m3; print(m1m3.CONFIG_SETS['ksweep'])"
```

```bash
cp $EXP/plans/m7/hints.jsonl $EXP/plans/m7/hints.jsonl.before-ksweep && cp $EXP/library.json $EXP/library.json.before-ksweep && wc -l $EXP/runs/results.jsonl | tee $EXP/ksweep.results-lines-before
```

2. **Planning.** A pilot of 2 per template first; the same command with `--per 100` continues from there.

```bash
python3 plan_collect.py --exp $EXP --pg m7 "${COMMON[@]}" --configs ksweep --per 2 --plan_repeat 1 2>&1 | tee -a $EXP/ksweep.plan.log
```

```bash
python3 plan_collect.py --exp $EXP --pg m7 "${COMMON[@]}" --configs ksweep --per 100 --plan_repeat 1 2>&1 | tee -a $EXP/ksweep.plan.log && python3 plan_collect.py --exp $EXP --pg m7 "${COMMON[@]}" --configs ksweep --per 100 --status
```

3. **Execution** (after planning, not at the same time). `--status` first gives the number of new plans.

```bash
python3 plan_run.py --exp $EXP --per 100 --status
```

```bash
python3 plan_run.py --exp $EXP --per 100 2>&1 | tee -a $EXP/ksweep.exec.log && python3 plan_run.py --exp $EXP --per 100 --report
```

4. **Scores** into a new report directory (report_paper stays as it is):

```bash
python3 score_report.py --exp $EXP --out $EXP/report_ksweep
```

## Time (estimated from exp-m7-paper's planning times)

- **Planning**: with the envelopes loaded, K = 8 of the four objectives takes 0.19 + 0.20 + 0.42 + 0.37 =
  1.2 h of planner time for 3,200 queries; K = 1, 2, 4 take less each, so at most about 3.5 h, plus the
  harness's per-plan overhead (38,400 (query, tag) pairs). About 3–5 h.
- **Execution**: only plans no other tag picked. At K = 8 the plans unique to the tag were 0% (ec), 2.7%
  (ep), 1.4% (eps), 19% (qp) of the queries, so expect roughly 1,000–3,000 new plans at about 3 s each:
  about 1–3 h. `plan_run.py --status` gives the real count.
- In all: about half a day.
