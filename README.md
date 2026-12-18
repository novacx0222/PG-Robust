# RobDP: PostgreSQL 16 with Built-in Robustness

RobDP extends PostgreSQL's dynamic-programming join search with minimal changes. Selectivity errors are
sampled from per-querylet error profiles, every path is costed in each sampled scenario, and three
configurable hooks decide what the search keeps:

* **main objective** (`main_objective_id`): which paths each join relation keeps (local pruning) and which
  plan is picked at the top join;
* **retain strategy** (`retain_strategy_id`): which extra paths are kept for diversification;
* an optional **envelope pass** (`robust_envelope`): one join search per error scenario, giving the
  optimal cost of each scenario, which the penalty objectives need.

RobDP is a testbed for robust query optimization: objectives and diversification strategies can be
plugged in and combined through GUC parameters.

This branch (`master`) is the version used for the revision experiments ("m7"): JOB on IMDB and the
DSB single-block (SPJ) templates. It also holds the experiment scripts (`experiments/`).

| Branch | Content |
| --- | --- |
| `master` | m7: PostgreSQL 16.2 + RobDP; IMDB (JOB) and DSB single-block experiments |
| `dev/dsb` | m7 + DSB multi-block support (`robust_block_keys`, `robust_block_rows`) and the querylet dump (`robust_dump_qlets`) that the DSB error-profile scripts need. With these GUCs off it plans exactly like `master` |
| `anonymous` | anonymized snapshot of `master` for review |
| `old/*` | earlier versions (`old/master`, `old/dsb`, `old/dsb-multi`, `old/anonymous`) |

---

## 1. Build and install

```bash
git clone git@github.com:Hap-Hugh/PostgreSQL-16-Robust.git
cd PostgreSQL-16-Robust

# Configure with an installation prefix (add --without-icu if ICU causes problems)
./configure --prefix=/usr/local/pgsql/robdp --without-icu

make -j
make install

export PGHOME=/usr/local/pgsql/robdp
export PATH="$PGHOME/bin:$PATH"
```

The experiment scripts pin and replay plans with [pg_hint_plan](https://github.com/ossc-db/pg_hint_plan)
(branch `PG16`); build and install it against this installation if you use them.

---

## 2. Initialize and start a database

```bash
initdb -D ./imdb
pg_ctl -D ./imdb -l ./imdb.log start
```

The experiments use the server settings of the paper
([PostgreSQL-16-inject `postgresql.conf`](https://github.com/Hap-Hugh/PostgreSQL-16-inject/blob/master/postgresql.conf)).
The settings that change plans are:

```ini
shared_buffers = 8GB
work_mem = 4GB
max_parallel_workers_per_gather = 4     # the experiment scripts set 4 (--parallel 4)
max_parallel_workers = 4
enable_bitmapscan = off
enable_material = off
enable_memoize = off
enable_tidscan = off
geqo = off
shared_preload_libraries = 'pg_hint_plan'
```

---

## 3. Load the data

**IMDB (JOB).** Load IMDB with the [Balsa loader](https://github.com/balsa-project/balsa); the helper
files of the previous version (`load_job_postgres.sh`, `prepend_imdb_headers.py`, `schema.sql`,
`fkindexes.sql`) are on branch `old/master`.

```bash
wget https://event.cwi.nl/da/job/imdb.tgz
mkdir datasource && cd datasource && tar zxvf ../imdb.tgz
python3 prepend_imdb_headers.py
bash load_job_postgres.sh "$(pwd)"
```

**DSB.** Generate DSB with the [DSB benchmark](https://github.com/microsoft/dsb) at scale factor 2
(Gaussian distribution). The DSB experiments of the revision ran on the 24 primary keys only (`dsb_pk`)
and with the 51 indexes of DSB's `dsb_index_pg.sql` (`dsb`).

---

## 4. Error profiles

`error_profile_path` names a directory with one text file per querylet of a query template:

* `<alias>.txt` for a base relation (e.g. `t.txt`),
* `<alias1>=<alias2>.txt` for a join, the two aliases in alphabetical order (e.g. `cn=mc.txt`).

Each line is one observation, two numbers `sel_true sel_est`, both in [0, 1]. Lines starting with `#` are
ignored. A querylet without a file keeps PostgreSQL's estimate in every scenario.

The scripts in `experiments/2_error_profiles` generate the profiles: `imdb_par2qo` for JOB (the PAR2QO
pipeline: CARVER / Uniform / Historical workloads, training queries) and `dsb` for DSB (`dsb_ep.py` for the
13 single-block templates, `dsb_ep_mb.py` for the multi-block templates; both need `dev/dsb`, which has
`robust_dump_qlets`).

---

## 5. GUC parameters

All parameters can be set per session with `SET`.

### Switches

| GUC | Default | Description |
| --- | ---: | --- |
| `enable_rows_dist` | off | Turns RobDP on. When off, the planner is PostgreSQL 16.2. |
| `robust_search` | on | RobDP's join search: dominance over the error scenarios. |
| `robust_select` | on | Keep, per join relation, the paths the objectives select (off: every non-dominated path). |
| `robust_envelope` | on | Envelope pass: one join search per error scenario (needed by the penalty objectives). |
| `robust_keep_features` | off | Also keep the best unparameterized and best parallel-safe path when none was selected (off: exactly `add_path_limit + retain_path_limit` paths, as the original code). The m7 experiments ran with it on. |

### Files

| GUC | Default | Description |
| --- | ---: | --- |
| `error_profile_path` | empty | Directory of the error profiles of the query's template (see section 4). Empty: no profiles. |
| `score_filename` | empty | File to which each planned query appends one JSON line: the chosen plan's objectives and score. |
| `robust_envelope_save_file` / `robust_envelope_load_file` | empty | Save the envelope of a query, or load it instead of running the envelope pass. |

### Error sampling

| GUC | Range | Default | Description |
| --- | ---: | ---: | --- |
| `error_sample_count` | 1–1000 | 20 | Number of error scenarios N. |
| `error_bin_count` | 1–8 | 1 | Number of estimated-selectivity bins per profile. |
| `error_sample_kde_bandwidth` | -1–10 | 0 | KDE bandwidth; 0 resamples the profile points; negative uses Silverman's rule per bin. |
| `error_sample_seed` | int | 42 | Seed for drawing the scenarios. |

### Objectives and limits

| GUC | Range | Default | Description |
| --- | ---: | ---: | --- |
| `main_objective_id` | 0–18 | 0 | Main objective: local pruning and the final plan. |
| `retain_strategy_id` | 0–18 | 0 | Retain strategy: any main objective, or a diversification function (7, 13–16). |
| `add_path_limit` | ≥ 1 | 1 | Paths kept per join relation by the main objective. |
| `retain_path_limit` | ≥ 0 | 1 | Extra paths kept per join relation by the retain strategy (not at the top join). |
| `robust_final_path_limit` | ≥ 1 | 1 | Paths kept at the top join by the main objective. |
| `robust_penalty_tau` | ≥ 0 | 0.2 | A plan costing at most (1 + τ) × the scenario's optimal cost has no penalty. |
| `robust_quantile_alpha` | 0.01–1 | 0.85 | Quantile of the quantile objectives (12, 17, 18). |
| `robust_penalty_lambda` | ≥ 0 | 1.0 | Weight of the standard deviation in objectives 10 and 11. |
| `robust_tie_break` | cost / random / original | cost | Tie-breaking of objectives. The experiments use `original` (the paper's rules, reproducible). |
| `robust_tie_seed` | int | 0 | Seed of the random tie keys. |

### Objective IDs

| ID | Objective |
| -: | --- |
| 0 | worst penalty |
| 1 | E[Penalty] |
| 2 | worst total cost |
| 3 | E[Cost] |
| 4 | worst startup cost |
| 5 | E[Startup Cost] |
| 6 | penalty count (scenarios with a penalty; N · (1 − ProbNoPenalty)) |
| 8 | point estimate (PostgreSQL's cost) |
| 10 | worst penalty + λ · stdev |
| 11 | E[Penalty] + λ · stdev |
| 12 | α-quantile of the penalty |
| 17 | α-quantile of the total cost |
| 18 | α-quantile of the startup cost |

Diversification functions (retain strategy only):

| ID | Function |
| -: | --- |
| 7 | Rand |
| 13 | Similarity |
| 14 | Mix |
| 15 | E[Penalty] per join method |
| 16 | E[Cost] per join method |

---

## 6. Example: query 10 of JOB template 11 (CARVER workload)

* main objective `E[Penalty]` keeping one path,
* retain strategy `Similarity` keeping 8 paths per join relation (`<Similarity, 8>`),
* N = 20 scenarios, 2 bins, no KDE smoothing, τ = 0.2 — the settings of the experiments.

```sql
SET error_profile_path = '<profiles>/cardinality/11-0';
SET enable_rows_dist = on;
SET error_sample_count = 20;
SET error_bin_count = 2;
SET error_sample_kde_bandwidth = 0;
SET error_sample_seed = 42;
SET robust_penalty_tau = 0.2;
SET robust_tie_break = original;

SET main_objective_id = 1;      -- E[Penalty]
SET retain_strategy_id = 13;    -- Similarity
SET add_path_limit = 1;
SET retain_path_limit = 8;

SET score_filename = '/tmp/robdp_scores.jsonl';   -- optional

EXPLAIN
SELECT MIN(cn.name) AS from_company, MIN(lt.link) AS movie_link_type, MIN(t.title) AS non_polish_sequel_movie
FROM company_name AS cn, company_type AS ct, keyword AS k, link_type AS lt,
     movie_companies AS mc, movie_keyword AS mk, movie_link AS ml, title AS t
WHERE lt.id = ml.link_type_id
  AND ml.movie_id = t.id
  AND t.id = mk.movie_id
  AND mk.keyword_id = k.id
  AND t.id = mc.movie_id
  AND mc.company_type_id = ct.id
  AND mc.company_id = cn.id
  AND ml.movie_id = mk.movie_id
  AND ml.movie_id = mc.movie_id
  AND mk.movie_id = mc.movie_id
  AND cn.country_code != '[sm]'
  AND (cn.name LIKE '%NODE%' OR cn.name LIKE '%BBC%')
  AND ct.kind = 'distributors'
  AND k.keyword = 'murder'
  AND lt.link LIKE '%s%'
  AND mc.note IS NULL
  AND t.production_year BETWEEN 1979 AND 2001;
```

The directory `11-0` holds the profiles of this template's querylets: `cn.txt`, `ct.txt`, `k.txt`,
`lt.txt`, `mc.txt`, `t.txt`, `cn=mc.txt`, `ct=mc.txt`, `k=mk.txt`, `lt=ml.txt`, `mc=mk.txt`,
`mc=ml.txt`, `mc=t.txt`, `mk=t.txt`, `ml=t.txt`.

The experiment configurations are named `<main>` or `<main>_<K><retain>`: `ec` = E[Cost] (3), `ep` =
E[Penalty] (1), and `ep_8ep` = main E[Penalty], retain E[Penalty] with `retain_path_limit = 8`.

---

## 7. Experiment scripts (`experiments/`)

| Directory | Content |
| --- | --- |
| `1_experiments/imdb` | JOB: envelope and plan collection (`env_collect.py`, `plan_collect.py`), execution (`plan_run.py`, `run_hinted.py`, `run_unique.py`), reports and paper tables (`score_report.py`, `paper_table.py`, `paper_xlsx.py`); `m1m3.py` holds the modes and configurations |
| `1_experiments/dsb` | DSB: plan collection, warm execution (`dsb_m7_exec.py`), reports and workbooks (`dsb_m7_report.py`, `dsb_xlsx.py`, `dsb_detail_xlsx.py`), plan comparison of two runs (`dsb_plan_cmp.py`) |
| `2_error_profiles/imdb_par2qo` | JOB error profiles (PAR2QO pipeline) |
| `2_error_profiles/dsb` | DSB error profiles, single-block and multi-block |
| `3_reqo` | the Reqo baseline; 12 files are by Baoming Chang ([Reqo-on-PostgreSQL](https://github.com/BaomingChang/Reqo-on-PostgreSQL)), see `reqo_notes.md` |

The harness of the planner itself (regression checks, case studies, server scripts) is in
`src/tools/robdp`.

---

## Notes

* Make sure the port (`PGPORT`) matches your PostgreSQL instance.
* Profiles are tied to the database statistics they were generated against (`sel_est` is the
  planner's estimate); regenerate them after `ANALYZE` on a new load.
* Floating-point results can differ in the last bits between platforms (e.g. arm64 macOS and x86-64
  Linux); ties and the τ threshold can then pick a different plan for a small share of queries. Each
  machine is deterministic.

## Reference

We welcome all forms of discussion and collaboration for future research and are eager to help with plan
selection in your project. If you find this repository valuable, please consider citing our work ...
