/*-------------------------------------------------------------------------
 *
 * robust.h
 *	  Settings, planner state and debug output of RobDP robust planning.
 *
 * RobDP plans a query against a sample of possible true selectivities
 * instead of PostgreSQL's point estimates.  With enable_rows_dist off (the
 * default) none of it runs and the planner is PostgreSQL's.
 *
 * src/include/optimizer/robust.h
 *
 *-------------------------------------------------------------------------
 */
#ifndef ROBUST_H
#define ROBUST_H

#include "lib/stringinfo.h"
#include "nodes/pathnodes.h"
#include "optimizer/robustvec.h"
#include "utils/guc.h"

/* GUC parameters */
extern PGDLLIMPORT bool enable_rows_dist;
extern PGDLLIMPORT int error_sample_count;
extern PGDLLIMPORT int error_sample_seed;
extern PGDLLIMPORT int error_bin_count;
extern PGDLLIMPORT double error_sample_kde_bandwidth;
extern PGDLLIMPORT char *error_profile_path;
extern PGDLLIMPORT char *score_filename;
extern PGDLLIMPORT char *robust_envelope_save_file;
extern PGDLLIMPORT char *robust_envelope_load_file;
extern PGDLLIMPORT bool robust_debug_dump;
extern PGDLLIMPORT bool robust_search;
extern PGDLLIMPORT bool robust_envelope;
extern PGDLLIMPORT bool robust_select_dedup;
extern PGDLLIMPORT bool robust_select_precheck;
extern PGDLLIMPORT bool robust_vector_cost;
extern PGDLLIMPORT bool robust_projected_rounds;
extern PGDLLIMPORT bool robust_ec_forest;
extern PGDLLIMPORT bool robust_debug_check_costs;
extern PGDLLIMPORT bool robust_gather_all;
extern PGDLLIMPORT bool robust_select;
extern PGDLLIMPORT bool robust_dominance;
extern PGDLLIMPORT bool robust_keep_features;
extern PGDLLIMPORT int robust_tie_break;
extern PGDLLIMPORT int robust_tie_seed;
extern PGDLLIMPORT int robust_join_pairing;
extern PGDLLIMPORT int robust_ppi_anchor;
extern PGDLLIMPORT int robust_round_order;
extern PGDLLIMPORT bool robust_debug_check_rounds;
extern PGDLLIMPORT bool robust_replay_memo;
extern PGDLLIMPORT int add_path_limit;
extern PGDLLIMPORT int retain_path_limit;
extern PGDLLIMPORT int robust_final_path_limit;
extern PGDLLIMPORT int main_objective_id;
extern PGDLLIMPORT int retain_strategy_id;
extern PGDLLIMPORT double robust_penalty_tau;
extern PGDLLIMPORT double robust_penalty_lambda;
extern PGDLLIMPORT double robust_quantile_alpha;

/* robust_debug_check_costs is on by default in assert-enabled builds */
#ifdef USE_ASSERT_CHECKING
#define DEFAULT_ROBUST_CHECK_COSTS true
#else
#define DEFAULT_ROBUST_CHECK_COSTS false
#endif

/* robust_tie_break (see optimizer/util/robustselect.c, cmp_rest) */
typedef enum RobustTieBreak
{
	ROBUST_TIE_COST,			/* expected, then point cost (m6) */
	ROBUST_TIE_RANDOM,			/* a random key everywhere */
	ROBUST_TIE_ORIGINAL,		/* v20 (the paper's code), no Path pointers */
} RobustTieBreak;

/* robust_join_pairing (see optimizer/robustselect.h) */
typedef enum RobustPairing
{
	ROBUST_PAIRING_NATIVE,		/* PostgreSQL's input paths */
	ROBUST_PAIRING_RETAINED,	/* every path the inputs keep */
} RobustPairing;

/*
 * robust_ppi_anchor: what a join querylet's multiplier scales in the row
 * vector (and index selectivity) of a parameterized base relation scan (see
 * robust_set_baserel_ppi_rows in robustrows.c).  The default is point: in the
 * JOB pilots it beat both pg and join (accurate per-probe rows make the cost
 * model shun nested loop probes that are in fact cheap)
 */
typedef enum RobustPpiAnchor
{
	ROBUST_PPI_PG,				/* PostgreSQL's parameterized estimate */
	ROBUST_PPI_JOIN,			/* the querylet's own (join) estimate */
	ROBUST_PPI_POINT,			/* none: ppi rows at the point, as in v20 */
} RobustPpiAnchor;

/*
 * robust_round_order: how the envelope pass runs its N plain dynamic
 * programs, one per scenario (robust_join_search in allpaths.c).  Every
 * order must give the same envelope C*(U, s), bit for bit;
 * robust_debug_check_rounds runs the rounds after the chosen order and
 * compares the two.
 */
typedef enum RobustRoundOrder
{
	ROBUST_ROUND_ORDER_ROUNDS,	/* a whole search per scenario (s, level, rel) */
	ROBUST_ROUND_ORDER_REVERSE, /* the same, scenarios N-1 .. 0: a test that
								 * no round depends on those before it */
	ROBUST_ROUND_ORDER_REPLAY,	/* round 0 records its join pairs, rounds
								 * 1 .. N-1 run them on its relations */
} RobustRoundOrder;

/*
 * The objectives and diversification functions, v20's numbering
 * (main_objective_id: an objective; retain_strategy_id: either; see
 * optimizer/robustselect.h)
 */
#define ROBUST_OBJECTIVE_MAX	18

extern bool check_robust_objective(int *newval, void **extra, GucSource source);
extern bool check_robust_strategy(int *newval, void **extra, GucSource source);

/* Upper limit of error_bin_count */
#define ROBUST_MAX_BINS		8

/*
 * The phase of robust planning, PlannerInfo.robust_pass.
 *
 * ROBUST_PASS_NONE (zero, so a new PlannerInfo starts there) means robust
 * planning is not running for this query level, or we are outside the
 * parts it changes.  The other phases are those of the paper's
 * Algorithm 1 as built on PostgreSQL's planner:
 *
 *	BASE		base relations get their per-sample row counts and paths
 *	ENVELOPE	optional DP pass, once per sample (PlannerInfo.robust_round),
 *				recording the optimal cost of each join relation
 *	MAIN		the main DP pass, costing every path at every sample
 *	UPPER		planning above the join tree (grouping, sorting, LIMIT)
 */
typedef enum RobustPass
{
	ROBUST_PASS_NONE = 0,
	ROBUST_PASS_BASE,
	ROBUST_PASS_ENVELOPE,
	ROBUST_PASS_MAIN,
	ROBUST_PASS_UPPER,
} RobustPass;

extern const char *robust_pass_name(RobustPass pass);

/* Is the debug dump on for this query level?  Not in the envelope pass. */
#define robust_dumping(root) \
	(robust_debug_dump && (root)->robust_pass != ROBUST_PASS_ENVELOPE)

/*
 * Debug output (robust_debug_dump): one LOG line "ROBDP {json}" per event,
 * for the test harness.  The format is defined in
 * src/tools/robdp/ROBDP_DUMP_SPEC.md.  Usage:
 *
 *		RobustDump	d;
 *
 *		robust_dump_begin(&d, "rel");
 *		robust_dump_int(&d, "n", 3);
 *		robust_dump_vec(&d, "rows", rows);
 *		robust_dump_end(&d);
 */
typedef struct RobustDump
{
	StringInfoData buf;
} RobustDump;

extern void robust_dump_begin(RobustDump *d, const char *ev);
extern void robust_dump_str(RobustDump *d, const char *key, const char *val);
extern void robust_dump_int(RobustDump *d, const char *key, int64 val);
extern void robust_dump_double(RobustDump *d, const char *key, double val);
extern void robust_dump_bool(RobustDump *d, const char *key, bool val);
extern void robust_dump_raw(RobustDump *d, const char *key, const char *json);
extern void robust_dump_vec(RobustDump *d, const char *key, const RobustVec *v);
extern void robust_dump_relids(RobustDump *d, const char *key,
							   PlannerInfo *root, Relids relids);
extern Index robust_instance_relid(PlannerInfo *root, Index relid);
extern char *robust_rel_name(PlannerInfo *root, Index relid);
extern char *robust_relids_name(PlannerInfo *root, Relids relids);
extern void robust_dump_end(RobustDump *d);
extern void robust_json_number(StringInfo buf, double val);

extern void robust_dump_query(void);

#endif							/* ROBUST_H */
