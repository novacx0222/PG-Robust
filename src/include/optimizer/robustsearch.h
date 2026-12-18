/*-------------------------------------------------------------------------
 *
 * robustsearch.h
 *	  The join search of RobDP: envelope pass and main pass.
 *
 * robust_join_search() (allpaths.c) replaces standard_join_search() when
 * enable_rows_dist and robust_search are on:
 *
 *	ENVELOPE	(robust_envelope) for each scenario s = 0 .. N-1, a round of
 *				PostgreSQL's join search in which every relation has its rows
 *				in s and every path its costs in s, in the scalar fields: the
 *				level-1 relations are projected onto s ("round view"), the
 *				join relations and ParamPathInfos built in the round take
 *				their rows in s (robustrows.c), and each path built is
 *				replayed in s (robustcost.c).  The cheapest total cost of
 *				each relation U in round s is C*(U, s), the envelope.  The
 *				round's relations and paths are then thrown away, as GEQO
 *				does for each join order it tries.  (robust_round_order
 *				picks how the N searches run; every order must give the
 *				same envelope, bit for bit, which robust_debug_check_rounds
 *				checks against the rounds.  With "replay", round 0 records
 *				the join pairs it builds, in order (RobustJoinEvent), and
 *				rounds 1 .. N-1 run those pairs on round 0's join relations
 *				and restrictlists, which they reset first: what a round
 *				leaves on its relations is all per scenario, the pairs and
 *				the restrictlists are not.)
 *	MAIN		PostgreSQL's join search once more, every path with its
 *				vectors.  With robust_select on, add_path() collects every
 *				candidate and each relation, once complete, keeps the paths
 *				its objectives select (optimizer/robustselect.h); with it
 *				off, add_path() keeps the paths no other path dominates in
 *				every scenario (pathnode.c).
 *
 * The envelope has two parts per relation: C*(U, s) of its complete paths
 * (Gather paths included) and of its partial paths, whose costs are per
 * worker.  It is recorded for the child joins of partitionwise joins too.
 * A selecting search runs the envelope pass only if its objectives need it.
 *
 * Planning caches its estimates in long-lived structures that a round must
 * not leave behind: the selectivities and hash bucket statistics in the
 * RestrictInfos (which depend on input row counts for semi/anti joins and
 * hash joins), put back to their values before the search at the start of
 * each round and of the main pass; the unique-ified paths of the level-1
 * relations; and robustcost.c's own state.
 *
 * src/include/optimizer/robustsearch.h
 *
 *-------------------------------------------------------------------------
 */
#ifndef ROBUSTSEARCH_H
#define ROBUSTSEARCH_H

#include "nodes/pathnodes.h"

typedef struct RobustSearch RobustSearch;

/*
 * robust_round_order = replay: a pair of relations round 0 joined
 * (make_join_rel), as populate_joinrel_with_paths() took it
 */
typedef struct RobustJoinEvent
{
	RelOptInfo *rel1;
	RelOptInfo *rel2;
	RelOptInfo *joinrel;
	SpecialJoinInfo *sjinfo;	/* a copy of make_join_rel's own one */
	List	   *restrictlist;
	bool		created;		/* the pair built joinrel */
	List	   *jcx_cache;		/* robustcost.c's, kept from round to round */
	List	   *enum_cache;		/* joinpath.c's robust_replay_memo entries */
} RobustJoinEvent;

/* robust_round_begin counts the rounds of the process (joinpath.c) */
extern PGDLLIMPORT uint64 robust_round_serial;

extern RobustSearch *robust_search_begin(PlannerInfo *root, List *initial_rels);
extern bool robust_search_rounds(RobustSearch *rs);
extern void robust_round_begin(RobustSearch *rs, int s);
extern void robust_round_record(RobustSearch *rs, RelOptInfo *rel);
extern void robust_round_end(RobustSearch *rs, MemoryContext round_cxt);
extern void robust_search_record_begin(RobustSearch *rs, int levels_needed,
									   MemoryContext pairs_cxt);
extern MemoryContext robust_search_pairs_cxt(PlannerInfo *root);
extern void robust_search_note_join(PlannerInfo *root, RelOptInfo *rel1,
									RelOptInfo *rel2, RelOptInfo *joinrel,
									SpecialJoinInfo *sjinfo, bool sjinfo_local,
									List *restrictlist, bool created);
extern void robust_search_record_end(RobustSearch *rs);
extern List *robust_search_joins(RobustSearch *rs, int level);
extern void robust_search_replay_join(PlannerInfo *root, RobustJoinEvent *ev);
extern List **robust_search_join_cache(PlannerInfo *root, RelOptInfo *joinrel,
									   List *restrictlist);
extern List **robust_search_enum_cache(PlannerInfo *root, RelOptInfo *joinrel,
									   List *restrictlist, MemoryContext *cxt);
extern void **robust_search_memo_state(PlannerInfo *root);
extern void robust_search_replay_reset(RobustSearch *rs);
extern void robust_search_replay_end(RobustSearch *rs);
extern void robust_search_report(RobustSearch *rs, const char *order,
								 double ms);
extern void *robust_search_check_begin(RobustSearch *rs);
extern void robust_search_check_end(RobustSearch *rs, void *ref);
extern void robust_main_begin(RobustSearch *rs);
extern void robust_search_finish_rel(RobustSearch *rs, RelOptInfo *rel,
									 bool top);
extern void robust_search_child_rel(RobustSearch *rs, RelOptInfo *child);
extern void robust_dump_pathlist(PlannerInfo *root, RelOptInfo *rel);
extern const double *robust_search_envelope(PlannerInfo *root,
											 RelOptInfo *rel, bool partial);
extern bool robust_search_load(RobustSearch *rs);
extern void robust_search_save(RobustSearch *rs);
extern void robust_envelope_query_begin(void);
extern void robust_envelope_query_end(void);
extern void robust_search_end(RobustSearch *rs);

#endif							/* ROBUSTSEARCH_H */
