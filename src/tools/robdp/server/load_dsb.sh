#!/usr/bin/env bash
# Load the DSB data files (dsdgen -TERMINATE N output) into a database,
# checking every table's row count against its .dat file, then VACUUM
# ANALYZE it once and print the statistics fingerprint.
#
#   load_dsb.sh DAT_DIR [CREATE_TABLES_SQL]
#
# CREATE_TABLES_SQL defaults to DSB-Benchmark/scripts/create_tables.sql (24
# tables with primary keys + dbgen_version).  By default the 51 DTA indexes of
# DSB-Benchmark/scripts/dsb_index_pg.sql are built too (the RobDP DSB setup,
# 2026-12-08); INDEXES=pk builds only the primary keys, as PAR2QO's DSB
# database had (its plans use only <table>_pkey).
#
# Environment: PSQL (psql binary), PGHOST (default /tmp), PGPORT, PGUSER, DB
#   (default dsb), ENCODING (of the .dat files, default UTF8: dsdgen's output
#   is valid UTF-8), INDEXES (dta | pk, default dta), DRY=1 (only print).
#
# Format: '|'-separated, no trailing '|' (dsdgen -TERMINATE N), an empty field
# is NULL.  Loaded as CSV with quoting disabled (QUOTE e'\x01'), so a '"' in a
# text field is data.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ROBDP_HOME=${ROBDP_HOME:-$(cd "$here/../../../../.." && pwd)}
dat=${1:?usage: $0 DAT_DIR [CREATE_TABLES_SQL]}
schema=${2:-$ROBDP_HOME/DSB-Benchmark/scripts/create_tables.sql}
dta=$ROBDP_HOME/DSB-Benchmark/scripts/dsb_index_pg.sql
PSQL=${PSQL:-psql}
DB=${DB:-dsb}
ENCODING=${ENCODING:-UTF8}
INDEXES=${INDEXES:-dta}
export PGHOST=${PGHOST:-/tmp}
q() { "$PSQL" -X -q -v ON_ERROR_STOP=1 -d "$DB" "$@"; }

tables="call_center catalog_page catalog_returns catalog_sales customer
customer_address customer_demographics date_dim dbgen_version
household_demographics income_band inventory item promotion reason ship_mode
store store_returns store_sales time_dim warehouse web_page web_returns
web_sales web_site"

for t in $tables; do
  [ -f "$dat/$t.dat" ] || { echo "missing $dat/$t.dat" >&2; exit 1; }
done
[ -f "$schema" ] || { echo "missing $schema" >&2; exit 1; }
if [ "${DRY:-0}" = 1 ]; then
  for t in $tables; do echo "$t: $(wc -l < "$dat/$t.dat") rows in $dat/$t.dat"; done
  exit 0
fi

q -f "$schema"
bad=0
for t in $tables; do
  want=$(wc -l < "$dat/$t.dat" | tr -d ' ')
  start=$(date +%s)
  q -c "\\copy $t FROM '$dat/$t.dat' WITH (FORMAT csv, DELIMITER '|', QUOTE e'\\x01', NULL '', ENCODING '$ENCODING')"
  n=$(q -At -c "SELECT count(*) FROM $t")
  if [ "$n" != "$want" ]; then
    echo "$t: ROW COUNT $n, file has $want" >&2; bad=1
  else
    echo "$t: $n rows ($(( $(date +%s) - start ))s)"
  fi
done
[ $bad = 0 ] || { echo "row counts differ: stopping before indexing" >&2; exit 1; }
case $INDEXES in
  pk) ;;
  dta) q -f "$dta" ;;
  *) echo "INDEXES=$INDEXES: use pk or dta" >&2; exit 1 ;;
esac
q -c "VACUUM (ANALYZE)"
q -At -c "SELECT 'indexes ' || count(*) FROM pg_indexes WHERE schemaname = 'public'"
q -At -c "SELECT 'pg_stats md5 ' || md5(string_agg(tablename || '.' || attname || ':' || null_frac || ':' || n_distinct || ':' ||
           coalesce(most_common_vals::text, '') || coalesce(most_common_freqs::text, '') || coalesce(histogram_bounds::text, ''),
           '|' order by tablename, attname)) FROM pg_stats WHERE schemaname = 'public'"
q -At -c "SELECT 'reltuples ' || string_agg(relname || '=' || reltuples::bigint || '/allvis ' || relallvisible || '/' || relpages, ' ' ORDER BY relname)
          FROM pg_class WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace"
q -At -c "SELECT 'size ' || pg_size_pretty(pg_database_size('$DB'))"
