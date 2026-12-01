#!/bin/bash
# Rebuild install/m1 (PG-Robust, robdp/m1) and install/m4 (PG-Robust-v2, robdp/m2) on the server
# from the pulled sources, in fresh out-of-tree build directories with --enable-depend (header changes,
# e.g. m1's Path.score_obj, rebuild every object that uses them).
#   bash build_m1_m4.sh [ROBDP_HOME (default /home/ubuntu/robdp)] [JOBS (default 4)]
# The server on PGDATA must be stopped first: make install replaces the binaries it runs.
set -euo pipefail
R=${1:-/home/ubuntu/robdp}
J=${2:-4}
build() {   # build <source dir> <install name>
    local src=$R/$1 dest=$R/install/$2 b=$R/build/$2-$(git -C "$R/$1" rev-parse --short HEAD)
    if [ -f "$src/GNUmakefile" ]; then
        echo "== $2: $src was configured in-tree; building there (make clean first)"
        (cd "$src" && make -s clean && make -s -j"$J" && make -s install)
    else
        echo "== $2: $src ($(git -C "$src" log --oneline -1)) -> $b -> $dest"
        mkdir -p "$b"
        (cd "$b" && { [ -f config.status ] || "$src/configure" --prefix="$dest" --enable-depend --quiet; } \
            && make -s -j"$J" && make -s install)
    fi
    echo "== $2 installed: $("$dest/bin/postgres" --version)"
}
build PG-Robust m1
build PG-Robust-v2 m4
