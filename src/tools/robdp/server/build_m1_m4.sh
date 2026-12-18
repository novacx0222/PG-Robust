#!/bin/bash
# Rebuild install/m1 (PG-Robust, branch old) and install/m4 (PG-Robust-v2, branch robdp) on the server
# from the pulled sources, in fresh out-of-tree build directories with --enable-depend (header changes,
# e.g. m1's Path.score_obj, rebuild every object that uses them).
#   bash build_m1_m4.sh [ROBDP_HOME (default /home/ubuntu/robdp)] [JOBS (default 4)] [TARGETS (default "m1 m4")]
# TARGETS: install names; m1 builds PG-Robust, m3 ... m7 build PG-Robust-v2 at its checked-out commit
# (e.g. "m5" after pulling robdp at tag robdp-m5 or later: install/m4 keeps m4; "m6" for robust_keep_features:
# install/m5 keeps m5, whose binary md5 the saved envelopes are checked against; "m7" at tag robdp-m7; "m8" at tag robdp-m8).
# The server on PGDATA must be stopped first: make install replaces the binaries it runs.
set -euo pipefail
R=${1:-/home/ubuntu/robdp}
J=${2:-4}
build() {   # build <source dir> <install name>
    local src=$R/$1 dest=$R/install/$2 b=$R/build/$2-$(git -C "$R/$1" rev-parse --short HEAD)
    if [ -f "$src/GNUmakefile" ]; then
        local pre
        pre=$(sed -n 's/^prefix := //p' "$src/src/Makefile.global")
        if [ "$pre" != "$dest" ]; then
            echo "== $2: $src is configured in-tree for prefix $pre, not $dest: it would install there; stop"
            echo "   (make distclean in $src, then rerun: the build goes out of tree)"
            exit 1
        fi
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
for t in ${3:-m1 m4}; do
    case $t in
        m1) build PG-Robust m1 ;;
        m3|m4|m5|m6|m7|m8) build PG-Robust-v2 "$t" ;;
        *) echo "unknown target $t (m1, m3, m4, m5, m6, m7, m8)"; exit 1 ;;
    esac
done
