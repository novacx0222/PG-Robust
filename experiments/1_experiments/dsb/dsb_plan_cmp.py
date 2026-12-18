"""Compare the plans of two DSB plan_collect.py experiments query by query (e.g. the server run against the
local one: with the same statistics, profiles, binary and planner settings the plans must be equal).

    python3 dsb_plan_cmp.py EXP_A EXP_B [--mode m7] [--configs ec,ep,ec_8ec,ep_8ep]

Per member: the queries of both, how many have the same plan shape, and the first few that differ.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_hints  # noqa: E402


def load(exp, mode):
    out = {}
    for line in open(f'{os.path.expanduser(exp)}/plans/{mode}/hints.jsonl'):
        if line.strip():
            r = plan_hints.unpack_row(json.loads(line))
            out[r['query']] = r          # the last line of a query wins
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--mode', default='m7')
    ap.add_argument('--configs', default='ec,ep,ec_8ec,ep_8ep')
    args = ap.parse_args()
    for mode, tags in (('m0', ['pg']), (args.mode, args.configs.split(','))):
        A, B = load(args.a, mode), load(args.b, mode)
        qs = sorted(set(A) & set(B))
        for t in tags:
            diff = [q for q in qs if (A[q].get(t) or {}).get('shape') != (B[q].get(t) or {}).get('shape')]
            print(f'{mode}.{t:8s} {len(qs) - len(diff):5d} / {len(qs)} same plan'
                  + (f'   differ: {", ".join(diff[:5])}{" ..." if len(diff) > 5 else ""}' if diff else ''))


if __name__ == '__main__':
    main()
