"""Compute shared Reqo feature normalization from train and test plan caches.

Reads estimated Total Cost and Plan Rows from every node. Runtime labels are
not used. Requires only the Python standard library; does not connect to PG.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def compute_stats(paths):
    lower = [math.inf, math.inf]
    upper = [-math.inf, -math.inf]
    sources = []
    for path in paths:
        content = path.read_bytes()
        items = json.loads(content)
        if not isinstance(items, list) or not items:
            raise ValueError(f'{path}: expected a nonempty complete plan cache')
        nodes = 0
        for item in items:
            stack = [item['plan']]
            while stack:
                node = stack.pop()
                for i, field in enumerate(('Total Cost', 'Plan Rows')):
                    value = float(node[field])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f'{path}: invalid {field}: {value}')
                    value = math.log1p(value)
                    lower[i] = min(lower[i], value)
                    upper[i] = max(upper[i], value)
                nodes += 1
                stack.extend(node.get('Plans', []))
        sources.append({'path': str(path.resolve()), 'candidates': len(items),
                        'nodes': nodes, 'sha256': hashlib.sha256(content).hexdigest()})
        del content, items
    if not sources:
        raise ValueError('No plan caches supplied')
    for i in range(2):
        if abs(upper[i] - lower[i]) < 1e-9:
            upper[i] = lower[i] + 1e-9
    return dict(log_total_cost_min=lower[0], log_total_cost_max=upper[0],
                log_plan_rows_min=lower[1], log_plan_rows_max=upper[1],
                scope='train+test', source_caches=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-input', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'{args.output}: use a fresh normalization output path')
    stats = compute_stats(args.cache_input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
