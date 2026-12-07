#!/usr/bin/env python3
"""Audit one 001–004/five-profile run per carrier and compare a saved baseline.

Reads logs only; does not launch FVP, modify fixtures, or enter production code.
Each input directory must contain normal-world.log and secure-world.log.
"""
import argparse
import json
import re
from pathlib import Path

PROFILES = ('REFERENCE', 'DYNAMIC_DATA', 'PARALLEL_1', 'PARALLEL_2', 'PARALLEL_4')
MODELS = ('001', '002', '003', '004')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse(directory, variant):
    normal = (directory / 'normal-world.log').read_text(errors='replace')
    secure = (directory / 'secure-world.log').read_text(errors='replace')
    require(not re.search(r'\[ERROR\]|\[test\] FAILED|Kernel panic', normal),
            f'{directory}: REE error')
    require(not re.search(r'panic|abort|E/TC:|E/TA:', secure, re.I),
            f'{directory}: secure-world error')
    result, fixtures, inputs = {}, {}, {}
    fixture, counters = None, None
    for line in normal.splitlines():
        m = re.search(r'\[model-fixture\] version=1 parameters_fnv1a64=([0-9a-f]+)', line)
        if m:
            fixture = m[1]
        m = re.search(r'\[model-(00[1-4])\] architecture=', line)
        if m:
            fixtures[m[1]] = fixture
        m = re.search(r'\[model-(00[1-4])\] input_fnv1a64=([0-9a-f]+)', line)
        if m:
            inputs[m[1]] = m[2]
        if '[confinfer][parallel-perf]' in line:
            counters = {k: int(v) for k, v in re.findall(
                r'\b(workers|computes|barriers|tiles)=(\d+)', line)}
        m = re.search(r'\[model-(00[1-4])\] profile=(\w+) \[perf\].*mean_us=([\d.]+)', line)
        if m:
            model, profile, us = m.groups()
            key = f'{model}/{profile}'
            require(key not in result, f'{directory}: repeated {key}; use one run per input')
            result[key] = {'ms': float(us) / 1000}
            if profile.startswith('PARALLEL_'):
                require(counters is not None, f'{key}: missing parallel counters')
                result[key]['counters'] = counters
                counters = None
        m = re.search(r'\[model-(00[1-4])\] profile=(\w+) output_fnv1a64=([0-9a-f]+)', line)
        if m:
            result[f'{m[1]}/{m[2]}']['output_hash'] = m[3]
        m = re.search(r'\[model-(00[1-4])\] profile=(\w+) max_abs_diff=(\S+) max_relative_diff=(\S+)', line)
        if m:
            result[f'{m[1]}/{m[2]}'].update(abs_diff=float(m[3]), relative_diff=float(m[4]))
    require(set(result) == {f'{m}/{p}' for m in MODELS for p in PROFILES},
            f'{directory}: expected all 20 profiles')
    for model in MODELS:
        require(f'[model-{model}] passed' in normal and
                f'TEST_RC_TS{variant}_{model}=0' in normal,
                f'{directory}: missing pass/zero-exit evidence for {model}')
        require(fixtures.get(model) and inputs.get(model), f'{model}: missing fixture hash')
    for key, value in result.items():
        require(value['ms'] > 0 and 'output_hash' in value, f'{key}: invalid measurement')
        value.update(parameters_hash=fixtures[key[:3]], input_hash=inputs[key[:3]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ts0', required=True, type=Path)
    parser.add_argument('--ts1', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path,
                        help='JSON containing variants.0 and variants.1')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--review-percent', type=float, default=2.0,
                        help='review trigger, not a statistical equivalence margin')
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())['variants']
    current = {str(v): parse(getattr(args, f'ts{v}'), v) for v in (0, 1)}
    rows = []
    for variant, results in current.items():
        for key, value in results.items():
            old = baseline[variant][key]
            require(all(value[f] == old[f] for f in ('parameters_hash', 'input_hash')),
                    f'{variant}/{key}: input/parameters changed; performance not comparable')
            delta = 100 * (value['ms'] / old['ms'] - 1)
            rows.append(dict(variant=int(variant), test=key, baseline_ms=old['ms'],
                             current_ms=value['ms'], change_percent=delta,
                             review_required=abs(delta) > args.review_percent,
                             output_hash_equal=value['output_hash'] == old['output_hash'],
                             counters_equal=value.get('counters') == old.get('counters')))
    # Output changes are reported, not automatically called numerical failures:
    # accepted floating-point reorderings need the demo's numerical oracle.
    report = dict(variants=current, rows=rows,
                  logs={str(v): str(getattr(args, f'ts{v}').resolve()) for v in (0, 1)},
                  baseline=str(args.baseline.resolve()), review_percent=args.review_percent)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'Validated 40 profiles; review triggers: {sum(r["review_required"] for r in rows)}')
    print(f'Historical change range: {min(r["change_percent"] for r in rows):+.3f}%'
          f' .. {max(r["change_percent"] for r in rows):+.3f}%')


if __name__ == '__main__':
    main()
