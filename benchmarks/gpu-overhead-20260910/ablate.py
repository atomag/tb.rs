#!/usr/bin/env python3
"""Serialized reversed-order ablations with immutable binaries and unchanged controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / 'benchmarks/gpu-native-memory'
CANONICAL_EVIDENCE = ROOT / 'benchmarks/gpu-canonical-20260910/final-evidence.json.gz'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def load_build(name):
    path = RAW / (name + '.json')
    if path.is_file():
        return load(path)
    require(CANONICAL_EVIDENCE.is_file(), 'missing canonical evidence bundle')
    packed = json.loads(gzip.decompress(CANONICAL_EVIDENCE.read_bytes()))
    key = str(path.relative_to(ROOT))
    require(key in packed, 'missing build evidence: ' + key)
    return packed[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--baseline', default='canonical-final')
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--sizes', nargs='+', type=int, default=[792, 1024])
    parser.add_argument('--modes', nargs='+', default=['runtime-fresh', 'geometry-update'])
    parser.add_argument('--policy', choices=['cpu', 'resident'], default='resident')
    args = parser.parse_args()
    require(re.fullmatch(r'[a-z0-9-]+', args.label), 'lowercase simple label required')
    builds = {v:load_build(name) for v,name in [('baseline',args.baseline),('candidate',args.candidate)]}
    for b in builds.values():
        require(b['execution_pass'] and b['source_unchanged'], 'invalid build')
        require(digest(ROOT/b['binary']) == b['binary_sha256'], 'modified binary')
    expected_rows = len(args.sizes)*len(args.modes)
    require(len(set(args.sizes))*len(set(args.modes)) == expected_rows, 'duplicate cases')
    summary_path = HERE/(args.label+'-summary.json')
    require(not summary_path.exists(), 'use a new ablation label')
    rows = []
    for n in args.sizes:
        for mode in args.modes:
            repeats = 6 if mode in ('geometry-update','device-restart') else 3
            cases = {}
            for order, variants in [('ab',('baseline','candidate')),('ba',('candidate','baseline'))]:
                for variant in variants:
                    label = f'{args.label}-{n}-{mode}-{order}-{variant}'
                    path = RAW/(label+'.json')
                    require(not path.exists(), 'existing raw label '+label)
                    cmd = [sys.executable,'benchmarks/gpu-native-memory.py','measure',label,
                        '--binary',builds[variant]['binary'],'--size',str(n),'--mode',mode,
                        '--repeats',str(repeats),'--policy',args.policy]
                    result = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=180)
                    require(result.returncode == 0, label+'\n'+result.stdout[-1000:]+'\n'+result.stderr[-2000:])
                    record = load(path)
                    require(record['execution_pass'] and record['binary_unchanged'], 'failed measurement')
                    require(record['binary_sha256'] == builds[variant]['binary_sha256'], 'wrong measured binary')
                    require(record['fixture_sha256'] == digest(ROOT/record['fixture']), 'changed fixture')
                    require(len(record['observations']) == repeats+int(mode=='geometry-update'), 'incomplete observations')
                    cases[order+'-'+variant] = record
            signature = lambda r:[(o['energy_hartree'],o['iterations']) for o in r['observations']]
            row = dict(n=n,mode=mode,policy=args.policy,variants={},raw={})
            for variant in builds:
                records = [cases[order+'-'+variant] for order in ('ab','ba')]
                require(signature(records[0]) == signature(records[1]), 'reverse-order numerical drift')
                warm = [o for r in records for o in r['observations'][1:]]
                residency = args.policy=='cpu' or all(all(o['gpu'][k]==0 for k in
                    ('buffer_allocations','pipeline_compilations','device_requests')) for o in warm)
                require(residency, 'warm resource churn')
                row['variants'][variant] = dict(median_ms=statistics.median(o['wall_ms'] for o in warm),
                    sequence_ms=[sum(o['wall_ms'] for o in r['observations'][1:]) for r in records],
                    max_rss_bytes=max(r['max_rss_bytes'] for r in records),
                    cycles=[o['iterations'] for o in records[0]['observations']],residency=residency)
            a, b = cases['ab-baseline'], cases['ab-candidate']
            require(a['fixture_sha256'] == b['fixture_sha256'], 'different fixtures')
            error = max(abs(x['energy_hartree']-y['energy_hartree']) for x,y in zip(a['observations'],b['observations']))
            require(error <= (2e-5 if n<=528 else 5e-5), 'baseline energy difference outside acceptance')
            row['max_energy_difference'] = error
            row['identical_trajectory'] = signature(a)==signature(b)
            row['delta_percent'] = 100*(row['variants']['candidate']['median_ms']/row['variants']['baseline']['median_ms']-1)
            for key in cases:
                path=RAW/f'{args.label}-{n}-{mode}-{key}.json'
                row['raw'][str(path.relative_to(ROOT))] = digest(path)
            rows.append(row)
            summary_path.write_text(json.dumps(dict(builds=builds,rows=rows,
                expected_rows=expected_rows,complete=len(rows)==expected_rows),indent=2,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)


if __name__ == '__main__':
    main()
