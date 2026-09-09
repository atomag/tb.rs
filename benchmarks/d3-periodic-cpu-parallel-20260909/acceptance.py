#!/usr/bin/env python3
"""Complete periodic D3 latency and eta8 acceptance; no discarded timing samples."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXE = ROOT / 'target/release/examples/d3_cpu_damping_benchmark'
INPUT = ROOT / 'benchmarks/d3-cso-z-cpu-20260909/inputs/tio2_perturbed192.bench'
THREADS = (1, 4, 8)
SCHEMES = ('cso', 'z')
MODES = ('energy', 'gradient')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    paths = [p for p in (ROOT / 'crates/dftd3').rglob('*')
             if p.is_file() and p.suffix in ('.rs', '.in', '.wgsl', '.toml')]
    paths += [ROOT / 'Cargo.toml', ROOT / 'Cargo.lock']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def save(path: Path, value: object) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run(scheme: str, mode: str, threads: int, iterations: int, samples: int,
        warmup_ms: int, hashes: dict[str, str]) -> dict:
    if sha(EXE) != hashes['binary'] or sha(INPUT) != hashes['input']:
        raise RuntimeError('benchmark binary or input changed')
    env = dict(os.environ, DFTD3_NUM_THREADS=str(threads), TB_THREADS=str(threads),
               RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE',
               D3_BENCH_WARMUP_MS=str(warmup_ms))
    command = [str(EXE), str(INPUT), scheme, mode, str(threads), str(iterations),
               str(samples), '3']
    process_command = ['/usr/bin/time', '-l', *command] if platform.system() == 'Darwin' else command
    load = os.getloadavg()
    started = time.time()
    process = subprocess.run(process_command, cwd=ROOT, env=env, text=True,
                             capture_output=True, timeout=90, check=False)
    row = {'scheme': scheme, 'mode': mode, 'threads': threads, 'command': command,
           'started_at': started, 'wall_seconds': time.time() - started,
           'load_before': load, 'load_after': os.getloadavg(),
           'stdout': process.stdout, 'stderr': process.stderr, 'exit_code': process.returncode}
    if process.returncode:
        raise RuntimeError(json.dumps(row))
    line = next(x for x in process.stdout.splitlines() if x.startswith('rust,'))
    fields = line.split(',')
    assert len(fields) == 16
    assert fields[1:3] == [scheme, mode]
    assert list(map(int, fields[3:8])) == [192, 1, threads, iterations, samples]
    timings = [float(x) for x in next(x for x in process.stdout.splitlines()
                                    if x.startswith('SAMPLES_NS ')).split()[1:]]
    assert len(timings) == samples and all(math.isfinite(x) and x > 0 for x in timings)
    row.update(iterations=iterations, actual_warmups=int(fields[8]), samples_ns=timings,
               median_ns=statistics.median(timings), energy=float(fields[12]),
               gradient_l2_sq=float(fields[13]), sigma_l2_sq=float(fields[14]))
    assert all(math.isfinite(row[k]) for k in ('energy', 'gradient_l2_sq', 'sigma_l2_sq'))
    row['counters'] = {}
    for line in process.stderr.splitlines():
        match = re.match(r'\s*(\d+)\s+(maximum resident set size|peak memory footprint|instructions retired|cycles elapsed)\s*$', line)
        if match:
            row['counters'][match.group(2)] = int(match.group(1))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', required=True)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--warmup-ms', type=int, default=1000)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.label):
        raise ValueError('invalid output label')
    if args.rounds < 4 or args.iterations < 1 or args.samples < 3 or args.samples % 2 == 0:
        raise ValueError('invalid measurement counts')
    path = OUT / (args.label + '.json')
    if path.exists():
        raise FileExistsError(path)
    hashes = {'binary': sha(EXE), 'input': sha(INPUT), 'runner': sha(Path(__file__))}
    metadata = {'captured_at': time.time(), 'platform': platform.platform(),
                'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'hashes': hashes, 'source_before': source_hashes(), 'configuration': vars(args),
                'efficiency_definition': 'median(T1)/(8*median(T8)); same optimized binary',
                'timing_scope': 'warm complete public evaluation including allocations, image/power reconstruction, CN, C6, pair, ATM, derivatives, reductions, checksums and result return',
                'excluded': 'process launch, parsing, model and initial worker pool creation, warmups, output I/O',
                'scheduling': 'OS scheduled dedicated worker threads; no hard affinity; macOS workers all use user-initiated QoS',
                'cutoffs_bohr': [25, 50, 25], 'arithmetic': 'f64',
                'cso': {'s6': 1, 's9': 1, 'a1': .24, 'a2': 2.5, 'a3': 0, 'a4': 6.25, 'alp': 14},
                'z': {'s6': 1, 's8': 1, 's9': 1, 'a1': 200770, 'alp': 14}}
    result = {'metadata': metadata, 'rows': [], 'complete': False}
    save(path, result)
    old = json.loads((ROOT / 'benchmarks/d3-cso-z-cpu-20260909/results.json').read_text())
    references = {(s, m): next(r for r in old['raw'] if r['case'] == 'tio2_perturbed192'
                              and r['scheme'] == s and r['mode'] == m and r['backend'] == 'fortran')
                  for s in SCHEMES for m in MODES}
    for round_index in range(args.rounds):
        configurations = [(s, m, t) for s in SCHEMES for m in MODES for t in THREADS]
        if round_index % 2:
            configurations.reverse()
        for scheme, mode, threads in configurations:
            row = run(scheme, mode, threads, args.iterations, args.samples, args.warmup_ms, hashes)
            row['round'] = round_index
            reference = references[(scheme, mode)]
            row['reference_errors'] = {}
            for key in ('energy', 'gradient_l2_sq', 'sigma_l2_sq'):
                error = abs(row[key] - reference[key])
                row['reference_errors'][key] = error / max(abs(reference[key]), 1e-30)
                if error > max(2e-12, abs(reference[key]) * 2e-9):
                    result['rows'].append(row)
                    result['numerical_failure'] = key
                    save(path, result)
                    raise RuntimeError(f'numerical acceptance failed: {scheme} {mode} {key}')
            result['rows'].append(row)
            save(path, result)
            print(round_index, scheme, mode, threads, f'{row["median_ns"]/1e6:.6f} ms', flush=True)
    if source_hashes() != metadata['source_before'] or sha(EXE) != hashes['binary'] or sha(INPUT) != hashes['input']:
        result['provenance_failure'] = True
        save(path, result)
        raise RuntimeError('source/binary/input changed during acceptance')
    summary = []
    for scheme in SCHEMES:
        for mode in MODES:
            matching = [r for r in result['rows'] if r['scheme'] == scheme and r['mode'] == mode]
            medians = {t: statistics.median(r['median_ns'] for r in matching if r['threads'] == t)
                       for t in THREADS}
            for t in THREADS:
                rows = [r for r in matching if r['threads'] == t]
                summary.append({'scheme': scheme, 'mode': mode, 'threads': t,
                                'median_ms': medians[t] / 1e6,
                                'min_round_ms': min(r['median_ns'] for r in rows) / 1e6,
                                'max_round_ms': max(r['median_ns'] for r in rows) / 1e6,
                                'speedup': medians[1] / medians[t],
                                'efficiency': medians[1] / (t * medians[t]),
                                'peak_footprint_mib': statistics.median(r['counters'].get('peak memory footprint', 0) for r in rows) / 2**20,
                                'max_rss_mib': statistics.median(r['counters'].get('maximum resident set size', 0) for r in rows) / 2**20})
    result['summary'] = summary
    result['source_after'] = source_hashes()
    result['completed_at'] = time.time()
    result['complete'] = True
    result['target_passed'] = all(r['efficiency'] >= .90 for r in summary if r['threads'] == 8)
    save(path, result)
    with (OUT / (args.label + '.csv')).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps({'target_passed': result['target_passed'], 'summary': summary}, indent=2), flush=True)


if __name__ == '__main__':
    main()
