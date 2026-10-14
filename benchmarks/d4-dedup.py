#!/usr/bin/env python3
"""Run one fixed D4 case in isolated A/B/B/A processes; no compilation in timings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_one(executable, environment, directory, stem):
    stdout_path = directory / (stem + '.stdout')
    stderr_path = directory / (stem + '.stderr')
    command = [str(Path(executable).resolve()), 'benchmark::gpu_dedup_benchmark',
               '--exact', '--ignored', '--test-threads=1', '--nocapture']
    started = time.monotonic()
    with stdout_path.open('w') as stdout, stderr_path.open('w') as stderr:
        process = subprocess.Popen(command, env={**os.environ, **environment},
                                   stdout=stdout, stderr=stderr, start_new_session=True)
        timed_out = False
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() - started > 8.0:
                os.killpg(process.pid, signal.SIGKILL)
                pid, status, usage = os.wait4(process.pid, 0)
                timed_out = True
                break
            time.sleep(0.002)
        process.returncode = os.waitstatus_to_exitcode(status)
    record = {'command': command, 'environment': environment,
              'binary_sha256': digest(executable), 'exit_code': process.returncode,
              'timeout': timed_out, 'wall_s': time.monotonic() - started,
              'peak_rss_bytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
              'user_s': usage.ru_utime, 'system_s': usage.ru_stime,
              'stdout': str(stdout_path), 'stderr': str(stderr_path)}
    text = stderr_path.read_text()
    metrics = next((line for line in text.splitlines() if line.startswith('D4_DEDUP ')), '')
    record['metrics'] = dict(re.findall(r'(\w+)=([^ ]+)', metrics))
    result = next((line for line in text.splitlines() if line.startswith('D4_DEDUP_OBSERVABLES ')), '')
    if result:
        payload = result.split('GpuD4Result ', 1)[1]
        payload = re.sub(r'(\w+):', r'"\1":', payload)
        record['observables'] = json.loads(payload)
    record['device'] = next((line for line in text.splitlines() if line.startswith('D4_DEVICE ')), '')
    record['passed'] = process.returncode == 0 and not timed_out and bool(metrics)
    (directory / (stem + '.json')).write_text(json.dumps(record, indent=2))
    return record


def flatten(value):
    if isinstance(value, list):
        for child in value:
            yield from flatten(child)
    else:
        yield value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', required=True, type=Path)
    parser.add_argument('--after', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--kind', choices=['d4', 'd4s', 'revd4'], default='d4')
    parser.add_argument('--atoms', type=int, default=256)
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--atm', choices=['neutral', 'provided', 'off'], default='neutral')
    parser.add_argument('--precision', choices=['f32', 'compensated'], default='compensated')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    environment = {'D4_BENCH_KIND': args.kind, 'D4_BENCH_N': str(args.atoms),
                   'D4_BENCH_MIXED': str(int(args.mixed)), 'D4_BENCH_ATM': args.atm,
                   'D4_BENCH_PRECISION': args.precision}
    hashes = {'before': digest(args.before), 'after': digest(args.after)}
    records = []
    for ordinal, label in enumerate(['before', 'after', 'after', 'before']):
        executable = args.before if label == 'before' else args.after
        record = run_one(executable, environment, args.output, f'{ordinal}-{label}')
        record['label'] = label
        records.append(record)
        if not record['passed']:
            print(json.dumps(record, indent=2))
            return 1
    assert hashes == {'before': digest(args.before), 'after': digest(args.after)}
    summary = {'environment': environment, 'binaries': hashes, 'order': 'ABBA', 'runs': records}
    measures = ['resident_us', 'encode_us', 'host_us', 'bytes', 'c6_bytes', 'prepare_ms', 'context_ms']
    summary['comparison'] = {}
    for name in measures + ['peak_rss_bytes']:
        values = {}
        for label in hashes:
            samples = [float(r[name] if name == 'peak_rss_bytes' else r['metrics'][name])
                       for r in records if r['label'] == label]
            values[label] = statistics.median(samples)
        values['change_pct'] = 100 * (values['after'] / values['before'] - 1)
        summary['comparison'][name] = values
    left = next(r['observables'] for r in records if r['label'] == 'before')
    right = next(r['observables'] for r in records if r['label'] == 'after')
    summary['max_abs_change'] = {}
    for name, value in left.items():
        a, b = list(flatten(value)), list(flatten(right[name]))
        assert len(a) == len(b)
        summary['max_abs_change'][name] = max(abs(x - y) for x, y in zip(a, b))
    summary['passed'] = all(v < 2e-6 for v in summary['max_abs_change'].values())
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'runs'}, indent=2))
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
