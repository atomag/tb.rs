#!/usr/bin/env python3
"""Measure one standalone D4 workload in serial isolated processes, including peak RSS."""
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--atoms', type=int, required=True)
    parser.add_argument('--boundary', choices=['molecule', 'chain', 'slab', 'bulk'], default='molecule')
    parser.add_argument('--charges', choices=['provided', 'eeq', 'eeqgpu', 'eeqgpulowmem'], default='eeq')
    parser.add_argument('--model', choices=['d4', 'revd4'], default='d4')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.atoms < 3 or not 1 <= args.repeats <= 9:
        parser.error('measurement needs at least three atoms and 1..9 repeats')
    args.output.mkdir(parents=True, exist_ok=True)
    executable = args.binary.resolve()
    before = digest(executable)
    command = [str(executable), str(args.atoms), args.boundary, args.charges, args.model]
    records = []
    for repeat in range(args.repeats):
        stdout_path = args.output / f'{repeat}.stdout'
        stderr_path = args.output / f'{repeat}.stderr'
        start = time.monotonic()
        with stdout_path.open('w') as stdout, stderr_path.open('w') as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
            timed_out = False
            while True:
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    break
                if time.monotonic() - start > 8.0:
                    os.killpg(process.pid, signal.SIGKILL)
                    pid, status, usage = os.wait4(process.pid, 0)
                    timed_out = True
                    break
                time.sleep(0.003)
            process.returncode = os.waitstatus_to_exitcode(status)
        text = stdout_path.read_text()
        line = next((s for s in text.splitlines() if s.startswith('D4_EXPANDED ')), '')
        values = dict(re.findall(r'(\w+)=([^ ]+)', line))
        row = {'command': command, 'binary_sha256': before, 'wall_s': time.monotonic() - start,
               'peak_rss_bytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
               'user_s': usage.ru_utime, 'system_s': usage.ru_stime,
               'timeout': timed_out, 'exit_code': process.returncode, 'values': values,
               'stdout': str(stdout_path), 'stderr': str(stderr_path)}
        records.append(row)
        (args.output / f'{repeat}.json').write_text(json.dumps(row, indent=2))
        if timed_out or process.returncode or not values:
            print(json.dumps(row, indent=2))
            print(stderr_path.read_text()[-1500:])
            return 1
    assert digest(executable) == before, 'binary changed during measurement'
    fields = ['context_ms', 'prepare_ms', 'charge_solve_ms', 'cold_ms', 'warm_total_ms',
              'gpu_readback_ms', 'charge_response_ms', 'update_ms', 'gpu_bytes', 'charge_matrix_bytes', 'images']
    medians = {key: statistics.median(float(row['values'][key]) for row in records) for key in fields}
    medians['peak_rss_bytes'] = statistics.median(row['peak_rss_bytes'] for row in records)
    summary = {'binary_sha256': before, 'runs': records, 'medians': medians,
               'note': 'CPU charge preparation is cached on warm replay. GPU timing includes readback. RSS is separate from logical buffer bytes.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'case': command[1:], 'medians': medians, 'binary_sha256': before}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
