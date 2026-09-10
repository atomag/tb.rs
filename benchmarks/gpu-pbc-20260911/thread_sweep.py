#!/usr/bin/env python3
"""Compare explicit CPU worker budgets with a one-host-thread resident GPU."""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
from run import ROOT, HERE, digest, require, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--binary', required=True)
    parser.add_argument('--fixture', required=True)
    parser.add_argument('--ao', type=int, required=True)
    parser.add_argument('--threads', type=int, nargs='+', default=[8, 16])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    require(re.fullmatch(r'[a-z0-9-]+', args.label) is not None, 'simple unique label required')
    require(args.ao > 0 and args.repeats >= 2 and all(n > 0 for n in args.threads), 'invalid extent')
    binary, fixture = (ROOT / args.binary).resolve(), (ROOT / args.fixture).resolve()
    binary.relative_to(ROOT)
    fixture.relative_to(ROOT)
    provenance = dict(binary=args.binary, binary_sha256=digest(binary), fixture=args.fixture,
                      fixture_sha256=digest(fixture), runner_sha256=digest(HERE / 'thread_sweep.py'))
    limit = 2e-5 if args.ao <= 528 else 5e-5
    rows = []
    for threads in args.threads:
        runs = {'cpu': [], 'resident': []}
        for order, policies in [('cr', ('cpu', 'resident')), ('rc', ('resident', 'cpu'))]:
            for policy in policies:
                budget = threads if policy == 'cpu' else 1
                controls = {k: str(budget) for k in ('TB_THREADS', 'RAYON_NUM_THREADS',
                    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}
                controls.update(TB_GXTB_BENCH_EIGENSOLVER='sygvd', TB_DEBUG_WEBGPU_TELEMETRY='1')
                env = {k: v for k, v in os.environ.items() if not k.startswith('TB_')}
                env.update(controls)
                command = ['/usr/bin/time', '-l', str(binary), 'runtime-fresh', str(fixture),
                           '0', '0', str(args.repeats), '0.002', policy, '250']
                result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                        text=True, timeout=180)
                records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
                obs = [r for r in records if r.get('record') == 'observation']
                rss = re.findall(r'(\d+)\s+maximum resident set size', result.stderr)
                raw = dict(provenance, command=command, controls=controls, exit_code=result.returncode,
                           stdout=result.stdout, stderr=result.stderr, observations=obs,
                           peak_rss_bytes=int(rss[0]) if len(rss) == 1 else None)
                raw['passed'] = (result.returncode == 0 and len(obs) == args.repeats
                    and raw['peak_rss_bytes'] is not None and all(o['converged']
                    and 0 < o['iterations'] <= 250 and math.isfinite(o['energy_hartree'])
                    and math.isfinite(o['wall_ms']) and o['wall_ms'] > 0 for o in obs))
                raw_path = HERE / f'{args.label}-t{threads}-{order}-{policy}.json'
                save(raw_path, raw)
                require(raw['passed'], 'failed execution retained: ' + str(raw_path))
                runs[policy].append(raw)
        variants = {}
        for policy, records in runs.items():
            warm = [o for record in records for o in record['observations'][1:]]
            values = [o['wall_ms'] for o in warm]
            if policy == 'resident':
                require(all(all(o['gpu'][k] == 0 for k in
                    ('buffer_allocations', 'pipeline_compilations', 'device_requests')) for o in warm),
                    'warm resident resources were rebuilt')
            variants[policy] = dict(median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                cycles=[o['iterations'] for o in warm], peak_rss_bytes=max(r['peak_rss_bytes'] for r in records))
        energies = {p: [o['energy_hartree'] for r in records for o in r['observations']]
                    for p, records in runs.items()}
        error = max(abs(a-b) for a in energies['cpu'] for b in energies['resident'])
        row = dict(nao=args.ao, cpu_threads_requested=threads, gpu_host_threads_requested=1,
                   variants=variants, max_energy_error_eh=error, energy_limit_eh=limit,
                   speedup_cpu_over_gpu=variants['cpu']['median_ms']/variants['resident']['median_ms'],
                   passed=error <= limit)
        rows.append(row)
        print(json.dumps(row), flush=True)
        require(row['passed'], 'cross-backend energy acceptance failed')
    require(digest(binary) == provenance['binary_sha256'], 'binary changed')
    require(digest(fixture) == provenance['fixture_sha256'], 'fixture changed')
    save(HERE / (args.label + '.json'), dict(provenance, rows=rows, passed=True))


if __name__ == '__main__':
    main()
