#!/usr/bin/env python3
"""Isolated reversed CPU/resident runs with unchanged SCF and physical gates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--ao', type=int, required=True)
    parser.add_argument('--mode', choices=['runtime-fresh', 'device-restart', 'geometry-update', 'fresh-session'], default='runtime-fresh')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    require(re.fullmatch(r'[a-z0-9-]+', args.label) is not None, 'unique simple label required')
    require(args.repeats >= 2 and args.ao > 0, 'invalid sample extent')
    binary, fixture = (ROOT / args.binary).resolve(), (ROOT / args.fixture).resolve()
    binary.relative_to(ROOT)
    fixture.relative_to(ROOT)
    output = HERE / (args.label + '.json')
    require(not output.exists(), 'retained evidence exists; choose a new label')
    signature = lambda record: [(o['energy_hartree'], o['iterations']) for o in record['observations']]
    controls = dict(TB_THREADS='1', RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1',
                    OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                    TB_GXTB_BENCH_EIGENSOLVER='sygvd', TB_DEBUG_WEBGPU_TELEMETRY='1')
    env = {k: v for k, v in os.environ.items() if not k.startswith('TB_')}
    env.update(controls)
    provenance = dict(binary=str(binary.relative_to(ROOT)), binary_sha256=digest(binary),
                      fixture=str(fixture.relative_to(ROOT)), fixture_sha256=digest(fixture),
                      runner_sha256=digest(Path(__file__)), controls=controls, nao=args.ao)
    cases = {}
    for order, policies in [('cr', ('cpu', 'resident')), ('rc', ('resident', 'cpu'))]:
        for policy in policies:
            raw_path = HERE / f'{args.label}-{order}-{policy}.json'
            require(not raw_path.exists(), 'retained raw measurement exists')
            command = ['/usr/bin/time', '-l', str(binary), args.mode, str(fixture),
                       '0', '0', str(args.repeats), '0.002', policy, '250']
            started = time.monotonic()
            try:
                result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                        text=True, timeout=180)
                raw = dict(command=command, exit_code=result.returncode, stdout=result.stdout,
                           stderr=result.stderr, timed_out=False)
            except subprocess.TimeoutExpired as error:
                text = lambda x: x.decode(errors='replace') if isinstance(x, bytes) else x or ''
                raw = dict(command=command, exit_code=None, stdout=text(error.stdout),
                           stderr=text(error.stderr), timed_out=True)
            raw.update(provenance, elapsed_s=time.monotonic()-started, policy=policy, order=order)
            records = [json.loads(line) for line in raw['stdout'].splitlines() if line.startswith('{')]
            observations = [r for r in records if r.get('record') == 'observation']
            rss = re.findall(r'(\d+)\s+maximum resident set size', raw['stderr'])
            raw.update(observations=observations, max_rss_bytes=int(rss[0]) if len(rss) == 1 else None,
                       binary_unchanged=digest(binary) == provenance['binary_sha256'],
                       fixture_unchanged=digest(fixture) == provenance['fixture_sha256'])
            raw['passed'] = (raw['exit_code'] == 0 and raw['binary_unchanged'] and raw['fixture_unchanged']
                and raw['max_rss_bytes'] is not None
                and len(observations) == args.repeats + int(args.mode == 'geometry-update')
                and all(o['converged'] and 0 < o['iterations'] <= 250
                    and math.isfinite(o['energy_hartree']) and math.isfinite(o['wall_ms'])
                    and o['wall_ms'] > 0 for o in observations))
            save(raw_path, raw)
            require(raw['passed'], 'failed execution retained in ' + str(raw_path))
            cases[order, policy] = raw
    row = dict(provenance, mode=args.mode, repeats=args.repeats, variants={}, raw={})
    for policy in ('cpu', 'resident'):
        samples = [cases[order, policy] for order in ('cr', 'rc')]
        require(signature(samples[0]) == signature(samples[1]), 'reverse-order trajectory changed')
        warm = [o for record in samples for o in record['observations'][1:]]
        values = [o['wall_ms'] for o in warm]
        residency = None if policy == 'cpu' else all(all(o['gpu'][k] == 0
            for k in ('buffer_allocations', 'pipeline_compilations', 'device_requests')) for o in warm)
        if policy == 'resident' and args.mode in ('runtime-fresh', 'device-restart'):
            require(residency, 'repeated resident execution rebuilt device resources')
        row['variants'][policy] = dict(median_ms=statistics.median(values), min_ms=min(values),
            max_ms=max(values), first_ms=[r['observations'][0]['wall_ms'] for r in samples],
            max_rss_bytes=max(r['max_rss_bytes'] for r in samples),
            cycles=[o['iterations'] for o in samples[0]['observations']], warm_residency=residency,
            sequence_ms=[sum(o['wall_ms'] for o in r['observations'][1:]) for r in samples])
        for order in ('cr', 'rc'):
            path = HERE / f'{args.label}-{order}-{policy}.json'
            row['raw'][str(path.relative_to(ROOT))] = digest(path)
    reference = cases['cr', 'resident']
    error = max(abs(a['energy_hartree'] - b['energy_hartree'])
                for a, b in zip(cases['cr', 'cpu']['observations'], reference['observations']))
    row['cpu_energy_error_eh'] = error
    row['energy_limit_eh'] = 2e-5 if args.ao <= 528 else 5e-5
    row['energy_passed'] = error <= row['energy_limit_eh']
    row['speedup_cpu_over_gpu'] = row['variants']['cpu']['median_ms'] / row['variants']['resident']['median_ms']
    if args.audit:
        require(args.mode in ('device-restart', 'geometry-update'), 'audit requires terminal state mode')
        audit_env = dict(env, TB_DEBUG_CANONICAL_FINAL_STATE='1')
        command = reference['command'][2:]
        result = subprocess.run(command, cwd=ROOT, env=audit_env, capture_output=True, text=True, timeout=180)
        records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        observations = [r for r in records if r.get('record') == 'observation']
        audits = [r for r in records if r.get('record') == 'canonical_final_audit']
        audit = dict(command=command, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                     controls=dict(controls, TB_DEBUG_CANONICAL_FINAL_STATE='1'), **{k: v for k, v in provenance.items() if k != 'controls'})
        audit['passed'] = (result.returncode == 0 and len(audits) == 1 and audits[0]['passed']
            and signature(dict(observations=observations)) == signature(reference)
            and digest(binary) == provenance['binary_sha256'])
        audit['audits'] = audits
        audit_path = HERE / f'{args.label}-audit.json'
        save(audit_path, audit)
        row['audit_passed'] = audit['passed']
        row['audits'] = audits
        row['raw'][str(audit_path.relative_to(ROOT))] = digest(audit_path)
    row['passed'] = row['energy_passed'] and row.get('audit_passed', True)
    save(output, row)
    print(json.dumps(row, allow_nan=False), flush=True)
    require(row['passed'], 'numerical gate failed; evidence retained')


if __name__ == '__main__':
    main()
