#!/usr/bin/env python3
"""Canonical publication audit; each candidate must pass independent f64 residuals."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / 'benchmarks/gpu-native-memory'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(line):
    return {k: float(v) for k, v in re.findall(r'([A-Za-z_]+)=([-+0-9.eE]+|nan|inf)', line)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--build', required=True)
    parser.add_argument('--modes', nargs='+', default=['runtime-fresh', 'runtime-restart', 'device-restart', 'geometry-update'])
    args = parser.parse_args()
    build = json.loads((RAW / f'{args.build}.json').read_text())
    binary = ROOT / build['binary']
    assert build['execution_pass'] is True and digest(binary) == build['binary_sha256']
    env = {k:v for k,v in os.environ.items() if not k.startswith('TB_')}
    controls = dict(build['controls'], TB_DEBUG_RESIDENT_PARITY='1')
    env.update(controls)
    repeats_by_mode = {'runtime-fresh':2, 'runtime-restart':5, 'device-restart':6, 'geometry-update':6}
    rows = []
    for n, filename in [(792,'caffeine12_dense.xyz'),(1024,'caffeine15_h2_17_1024ao.xyz')]:
        for mode in args.modes:
            fixture = ROOT / 'bench_data' / filename
            repeats = repeats_by_mode[mode]
            command = [str(binary),mode,str(fixture),'0','0',str(repeats),'0.002','resident','250']
            path = HERE / f'{args.label}-{n}-{mode}.json'
            if not path.exists():
                run = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=180)
                path.write_text(json.dumps(dict(command=command,controls=controls,exit_code=run.returncode,
                    stdout=run.stdout,stderr=run.stderr,binary_sha256=digest(binary),fixture_sha256=digest(fixture),
                    harness_sha256=digest(Path(__file__))),indent=2,allow_nan=False)+'\n')
            record = json.loads(path.read_text())
            assert record['command']==command and record['controls']==controls
            assert record['binary_sha256']==build['binary_sha256'] and record['fixture_sha256']==digest(fixture)
            observations = []
            certificate = energy = stationarity = None
            for line in record['stderr'].splitlines():
                if line.startswith('RESIDENT_TERMINAL '): certificate = fields(line)
                elif line.startswith('RESIDENT_ENERGY '): energy = fields(line)
                elif line.startswith('RESIDENT_STATIONARITY '): stationarity = fields(line)
                elif line.startswith('RESIDENT_PARITY '):
                    assert certificate is not None and energy is not None and stationarity is not None
                    m = dict(energy, **fields(line))
                    gates = dict(
                        canonical_residual=0 <= m['residual_full'] <= 2e-5,
                        device_canonical=0 <= certificate['canonical_residual'] <= 2e-5,
                        canonical_agreement=abs(certificate['canonical_residual']-m['residual_full'])<=1e-6,
                        pre_canonical_stationarity=0<=certificate['final_stationarity']<=1.9e-5,
                        metric=0<=m['metric_full']<=2e-6,
                        projector=0<=m['projector_max']<=2e-6,
                        electron_count=abs(m['electrons']-m['expected'])<=5e-5,
                        same_density_energy=abs(m['cpu_total']-m['device_total'])<=2e-5,
                        fock=0<=m['fock_max']<=1e-6,
                        shell=0<=m['shell_max']<=1e-6,
                        atom=0<=m['atom_max']<=1e-6,
                        columns=m['columns']==n,
                        controller=certificate['enabled']==1 and certificate['failed']==0 and 0<=certificate['corrections']<=4,
                        finite=all(math.isfinite(v) for d in (certificate,m,stationarity) for v in d.values()),
                    )
                    observations.append(dict(certificate=certificate,metrics=m,stationarity=stationarity,gates=gates))
                    certificate = energy = stationarity = None
            expected = repeats + int(mode=='geometry-update')
            passed = record['exit_code']==0 and len(observations)==expected and all(all(o['gates'].values()) for o in observations)
            row = dict(n=n,mode=mode,expected=expected,passed=passed,observations=observations,evidence=path.name,sha256=digest(path))
            rows.append(row)
            (HERE/f'{args.label}-summary.json').write_text(json.dumps(dict(binary_sha256=build['binary_sha256'],
                source_archive_sha256=build['source_archive_sha256'],rows=rows,all_passed=all(r['passed'] for r in rows)),indent=2,allow_nan=False)+'\n')
            print(n,mode,'passed',passed,'max_residual',max((o['metrics']['residual_full'] for o in observations),default=None),
                  'bad_gates',[[k for k,v in o['gates'].items() if not v] for o in observations],flush=True)
            if not passed:
                print(record['stderr'][-3500:],flush=True)
                raise SystemExit(1)


if __name__ == '__main__':
    main()
