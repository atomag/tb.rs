#!/usr/bin/env python3
"""Physical state acceptance; coarse mixed and corrected raw residuals refer to distinct states."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
RAW=ROOT/'benchmarks/gpu-native-memory'
LIMITS=dict(metric_full=2e-6,projector_max=2e-6,residual_full=2e-5,fock_max=1e-6,shell_max=1e-6,atom_max=1e-6)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(line):
    return {k:float(v) for k,v in re.findall(r'([A-Za-z_]+)=([-+0-9.eE]+|nan|inf)',line)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--build',default='terminal-final0')
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--modes',nargs='+',choices=['runtime-fresh','runtime-restart','device-restart','geometry-update'],
                        default=['runtime-fresh','runtime-restart','device-restart','geometry-update'])
    args=parser.parse_args()
    build=json.loads((RAW/(args.build+'.json')).read_text())
    binary=ROOT/build['binary']
    assert build['execution_pass'] and digest(binary)==build['binary_sha256']
    controls=dict(build['controls'],TB_DEBUG_RESIDENT_PARITY='1')
    if args.local:
        controls['TB_DEBUG_RESIDENT_LOCAL_WARM']='1'
    env={k:v for k,v in os.environ.items() if not k.startswith('TB_')}
    env.update(controls)
    rows=[]
    for n,name in [(792,'caffeine12_dense.xyz'),(1024,'caffeine15_h2_17_1024ao.xyz')]:
        for mode,repeats in [('runtime-fresh',2),('runtime-restart',5),('device-restart',6),('geometry-update',6)]:
            if mode not in args.modes:
                continue
            path=HERE/f'{args.label}-{n}-{mode}.json'
            fixture=ROOT/'bench_data'/name
            command=[str(binary),mode,str(fixture),'0','0',str(repeats),'0.002','resident','250']
            if not path.exists():
                p=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=140)
                record=dict(command=command,controls=controls,binary_sha256=digest(binary),fixture_sha256=digest(fixture),
                            exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr,script_sha256=digest(Path(__file__)),diagnostic_not_timing=True)
                path.write_text(json.dumps(record,indent=2)+'\n')
            record=json.loads(path.read_text())
            assert record['command']==command and record['controls']==controls
            assert record['binary_sha256']==build['binary_sha256'] and record['fixture_sha256']==digest(fixture)
            observations=[]
            certificate=energy=None
            for line in record['stderr'].splitlines():
                if line.startswith('RESIDENT_TERMINAL '):
                    assert certificate is None
                    certificate=fields(line)
                elif line.startswith('RESIDENT_ENERGY '):
                    assert energy is None
                    energy=fields(line)
                elif line.startswith('RESIDENT_PARITY '):
                    assert certificate is not None and energy is not None
                    metric=dict(energy,**fields(line))
                    gates={k:0<=metric[k]<=bound for k,bound in LIMITS.items()}
                    gates.update(columns=metric['columns']==n,
                        electrons=abs(metric['electrons']-metric['expected'])<=5e-5,
                        same_density_energy=abs(metric['cpu_total']-metric['device_total'])<=2e-5,
                        metric_certificate=0<=certificate['metric']<=1e-6,
                        electron_certificate=0<=certificate['electron_error']<=5e-5,
                        physical_certificate=0<=certificate['final_residual']<=1.8e-5,
                        certificate_f64_agreement=abs(certificate['final_residual']-metric['residual_full'])<=1e-6,
                        controller=certificate['enabled']==1 and certificate['failed']==0 and 0<=certificate['corrections']<=4,
                        finite=all(math.isfinite(v) for d in (metric,certificate) for v in d.values()))
                    mixed_measured=certificate.get('coarse_mixed_measured',1)==1
                    if mixed_measured:
                        gates['coarse_mixed_certificate']=0<=certificate['coarse_mixed_residual']<=2e-5
                    else:
                        gates['explicit_inexact_method']=certificate['ritz_mode']==1
                    # Preserve this measurement: after correction the old mixed Fock
                    # no longer generated the returned orbitals. Its pre-correction
                    # residual was certified before any C or epsilon was overwritten.
                    observations.append(dict(metrics=metric,certificate=certificate,gates=gates,
                        coarse_mixed_eigensolve_applicable=mixed_measured,
                        old_mixed_operator_final_orbitals_residual=metric['mixed_residual_full']))
                    certificate=energy=None
            expected=repeats+int(mode=='geometry-update')
            row=dict(n=n,mode=mode,observations=observations,expected_observations=expected,
                     passed=record['exit_code']==0 and certificate is None and energy is None and len(observations)==expected
                            and all(all(o['gates'].values()) for o in observations),source_sha256=digest(path))
            rows.append(row)
            (HERE/(args.label+'-summary.json')).write_text(json.dumps(dict(limits=LIMITS,rows=rows,
                 all_passed=all(r['passed'] for r in rows)),indent=2,allow_nan=False)+'\n')
            print(n,mode,'pass',row['passed'],'corrections',[o['certificate']['corrections'] for o in observations],
                  'max_raw',max((o['metrics']['residual_full'] for o in observations),default=None),flush=True)
            if not row['passed']:
                print('FAILED',record['exit_code'],[{k:v for k,v in o['gates'].items() if not v} for o in observations],record['stderr'][-1600:])
    return 0 if all(r['passed'] for r in rows) else 1


if __name__=='__main__':
    raise SystemExit(main())
