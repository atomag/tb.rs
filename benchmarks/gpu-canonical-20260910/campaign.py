#!/usr/bin/env python3
"""Serialized immutable CPU/GPU lifecycle comparison and post-trajectory audit."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
RAW=ROOT/'benchmarks/gpu-native-memory'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(ok,message):
    if not ok: raise RuntimeError(message)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('label');ap.add_argument('--build',required=True)
    ap.add_argument('--sizes',type=int,nargs='+',default=[792,1024])
    ap.add_argument('--modes',nargs='+',default=['runtime-fresh','device-restart','geometry-update'])
    ap.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    builds={'baseline':load(RAW/'terminal-final2.json'),'candidate':load(RAW/f'{args.build}.json')}
    for b in builds.values():
        require(b['execution_pass'] is True and digest(ROOT/b['binary'])==b['binary_sha256'],'invalid build')
    require(len(set(args.sizes)) == len(args.sizes) and len(set(args.modes)) == len(args.modes), 'duplicate cases')
    expected_rows = len(args.sizes) * len(args.modes)
    def validate_measurement(record, build, count, fixture=None):
        require(record['execution_pass'] is True and record['binary_unchanged'] is True, 'failed measurement')
        require(record['binary_sha256'] == build['binary_sha256'], 'measurement binary changed')
        require(record['fixture_sha256'] == digest(ROOT/record['fixture']), 'measurement fixture changed')
        if fixture is not None:
            require(record['fixture_sha256'] == fixture, 'different CPU/GPU fixtures')
        require(len(record['observations']) == count, 'incomplete measurement observations')
        for o in record['observations']:
            require(o['converged'] is True and o['iterations'] > 0, 'unconverged observation')
            require(math.isfinite(o['energy_hartree']) and math.isfinite(o['wall_ms']) and o['wall_ms'] > 0, 'nonfinite observation')
    rows=[]
    for n in args.sizes:
        for mode in args.modes:
            repeats=6 if mode in ['geometry-update','device-restart'] else 3
            cases={}
            for order,variants in [('ab',['baseline','candidate']),('ba',['candidate','baseline'])]:
                for variant in variants:
                    name=f'{args.label}-{n}-{mode}-{order}-{variant}'
                    path=RAW/f'{name}.json';b=builds[variant]
                    if not path.exists():
                        subprocess.run([sys.executable,'benchmarks/gpu-native-memory.py','measure',name,
                            '--binary',b['binary'],'--size',str(n),'--mode',mode,'--repeats',str(repeats)],
                            cwd=ROOT,check=True,capture_output=True,text=True,timeout=180)
                    r=load(path)
                    require(r['execution_pass'] is True and r['binary_sha256']==b['binary_sha256'],'failed measurement')
                    validate_measurement(r, b, repeats + int(mode == 'geometry-update'))
                    cases[f'{order}-{variant}']=r
            cpu_name=f'{args.label}-{n}-{mode}-cpu';cpu_path=RAW/f'{cpu_name}.json'
            if not cpu_path.exists():
                subprocess.run([sys.executable,'benchmarks/gpu-native-memory.py','measure',cpu_name,
                    '--binary',builds['candidate']['binary'],'--size',str(n),'--mode',mode,
                    '--repeats',str(repeats),'--policy','cpu'],cwd=ROOT,check=True,capture_output=True,text=True,timeout=180)
            cpu=load(cpu_path)
            validate_measurement(cpu, builds['candidate'], repeats + int(mode == 'geometry-update'), cases['ab-candidate']['fixture_sha256'])
            variants={}
            for variant in builds:
                records=[cases[f'{order}-{variant}'] for order in ['ab','ba']]
                signature=lambda r:[(o['iterations'],o['energy_hartree']) for o in r['observations']]
                require(signature(records[0])==signature(records[1]),'reverse order changed numerical trajectory')
                warm=[o for r in records for o in r['observations'][1:]]
                err=max(abs(o['energy_hartree']-cpu['observations'][i]['energy_hartree'])
                    for r in records for i,o in enumerate(r['observations']))
                limit=2e-5 if n<=528 else 5e-5
                require(err<=limit,f'CPU energy failure {n} {mode}: {err}')
                residency=all(all(o['gpu'][k]==0 for k in ['buffer_allocations','pipeline_compilations','device_requests']) for o in warm)
                require(residency,'warm resources reallocated')
                variants[variant]={'median_ms':statistics.median(o['wall_ms'] for o in warm),
                    'sequence_ms':[sum(o['wall_ms'] for o in r['observations'][1:]) for r in records],
                    'cycles':[o['iterations'] for o in records[0]['observations']],
                    'max_rss_bytes':max(r['max_rss_bytes'] for r in records),'cpu_error':err,'cpu_limit':limit,
                    'warm_residency':residency}
            audits=[]
            if args.audit and mode in ['geometry-update','device-restart'] and n>528:
                reference=cases['ab-candidate'];b=builds['candidate']
                for count in range(1,repeats+1):
                    path=HERE/f'{args.label}-{n}-{mode}-prefix{count}.json'
                    command=list(reference['command'][2:]);command[5]=str(count)
                    env={k:v for k,v in os.environ.items() if not k.startswith('TB_')}
                    env.update(b['controls']);env['TB_DEBUG_CANONICAL_FINAL_STATE']='1'
                    if not path.exists():
                        r=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=150)
                        path.write_text(json.dumps({'command':command,'exit_code':r.returncode,'stdout':r.stdout,
                            'stderr':r.stderr,'binary_sha256':digest(ROOT/b['binary']),
                            'fixture_sha256':reference['fixture_sha256'],'controls':dict(b['controls'],TB_DEBUG_CANONICAL_FINAL_STATE='1')},indent=2)+'\n')
                    r=load(path);require(r['exit_code']==0,f'exact trajectory audit failed: {path.name}\n{r["stderr"][-2000:]}')
                    require(r['command'] == command and r['binary_sha256'] == b['binary_sha256'], 'audit command or binary changed')
                    require(r['fixture_sha256'] == reference['fixture_sha256'], 'audit fixture changed')
                    require(r['controls'] == dict(b['controls'],TB_DEBUG_CANONICAL_FINAL_STATE='1'), 'audit controls changed')
                    records=[json.loads(l) for l in r['stdout'].splitlines() if l.startswith('{')]
                    observed=[o for o in records if o.get('record')=='observation']
                    audit=[o for o in records if o.get('record')=='canonical_final_audit']
                    require(len(audit)==1 and audit[0]['passed'] is True,'canonical output did not pass')
                    expected_count=count+int(mode=='geometry-update')
                    require(len(observed)==expected_count,'trajectory length mismatch')
                    require([(o['iterations'],o['energy_hartree']) for o in observed]==
                        [(o['iterations'],o['energy_hartree']) for o in reference['observations'][:expected_count]],'audit altered trajectory')
                    audits.append(dict(audit[0],prefix=count,evidence=path.name,sha256=digest(path)))
            row={'n':n,'mode':mode,'variants':variants,'audits':audits,
                'cpu':{'median_ms':statistics.median(o['wall_ms'] for o in cpu['observations'][1:]),
                    'max_rss_bytes':cpu['max_rss_bytes'],'cycles':[o['iterations'] for o in cpu['observations']],
                    'evidence':str(cpu_path.relative_to(ROOT)),'sha256':digest(cpu_path)},
                'evidence':{key:digest(RAW/f'{args.label}-{n}-{mode}-{key}.json') for key in cases},'passed':True}
            rows.append(row)
            (HERE/f'{args.label}-summary.json').write_text(json.dumps({'candidate':builds['candidate']['binary_sha256'],
                'baseline':builds['baseline']['binary_sha256'],'rows':rows,'expected_rows':expected_rows,
                'candidate_source_archive_sha256':builds['candidate']['source_archive_sha256'],
                'all_passed':len(rows)==expected_rows},indent=2,allow_nan=False)+'\n')
            print(n,mode,json.dumps(variants), 'audits',len(audits),flush=True)


if __name__=='__main__': main()
