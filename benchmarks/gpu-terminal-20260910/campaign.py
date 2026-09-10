#!/usr/bin/env python3
"""Immutable A/B-B/A acceptance; separate correctness from timing/RSS changes."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
RAW=ROOT/'benchmarks/gpu-native-memory'
RUNNER=ROOT/'benchmarks/gpu-native-memory.py'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--candidate-build',default='terminal-final0')
    parser.add_argument('--sizes',type=int,nargs='+',default=[792,1024])
    parser.add_argument('--modes',nargs='+',default=['runtime-fresh','runtime-restart','device-restart','geometry-update','fresh-session'])
    args=parser.parse_args()
    builds={'baseline':read(RAW/'final.json'),'candidate':read(RAW/(args.candidate_build+'.json'))}
    for build in builds.values():
        assert build['execution_pass'] and digest(ROOT/build['binary'])==build['binary_sha256']
    def case(label,variant,n,mode,repeats,policy='resident'):
        binary=builds[variant]['binary']; path=RAW/(label+'.json')
        if not path.exists():
            subprocess.run([sys.executable,str(RUNNER),'measure',label,'--binary',binary,'--size',str(n),
                '--mode',mode,'--policy',policy,'--repeats',str(repeats)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL,timeout=160)
        r=read(path)
        assert r['execution_pass'] and r['binary_sha256']==builds[variant]['binary_sha256']
        assert (r['size'],r['mode'],r['policy'])==(n,mode,policy)
        assert r['fixture_sha256']==digest(ROOT/r['fixture'])
        assert len(r['observations'])==repeats+int(mode=='geometry-update')
        print(label,r['warm_median_ms'],r['max_rss_bytes'],[o['iterations'] for o in r['observations']],flush=True)
        return r
    rows=[]
    for n in args.sizes:
        cpu={mode:case(f'{args.label}-{n}-cpu-{mode}','candidate',n,mode,3,'cpu')
             for mode in ['runtime-fresh','geometry-update']}
        for mode in args.modes:
            repeats=5 if mode in ('runtime-restart','device-restart') else 3
            pairs={}
            for order,variants in [('ab',['baseline','candidate']),('ba',['candidate','baseline'])]:
                pairs[order]={v:case(f'{args.label}-{n}-{mode}-{order}-{v}',v,n,mode,repeats) for v in variants}
            limit=2e-5 if n<=528 else 5e-5
            reference=cpu['geometry-update' if mode=='geometry-update' else 'runtime-fresh']['observations']
            errors={v:max(abs(o['energy_hartree']-reference[i if mode=='geometry-update' else 0]['energy_hartree'])
                       for pair in pairs.values() for i,o in enumerate(pair[v]['observations'])) for v in builds}
            warm={v:statistics.median(o['wall_ms'] for pair in pairs.values() for o in pair[v]['observations'][1:]) for v in builds}
            identity={v:[(o['iterations'],o['energy_hartree']) for o in pairs['ab'][v]['observations']]
                         ==[(o['iterations'],o['energy_hartree']) for o in pairs['ba'][v]['observations']] for v in builds}
            row=dict(n=n,mode=mode,energy_limit=limit,max_cpu_error=errors,numerical_pass=errors['candidate']<=limit,
                order_identity=identity,warm_ms=warm,delta_percent=100*(warm['candidate']/warm['baseline']-1),
                rss_bytes={v:max(pair[v]['max_rss_bytes'] for pair in pairs.values()) for v in builds},
                cycles={order:{v:[o['iterations'] for o in r['observations']] for v,r in pair.items()} for order,pair in pairs.items()},
                warm_residency_pass=mode=='fresh-session' or all(all(o['gpu'][k]==0 for k in ('buffer_allocations','pipeline_compilations','device_requests'))
                    for pair in pairs.values() for o in pair['candidate']['observations'][1:]),
                evidence={order+'-'+v:digest(RAW/f'{args.label}-{n}-{mode}-{order}-{v}.json') for order in pairs for v in builds})
            rows.append(row)
            (HERE/(args.label+'-summary.json')).write_text(json.dumps(dict(rows=rows,all_numerical_pass=all(r['numerical_pass'] for r in rows)),indent=2)+'\n')
            print('RESULT',json.dumps(row),flush=True)
            assert row['numerical_pass'] and all(identity.values()) and row['warm_residency_pass']


if __name__=='__main__':
    main()
