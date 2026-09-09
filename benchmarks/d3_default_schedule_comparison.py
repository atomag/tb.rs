"""Paired GPU/Fortran-8 timing with GNU libgomp's default dynamic,1 schedule.
Uses the exact same binaries and inputs as the completed static scheduling sweep.
One completed evaluation per timed sample, three samples, four reversed rounds.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, io, json, math, os, re, runpy, signal, statistics, subprocess, time
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'benchmarks/d3-gpu-fortran-performance-20260909'
REF=ROOT/'benchmarks/d3-periodic-wgpu-20260909'
LIB=runpy.run_path(str(ROOT/'benchmarks/d3_gpu_fortran_performance.py'),run_name='benchmark_support')

def main():
 data=json.loads((BASE/'results.json').read_text())
 if not data['metadata']['provenance_unchanged']: raise RuntimeError('Static sweep is incomplete')
 hashes=dict(data['metadata']['hashes'])
 hashes[str(Path(__file__).resolve().relative_to(ROOT))]=LIB['sha'](Path(__file__).resolve())
 def validate():
  if any(LIB['sha'](ROOT/p)!=h for p,h in hashes.items()): raise RuntimeError('Source or binary changed')
 validate()
 out=BASE/'default-schedule';out.mkdir(exist_ok=True)
 if (out/'results.json').exists(): raise FileExistsError('Preserve the completed comparison')
 references={r['name']:r for r in json.loads((REF/'reference.json').read_text())['cases']}
 metadata=dict(started_utc=datetime.now(timezone.utc).isoformat(),load_start=os.getloadavg(),hashes=hashes,
               schedule='dynamic,1',fortran_threads=8,rounds=4,samples=3,iterations=1,warmups=3,
               note='All regions compute energy, gradients and virial. GPU completion and host readback have distinct boundaries.')
 runs=[]
 for rnd in range(4):
  cases=list(LIB['CASES'])
  versions=[('fortran','evaluate'),('gpu','resident'),('gpu','host')]
  if rnd%2: cases.reverse();versions.reverse()
  for case in cases:
   for backend,mode in versions:
    exe=LIB['FORTRAN'] if backend=='fortran' else LIB['GPU']
    inp=REF/'inputs'/f'{case}.pbc';argv=['/usr/bin/time','-l',str(exe),str(inp),mode,'1','3']
    env=dict(os.environ,OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OMP_SCHEDULE='dynamic,1',OMP_PROC_BIND='FALSE',
             DFTD3_NUM_THREADS='1',RAYON_NUM_THREADS='1',TB_THREADS='1')
    start=time.perf_counter()
    with subprocess.Popen(argv,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True) as child:
     try: stdout,stderr=child.communicate(timeout=20)
     except subprocess.TimeoutExpired:
      os.killpg(child.pid,signal.SIGKILL);child.communicate();raise RuntimeError('Benchmark budget exceeded') from None
     if child.returncode: raise RuntimeError(f'Benchmark failed: {stdout}\n{stderr}')
    info={};timings=[];values=None;counters={}
    for line in stdout.splitlines():
     key,_,value=line.partition(' ')
     if key=='RESULT': values=list(map(float,value.split()))
     elif key=='SAMPLE_MS': timings.append(float(value))
     elif key=='ADAPTER': info[key]=value
     elif key in ['ATOMS','THREADS','OWNED_BYTES','CONTEXT_MS','INIT_MS','FIRST_MS','FIRST_READBACK_MS']:info[key]=float(value)
    for line in stderr.splitlines():
     match=re.match(r'\s*(\d+)\s+(maximum resident set size|peak memory footprint|instructions retired|cycles elapsed)\s*$',line)
     if match:counters[match[2]]=int(match[1])
     match=re.match(r'\s*([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys',line)
     if match:counters.update(zip(['wall_s','user_s','system_s'],map(float,match.groups())))
    ref=references[case];n=ref['n'];expected=[ref['energy'],*ref['gradient'],*ref['sigma']]
    if values is None or len(values)!=len(expected) or not all(math.isfinite(x) for x in values):raise RuntimeError('Invalid result')
    if len(timings)!=3 or min(timings)<=0 or not all(math.isfinite(x) for x in timings):raise RuntimeError('Invalid timer')
    if backend=='fortran' and info['THREADS']!=8:raise RuntimeError('Wrong OpenMP team')
    if 'maximum resident set size' not in counters or 'peak memory footprint' not in counters:raise RuntimeError('Missing memory counters')
    errors={}
    for quantity,a,b in [('energy',0,1),('gradient',1,1+3*n),('virial',1+3*n,10+3*n)]:
     m=LIB['metrics'](values[a:b],expected[a:b]);limit=1e-8 if backend=='fortran' else 1e-3
     if max(m['relative_l2'],m['relative_linf'])>=limit:raise RuntimeError(f'{case} {backend} {quantity}: {m}')
     errors[quantity]=m
    runs.append(dict(round=rnd,case=case,backend=backend,mode=mode,median_ms=statistics.median(timings),samples_ms=timings,
                     values=values,errors=errors,counters=counters,info=info,process_wall_s=time.perf_counter()-start,
                     argv=argv,stdout=stdout,stderr=stderr))
   print('DEFAULT_ROUND',rnd,case,[(r['backend'],r['mode'],round(r['median_ms'],4)) for r in runs[-3:]],flush=True)
   (out/'partial.json').write_text(json.dumps(dict(metadata=metadata,runs=runs),indent=2)+'\n')
 validate();metadata.update(provenance_unchanged=True,finished_utc=datetime.now(timezone.utc).isoformat(),load_end=os.getloadavg())
 summary=[]
 for case in LIB['CASES']:
  row=dict(case=case,atoms=references[case]['n'])
  for backend,mode,label in [('fortran','evaluate','fortran8'),('gpu','resident','gpu_resident'),('gpu','host','gpu_host')]:
   records=[r for r in runs if r['case']==case and r['backend']==backend and r['mode']==mode]
   row[label+'_ms']=statistics.median(r['median_ms'] for r in records)
   row[label+'_min_ms']=min(r['median_ms'] for r in records);row[label+'_max_ms']=max(r['median_ms'] for r in records)
   for counter,key in [('maximum resident set size','rss_mib'),('peak memory footprint','footprint_mib')]:
    row[label+'_'+key]=statistics.median(r['counters'][counter] for r in records)/1048576
   row[label+'_setup_ms']=statistics.median(r['info'].get('CONTEXT_MS',0)+r['info']['INIT_MS'] for r in records)
   for quantity in ['energy','gradient','virial']:row[label+'_'+quantity+'_rel']=max(r['errors'][quantity]['relative_l2'] for r in records)
  row['gpu_buffer_mib']=next(r['info']['OWNED_BYTES']/1048576 for r in runs if r['case']==case and r['backend']=='gpu')
  row['resident_speedup']=row['fortran8_ms']/row['gpu_resident_ms'];row['host_speedup']=row['fortran8_ms']/row['gpu_host_ms']
  summary.append(row)
 (out/'results.json').write_text(json.dumps(dict(metadata=metadata,summary=summary,runs=runs),indent=2)+'\n')
 buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(summary[0]),lineterminator='\n');writer.writeheader();writer.writerows(summary)
 (out/'summary.csv').write_text(buf.getvalue())
 for row in summary:print('DEFAULT_RESULT',json.dumps(row),flush=True)
 print('PROVENANCE_UNCHANGED',out.relative_to(ROOT),flush=True)
if __name__=='__main__':main()
