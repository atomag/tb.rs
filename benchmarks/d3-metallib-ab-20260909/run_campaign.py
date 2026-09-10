import os, sys, subprocess, pathlib, hashlib, json, statistics, re, datetime
ROOT=pathlib.Path('target/d3-metallib-ab')
EXE=ROOT/'target/release/d3-metallib-ab'
OUT=ROOT/'campaign'
OUT.mkdir(exist_ok=False)
CASES=[('caffeine24','bench_data/caffeine.xyz',64),('caffeine288','bench_data/caffeine12_dense.xyz',64),('tio2_6','benchmarks/d3-periodic-wgpu-20260909/inputs/perturbed6.pbc',32),('tio2_192','benchmarks/d3-periodic-wgpu-20260909/inputs/perturbed192.pbc',16)]
MODES=['wgsl','o2','o3','safe','archive']
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
watched=[EXE,ROOT/'src/main.rs',ROOT/'wgpu-hal/src/metal/device.rs',ROOT/'wgpu-hal/src/metal/mod.rs',ROOT/'Cargo.lock']
watched += list((ROOT/'assets').glob('*'))
for mode in ['o2','o3','safe','archive-o2']:watched += [p for p in (ROOT/mode).glob('*') if p.suffix in ['.metallib','.meta','.metalar']]
watched += [pathlib.Path(p) for _,p,_ in CASES]
identity={str(p):sha(p) for p in watched}
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
records=[]
for rnd in range(4):
 cases=CASES if rnd%2==0 else CASES[::-1]
 for name,inp,it in cases:
  for scheme in (['cso','z'] if rnd%2==0 else ['z','cso']):
   modes=MODES if rnd%2==0 else MODES[::-1]
   for mode in modes:
    env=os.environ.copy()
    for k in ['D3_OFFLINE_METAL','D3_EXPORT_METAL','D3_BUILD_ARCHIVE','D3_LOAD_ARCHIVE']:env.pop(k,None)
    if mode!='wgsl':env['D3_OFFLINE_METAL']=str((ROOT/('o2' if mode=='archive' else mode)).resolve())
    if mode=='archive':env['D3_LOAD_ARCHIVE']=str((ROOT/'archive-o2').resolve())
    cmd=['/usr/bin/time','-l',str(EXE),inp,scheme,str(it),'5']
    p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=25)
    stem=f'{rnd}-{name}-{scheme}-{mode}'
    (OUT/(stem+'.stderr')).write_text(p.stderr)
    (OUT/(stem+'.json')).write_text(p.stdout)
    if p.returncode:print('FAILED',stem,p.returncode,p.stderr[-2000:],flush=True);sys.exit(p.returncode)
    j=json.loads(p.stdout)
    expected=12 if name.startswith('tio2') else 5
    loads=re.findall(r'^D3_OFFLINE_LOAD (\S+)',p.stderr,re.M)
    assert len(loads)==(0 if mode=='wgsl' else expected),(stem,loads)
    shader=[(k,float(t)) for k,t in re.findall(r'^D3_SHADER_MS (\S+) ([0-9.]+)',p.stderr,re.M)]
    pso=[(k,float(t),a) for k,t,a in re.findall(r'^D3_PSO_MS (\S+) ([0-9.]+) archive=(true|false)',p.stderr,re.M)]
    assert len(shader)==expected and len(pso)==expected,(stem,shader,pso)
    if mode=='archive':assert all(a=='true' for _,_,a in pso)
    def counter(s):
     m=re.search(r'^\s*(\d+)\s+'+s+r'\s*$',p.stderr,re.M);return int(m.group(1)) if m else None
    record=dict(round=rnd,case=name,scheme=scheme,mode=mode,load_average=os.getloadavg(),wall_ms=statistics.median(j['wall_ms']),gpu_ms=statistics.median(j['gpu_ms']),shader_ms=sum(t for _,t in shader),pso_ms=sum(t for _,t,_ in pso),context_ms=j['context_ms'],model_ms=j['model_ms'],first_ms=j['first_ms'],rss_bytes=counter('maximum resident set size'),footprint_bytes=counter('peak memory footprint'),details=j,stderr=p.stderr)
    records.append(record)
    (OUT/'partial.json').write_text(json.dumps(records))
   rs=records[-5:]
   print(rnd,name,scheme, ' '.join(f'{x["mode"]}:{x["gpu_ms"]:.4f}' for x in rs),flush=True)
assert identity=={str(p):sha(p) for p in watched},'source/binary/input drift'
summary=[]
for name,_,_ in CASES:
 for scheme in ['cso','z']:
  for mode in MODES:
   rs=[r for r in records if (r['case'],r['scheme'],r['mode'])==(name,scheme,mode)]
   s=dict(case=name,scheme=scheme,mode=mode)
   for k in ['wall_ms','gpu_ms','shader_ms','pso_ms','context_ms','model_ms','first_ms','rss_bytes','footprint_bytes']:
    vals=[r[k] for r in rs if r[k] is not None];s[k]=statistics.median(vals) if vals else None
   s['gpu_round_range_ms']=[min(r['gpu_ms'] for r in rs),max(r['gpu_ms'] for r in rs)]
   summary.append(s)
result=dict(complete=True,started_utc=start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),identity=identity,records=records,summary=summary,rounds=4)
(OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print('COMPLETE',len(records),flush=True)
print(json.dumps(summary,indent=2),flush=True)
