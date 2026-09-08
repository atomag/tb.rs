"""Generate periodic rutile acceptance inputs and capture pinned Fortran references."""
from pathlib import Path
import hashlib, json, math, os, subprocess
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'benchmarks/d3-periodic-wgpu-20260909'
BUILD=ROOT/'target/d3-periodic-wgpu'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mv(a,x): return [sum(a[r][c]*x[c] for c in range(3)) for r in range(3)]
def mm(a,b): return [[sum(a[r][k]*b[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
def main():
 OUT.mkdir(exist_ok=True); (OUT/'inputs').mkdir(exist_ok=True); (OUT/'reference').mkdir(exist_ok=True); BUILD.mkdir(parents=True,exist_ok=True)
 source=ROOT/'tests/parity_systems/TiO2_rutile.poscar'; lines=source.read_text().splitlines()
 conv=1.8897261246257702
 vectors=[[float(x)*conv for x in line.split()] for line in lines[2:5]]
 unit=[[vectors[c][r] for c in range(3)] for r in range(3)]
 frac=[[float(x) for x in line.split()] for line in lines[8:14]]; numbers=[22,22,8,8,8,8]
 cases=[('rutile6',(1,1,1),False,False,(25,50,25)),('perturbed6',(1,1,1),True,False,(25,50,25)),('sheared6',(1,1,1),True,True,(25,50,25)),('rutile12',(1,1,2),False,False,(25,50,25)),('perturbed48',(2,2,2),True,False,(25,50,25)),('perturbed192',(4,4,2),True,False,(25,50,25)),('long6',(1,1,1),True,False,(40,60,40))]
 for name,reps,perturb,shear,cuts in cases:
  lattice=[[unit[r][c]*reps[c] for c in range(3)] for r in range(3)]; atoms=[]
  for x in range(reps[0]):
   for y in range(reps[1]):
    for z in range(reps[2]):
     for num,f in zip(numbers,frac): atoms.append([num,mv(unit,[f[0]+x,f[1]+y,f[2]+z])])
  if perturb:
   for idx,delta in [(1,[0.07,-0.03,0.04]),(2,[-0.04,0.06,0.025]),(len(atoms)-1,[0.015,0.025,-0.05])]:
    atoms[idx][1]=[v+d for v,d in zip(atoms[idx][1],delta)]
  if shear:
   deformation=[[1.02,0.07,0.035],[0.015,0.98,0.055],[0.0,0.025,1.03]]
   lattice=mm(deformation,lattice); atoms=[[z,mv(deformation,p)] for z,p in atoms]
  text=[f'{len(atoms)} 1 1 1',' '.join(map(str,cuts)),'1 0.7875 1 0.4289 4.4407 14']
  text += [' '.join(f'{lattice[r][c]:.17e}' for r in range(3)) for c in range(3)]
  text += [f'{z} '+' '.join(f'{v:.17e}' for v in p) for z,p in atoms]
  (OUT/'inputs'/f'{name}.pbc').write_text('\n'.join(text)+'\n')
 driver=BUILD/'reference'; deps=ROOT/'ref/tblite/build/_deps'
 argv=['gfortran','-O3','-fopenmp',f'-I{deps}/s-dftd3-build/include',f'-I{deps}/mctc-lib-build/include',str(OUT/'reference.f90'),str(deps/'s-dftd3-build/libs-dftd3.a'),str(deps/'mctc-lib-build/libmctc-lib.a'),'-o',str(driver)]
 p=subprocess.run(argv,capture_output=True,text=True,timeout=20); (OUT/'reference-build.txt').write_text(p.stdout+p.stderr); p.check_returncode()
 meta={'source_fixture':str(source.relative_to(ROOT)),'source_sha256':sha(source),'fortran_commit':'3425201769e7c56e98e3831f9bdb7be71cfaec0d','driver_sha256':sha(driver),'driver_source_sha256':sha(OUT/'reference.f90'),'compile_argv':argv,'units':'bohr, Hartree, Hartree/bohr; sigma rows in Hartree','cases':[]}
 env=dict(os.environ,OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OMP_SCHEDULE='static')
 for name,*_ in cases:
  inp=OUT/'inputs'/f'{name}.pbc'
  p=subprocess.run([str(driver),str(inp)],env=env,capture_output=True,text=True,timeout=90)
  (OUT/'reference'/f'{name}.stderr.txt').write_text(p.stderr); p.check_returncode()
  nums=[float(x) for x in p.stdout.split()]; n=int(inp.read_text().split()[0])
  if len(nums)!=1+3*n+9 or not all(math.isfinite(x) for x in nums): raise RuntimeError('invalid reference '+name)
  (OUT/'reference'/f'{name}.txt').write_text(p.stdout)
  meta['cases'].append({'name':name,'n':n,'energy':nums[0],'gradient':nums[1:1+3*n],'sigma':nums[1+3*n:],'input_sha256':sha(inp)})
  (OUT/'reference.json').write_text(json.dumps(meta,indent=2)+'\n')
  print(name,n,'E=',nums[0],'gmax=',max(abs(x) for x in nums[1:1+3*n]),flush=True)
 print('Captured',len(cases),'periodic Fortran references',flush=True)
if __name__=='__main__': main()
