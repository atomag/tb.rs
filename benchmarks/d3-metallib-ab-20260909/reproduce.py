#!/usr/bin/env python3
"""Rebuild the tested isolated Metal experiment from the archived source and patch.
Run from any directory on the supported macOS checkout. No production file is edited.
The default target must be fresh. --prepare-only verifies the patch without building.
"""
import argparse, hashlib, json, os, pathlib, shutil, subprocess

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(args, repo, **kwargs):
    return subprocess.run(args, cwd=repo, check=True, timeout=90, **kwargs)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target',default='target/d3-metallib-reproduction')
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--benchmark',action='store_true')
    a=ap.parse_args()
    archive=pathlib.Path(__file__).resolve().parent
    repo=archive.parent.parent
    target=(repo/a.target).resolve()
    rel=target.relative_to(repo)
    if not rel.parts or rel.parts[0]!='target':
        raise ValueError('Experiment must remain under the checkout target/ directory')
    if target.exists():
        raise FileExistsError(f'{target} already exists; choose a fresh --target')
    proof=json.loads((archive/'provenance.json').read_text())
    for name,digest in proof['baseline_d3_hashes'].items():
        if sha(repo/name)!=digest:
            raise ValueError(f'D3 source differs from tested revision: {name}')
    target.mkdir(parents=True)
    shutil.copytree(archive/'probe/src',target/'src')
    shutil.copyfile(archive/'probe/Cargo.lock',target/'Cargo.lock')
    manifest=(archive/'probe/Cargo.toml').read_text().replace('../../crates/mctc',str(repo/'crates/mctc'))
    (target/'Cargo.toml').write_text(manifest)
    shutil.copytree(repo/'crates/dftd3',target/'dftd3')
    shutil.copytree(repo/'vendor/wgpu-hal-30.0.1',target/'wgpu-hal')
    patch=['git','apply','--directory',str(rel/'wgpu-hal'),str(archive/'wgpu-hal.patch')]
    run(patch[:2]+['--check']+patch[2:],repo)
    run(patch,repo)
    for name in ['src/metal/device.rs','src/metal/mod.rs']:
        expected=proof['identity']['target/d3-metallib-ab/wgpu-hal/'+name]
        if sha(target/'wgpu-hal'/name)!=expected:
            raise ValueError('Reconstructed HAL differs from measured HAL')
    print('PATCH_AND_SOURCE_VERIFIED',target,flush=True)
    if a.prepare_only:
        return
    run(['cargo','build','--release','--offline','--manifest-path',str(target/'Cargo.toml'),'--bin','d3-metallib-ab'],repo)
    exe=target/'target/release/d3-metallib-ab'
    inp='benchmarks/d3-periodic-wgpu-20260909/inputs/perturbed192.pbc'
    assets=target/'assets';assets.mkdir()
    clean=os.environ.copy()
    for name in ['D3_EXPORT_METAL','D3_OFFLINE_METAL','D3_LOAD_ARCHIVE','D3_BUILD_ARCHIVE']:
        clean.pop(name,None)
    def probe(name,env):
        p=run([str(exe),inp,'cso','8','3'],repo,env=env,capture_output=True,text=True)
        (target/(name+'.json')).write_text(p.stdout)
        (target/(name+'.log')).write_text(p.stderr)
    probe('export',dict(clean,D3_EXPORT_METAL=str(assets)))
    for mode,flags in [('o2',['-O2']),('o3',['-O3']),('safe',['-O3','-fmetal-math-mode=safe','-fmetal-math-fp32-functions=precise']),('size',['-Os'])]:
        dest=target/mode;dest.mkdir()
        for src in sorted(assets.glob('*.metal')):
            air=dest/(src.stem+'.air');lib=dest/(src.stem+'.metallib')
            run(['xcrun','-sdk','macosx','metal','-std=metal4.0','-fpreserve-invariance',*flags,'-c',str(src),'-o',str(air)],repo)
            run(['xcrun','-sdk','macosx','metallib',str(air),'-o',str(lib)],repo)
            shutil.copyfile(src.with_suffix('.meta'),dest/(src.stem+'.meta'))
    ar=target/'archive-o2';ar.mkdir()
    probe('archive-build',dict(clean,D3_OFFLINE_METAL=str(target/'o2'),D3_BUILD_ARCHIVE=str(ar)))
    probe('archive-hit',dict(clean,D3_OFFLINE_METAL=str(target/'o2'),D3_LOAD_ARCHIVE=str(ar)))
    print('COMPILED_AND_NUMERICALLY_VERIFIED',target,flush=True)
    if a.benchmark:
        runner=(archive/'run_campaign.py').read_text().replace("ROOT=pathlib.Path('target/d3-metallib-ab')",'ROOT=pathlib.Path('+repr(str(target))+')')
        script=target/'run_campaign.py';script.write_text(runner)
        subprocess.run(['python3',str(script)],cwd=repo,env=clean,check=True,timeout=600)

if __name__=='__main__':
    main()
