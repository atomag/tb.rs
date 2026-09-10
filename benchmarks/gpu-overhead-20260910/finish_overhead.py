#!/usr/bin/env python3
"""Complete serialized overhead verification; preserve failures and never modify Git."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / 'benchmarks/gpu-native-memory'
CANONICAL = ROOT / 'benchmarks/gpu-canonical-20260910'
BASELINE = 'canonical-final'
FINAL = 'overhead-final'
PARENT = '667d70bc62657a324822aba6bee08b7d4ffc5008'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run(label, command, timeout, test=False):
    path = HERE / (label + '-execution.json')
    if path.exists():
        previous = load(path)
        require(previous['command'] == command and previous.get('passed') is True,
                'Inspect existing incomplete/failed execution before retry: ' + label)
        return previous
    env = {k: v for k, v in os.environ.items() if not k.startswith('TB_')}
    env.update(TB_THREADS='1', RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', CARGO_BUILD_JOBS='2')
    record = dict(command=command, passed=False, started=True)
    save(path, record)
    started = time.monotonic()
    try:
        process = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                 text=True, timeout=timeout)
        record.update(exit_code=process.returncode, stdout=process.stdout,
                      stderr=process.stderr, timed_out=False)
    except subprocess.TimeoutExpired as error:
        text = lambda x: x.decode(errors='replace') if isinstance(x, bytes) else x or ''
        record.update(exit_code=None, stdout=text(error.stdout), stderr=text(error.stderr), timed_out=True)
    selected = sum(int(x) for x in re.findall(r'test result: ok\. (\d+) passed;', record['stdout']))
    record.update(elapsed_s=time.monotonic()-started, selected_passes=selected,
                  passed=record['exit_code'] == 0 and (not test or selected > 0))
    save(path, record)
    print(label, record['passed'], flush=True)
    require(record['passed'], label + ' failed; preserved ' + str(path))
    return record


def validate_ablation(label, policy, candidate, modes=('runtime-fresh', 'device-restart', 'geometry-update')):
    require((HERE / (label+'-summary.json')).is_file(), 'Ablation has no completed summary')
    rows = []
    for n in (792, 1024):
        for mode in modes:
            records, paths, variants = {}, {}, {}
            count = {'runtime-fresh':3, 'device-restart':6, 'geometry-update':7}[mode]
            signature = lambda record: [(o['iterations'],o['energy_hartree']) for o in record['observations']]
            for variant in ('baseline','candidate'):
                cases = []
                for order in ('ab','ba'):
                    path = RAW / f'{label}-{n}-{mode}-{order}-{variant}.json'
                    record = load(path)
                    require(record['policy'] == policy and record['execution_pass'] and record['binary_unchanged'], 'Invalid measurement')
                    require(record['size'] == n and record['mode'] == mode and len(record['observations']) == count, 'Wrong measurement extent')
                    require(digest(ROOT/record['binary']) == record['binary_sha256'], 'Changed measured binary')
                    require(digest(ROOT/record['fixture']) == record['fixture_sha256'], 'Changed measured fixture')
                    if variant == 'candidate':
                        require(record['binary_sha256'] == candidate['binary_sha256'], 'Wrong measured candidate')
                    if policy == 'resident':
                        require(all(all(o['gpu'][k] == 0 for k in ('buffer_allocations','pipeline_compilations','device_requests'))
                                    for o in record['observations'][1:]), 'Warm resource regression')
                    paths[str(path.relative_to(ROOT))] = digest(path)
                    records[(order,variant)] = record
                    cases.append(record)
                require(signature(cases[0]) == signature(cases[1]), 'Reverse-order numerical trajectory changed')
                variants[variant] = dict(median_ms=statistics.median(o['wall_ms'] for c in cases for o in c['observations'][1:]),
                    max_rss_bytes=max(c['max_rss_bytes'] for c in cases),
                    sequence_ms=[sum(o['wall_ms'] for o in c['observations'][1:]) for c in cases],
                    cycles=[o['iterations'] for o in cases[0]['observations']])
            base, final = records[('ab','baseline')], records[('ab','candidate')]
            require(base['fixture_sha256'] == final['fixture_sha256'], 'A/B fixture mismatch')
            error = max(abs(a['energy_hartree']-b['energy_hartree']) for a,b in zip(base['observations'],final['observations']))
            require(error <= 5e-5, 'A/B energy gate failure')
            rows.append(dict(n=n, mode=mode, policy=policy, raw=paths, variants=variants,
                identical_trajectory=signature(base)==signature(final), max_energy_difference=error,
                delta_percent=100*(variants['candidate']['median_ms']/variants['baseline']['median_ms']-1)))
    summary = dict(complete=True, expected_rows=2*len(modes), rows=rows, builds={'candidate':candidate})
    for row in summary['rows']:
        require(row['policy'] == policy, 'Wrong execution policy')
        for name, expected_digest in row['raw'].items():
            path = ROOT / name
            require(digest(path) == expected_digest, 'Changed raw evidence: ' + name)
            record = load(path)
            require(record['execution_pass'] and record['binary_unchanged'], 'Failed measurement')
            require(record['controls'] == candidate['controls'], 'Changed benchmark controls')
            for observation in record['observations']:
                require(observation['converged'] and observation['iterations'] > 0,
                        'Invalid SCF state')
                require(math.isfinite(observation['energy_hartree']) and
                        math.isfinite(observation['wall_ms']) and observation['wall_ms'] > 0,
                        'Nonfinite measurement')
    return summary


def audit_prefixes(gpu, cpu, candidate):
    results = []
    baseline_cpu = {(r['n'], r['mode']): r for r in cpu['rows']}
    for row in gpu['rows']:
        n, mode = row['n'], row['mode']
        gpu_path = RAW / f'overhead-final-gpu-{n}-{mode}-ab-candidate.json'
        cpu_path = RAW / f'overhead-final-cpu-{n}-{mode}-ab-candidate.json'
        reference, cpu_record = load(gpu_path), load(cpu_path)
        require(reference['fixture_sha256'] == cpu_record['fixture_sha256'], 'CPU/GPU fixture mismatch')
        require(len(reference['observations']) == len(cpu_record['observations']), 'CPU/GPU count mismatch')
        error = max(abs(a['energy_hartree']-b['energy_hartree'])
                    for a, b in zip(reference['observations'], cpu_record['observations']))
        require(error <= 5e-5, 'Independent CPU energy failure')
        row['independent_cpu_energy_error'] = error
        if mode not in ('device-restart', 'geometry-update'):
            continue
        for count in range(1, 7):
            path = HERE / f'overhead-final-prefix-{n}-{mode}-{count}.json'
            command = list(reference['command'][2:])
            command[5] = str(count)
            controls = dict(candidate['controls'], TB_DEBUG_CANONICAL_FINAL_STATE='1')
            if path.exists():
                record = load(path)
            else:
                env = {k: v for k, v in os.environ.items() if not k.startswith('TB_')}
                env.update(controls)
                process = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                         text=True, timeout=150)
                record = dict(command=command, controls=controls, exit_code=process.returncode,
                              stdout=process.stdout, stderr=process.stderr,
                              binary_sha256=candidate['binary_sha256'],
                              fixture_sha256=reference['fixture_sha256'])
                save(path, record)
            require(record['exit_code'] == 0 and record['command'] == command and
                    record['controls'] == controls and record['binary_sha256'] == candidate['binary_sha256'] and
                    record['fixture_sha256'] == reference['fixture_sha256'], 'Invalid prefix execution')
            decoded = [json.loads(line) for line in record['stdout'].splitlines() if line.startswith('{')]
            observed = [r for r in decoded if r.get('record') == 'observation']
            audits = [r for r in decoded if r.get('record') == 'canonical_final_audit']
            total = count + int(mode == 'geometry-update')
            signature = lambda items: [(o['iterations'], o['energy_hartree']) for o in items]
            require(len(observed) == total and signature(observed) == signature(reference['observations'][:total]),
                    'Canonical materialization changed the preceding energy trajectory')
            require(len(audits) == 1 and audits[0]['passed'] is True and
                    math.isfinite(audits[0]['raw_residual']) and audits[0]['raw_residual'] <= 2e-5 and
                    audits[0]['repeated_readback_bytes'] == 0, 'Canonical prefix audit failed')
            results.append(dict(n=n, mode=mode, count=count, audit=audits[0],
                                evidence=str(path.relative_to(ROOT)), sha256=digest(path)))
    require(len(results) == 24, 'Incomplete prefix audit')
    save(HERE/'overhead-final-prefixes.json', dict(passed=True, observations=results))
    return results


def main():
    parent = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                            text=True, check=True, timeout=15).stdout.strip()
    require(parent == PARENT, 'Review changed HEAD before continuing')
    require(len(load(HERE/'overhead-a-summary.json')['rows']) == 4, 'GPU tiling ablation incomplete')
    require(len(load(HERE/'overhead-c-summary.json')['rows']) == 4, 'CPU ablation incomplete')
    pending = load(HERE/'continuation-tests1.json')
    require(pending.get('complete') and pending.get('passed') and len(pending['runs']) == 6,
            'Pending shape/factorial and projection tests are incomplete')
    run('completion-algebra', ['cargo','test','--offline','-p','algebra','--lib','--','--test-threads=1'], 90, True)
    run('completion-maintained', [sys.executable,'benchmarks/gxtb-fast-regression.py','--evidence',
                                 str(HERE/'overhead-final-maintained.json')], 130)
    run('completion-tb-docs', ['cargo','test','--offline','-p','tb','--doc','--features','webgpu'], 30, True)
    run('completion-algebra-docs', ['cargo','test','--offline','-p','algebra','--doc'], 30)
    run('completion-stda', ['cargo','test','--offline','-p','stda','--all-features','--','--test-threads=1'], 100, True)
    run('completion-all-targets', ['cargo','check','--offline','-p','tb','-p','algebra','-p','stda','-p','tb-cli',
                                 '--all-features','--all-targets'], 60)
    run('completion-build', [sys.executable,'benchmarks/gpu-native-memory.py','build',FINAL], 180)
    candidate, baseline = load(RAW/(FINAL+'.json')), load(RAW/(BASELINE+'.json'))
    require(candidate['execution_pass'] and candidate['source_unchanged'], 'Final source changed during build')
    for build in (candidate, baseline):
        require(digest(ROOT/build['binary']) == build['binary_sha256'], 'Frozen binary changed')
    run('completion-physical', [sys.executable,str(CANONICAL/'physical.py'),'overhead-final-physical','--build',FINAL], 220)
    physical = load(CANONICAL/'overhead-final-physical-summary.json')
    require(physical['all_passed'] and physical['binary_sha256'] == candidate['binary_sha256'] and
            len(physical['rows']) == 8 and sum(len(r['observations']) for r in physical['rows']) == 40,
            'Independent physical coverage incomplete')
    for policy, label in [('resident','overhead-final-gpu'), ('cpu','overhead-final-cpu')]:
        run('completion-'+policy, [sys.executable,str(HERE/'ablate.py'),label,'--candidate',FINAL,
            '--policy',policy,'--modes','runtime-fresh','device-restart','geometry-update'], 650)
    gpu = validate_ablation('overhead-final-gpu','resident',candidate)
    cpu = validate_ablation('overhead-final-cpu','cpu',candidate)
    prefixes = audit_prefixes(gpu,cpu,candidate)
    run('completion-reuse-ablation', [sys.executable,str(HERE/'ablate.py'),'overhead-b',
        '--baseline','overhead-native','--candidate',FINAL,'--modes','geometry-update'], 180)
    reuse = validate_ablation('overhead-b', 'resident', candidate, modes=('geometry-update',))
    require(reuse['complete'] and len(reuse['rows']) == 2, 'Projection-reuse ablation incomplete')
    require(digest(ROOT/candidate['source_archive']) == candidate['source_archive_sha256'], 'Source archive changed')
    checked = 0
    with zipfile.ZipFile(ROOT/candidate['source_archive']) as archive:
        for entry in archive.infolist():
            name = entry.filename
            if entry.is_dir():
                continue
            if name.startswith(('crates/','app/','.cargo/')) or name in ('Cargo.toml','Cargo.lock','rust-toolchain.toml','build.rs'):
                require((ROOT/name).is_file() and (ROOT/name).read_bytes() == archive.read(name), 'Post-freeze source change: '+name)
                checked += 1
    require(checked > 500, 'Incomplete source coverage')
    rows = []
    for policy, summary in [('GPU',gpu),('CPU',cpu)]:
        for row in summary['rows']:
            b, c = row['variants']['baseline'], row['variants']['candidate']
            rows.append(dict(policy=policy,n=row['n'],mode=row['mode'],baseline_ms=b['median_ms'],
                candidate_ms=c['median_ms'],delta_percent=row['delta_percent'],baseline_rss=b['max_rss_bytes'],
                candidate_rss=c['max_rss_bytes'],cycles=c['cycles'],identical_trajectory=row['identical_trajectory'],
                max_energy_difference=row['max_energy_difference'],sequence_delta_percent=[100*(x/y-1)
                for x,y in zip(c['sequence_ms'],b['sequence_ms'])]))
    speed_targets = all(r['candidate_ms'] < r['baseline_ms'] for r in rows
                        if r['mode'] in ('runtime-fresh','geometry-update'))
    result = dict(numerically_verified=True,latency_targets_passed=speed_targets,parent=PARENT,
                  candidate=candidate,baseline_sha256=baseline['binary_sha256'],benchmarks=rows,
                  physical_observations=40,exact_prefix_audits=24,reuse_ablation=reuse,
                  scope='Measured candidates only; no global optimality or universal GPU-vendor claim.',
                  git_changes_committed=False)
    save(HERE/'OVERHEAD_RESULT.json',result)
    lines = ['# GPU/CPU overhead ablations — verified results','',
        'Baseline commit: `'+PARENT+'`. The baseline already satisfies the canonical-output accuracy gates.',
        '', '## Implemented changes','',
        'GPU compensated products use a 16×16 output tile with 64 threads and four outputs per thread. Per-output accumulation order and rounding boundaries are preserved. The original shader remains a test-only oracle.',
        '', 'The native CPU symmetric matrix-vector kernel combines row dot products and symmetric updates in one traversal, using four independent f64 accumulation lanes and checked fixed-size chunks. Tail, offset, zero-coefficient and unused-triangle behavior are tested.',
        '', 'Later terminal corrections reuse the immediately preceding full projected Fock. The quality check stores its metric defect in dead Jacobi-vector scratch, preserving both the projected Fock and the previous secant tangent. The first correction still computes its full projection. Two unchanged matrix products are omitted from each later correction.',
        '', '## Measurements','',
        '| Backend | AOs | Lifecycle | Baseline ms | Candidate ms | Change |',
        '|---|---:|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['policy']} | {r['n']} | {r['mode']} | {r['baseline_ms']:.3f} | {r['candidate_ms']:.3f} | {r['delta_percent']:+.2f}% |")
    lines += ['', '## Acceptance and scope','',
        'All 40 independent physical observations and 24 exact energy-only trajectory prefix audits passed. The full canonical residual limit remains 2e-5, the large-system CPU energy gate remains 5e-5 Eh, and SCF thresholds, Jacobi sweep budgets and terminal correction caps are unchanged.',
        '', 'Fresh and geometry latency targets passed: '+str(speed_targets)+'. RSS, full sequence timings, cycle counts and rejected/alternative microkernel measurements remain in the evidence; per-call medians alone are insufficient to claim uniform memory or sequence improvement.',
        '', 'The bounded 12-to-16-sweep Jacobi recovery remains an explicit correctness path. The resident execution policy retains its prohibition on silent CPU fallback. Further optimization opportunities include Jacobi scheduling and physical-Fock rebuilds; the investigated ablations do not establish global optimality.',
        '', 'Binary: `'+candidate['binary']+'`, SHA-256 `'+candidate['binary_sha256']+'`.',
        '', 'This harness performs no Git commit, push, source deletion or tolerance change.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    files = {str(p.relative_to(ROOT)):load(p) for p in HERE.glob('*.json')}
    for summary in (gpu,cpu,reuse):
        for row in summary['rows']:
            for name in row['raw']:
                files[name] = load(ROOT/name)
    files[str((CANONICAL/'overhead-final-physical-summary.json').relative_to(ROOT))] = physical
    for row in physical['rows']:
        path = CANONICAL/row['evidence'];files[str(path.relative_to(ROOT))] = load(path)
    (HERE/'overhead-evidence.json.gz').write_bytes(gzip.compress(json.dumps(files,allow_nan=False).encode(),mtime=0))
    print(json.dumps(dict(verified=True,latency_targets_passed=speed_targets,binary_sha256=candidate['binary_sha256'],rows=rows)),flush=True)
    require(speed_targets,'Correctness passed; review latency regressions before accepting the combined optimization')


if __name__ == '__main__':
    main()
