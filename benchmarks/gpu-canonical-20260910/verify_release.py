#!/usr/bin/env python3
"""Audit completed evidence; never run benchmarks or modify Git state."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / 'benchmarks/gpu-native-memory'


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', default='canonical-final')
    parser.add_argument('--physical', default='final-physical')
    parser.add_argument('--campaign', default='final-campaign')
    args = parser.parse_args()
    evidence = {}
    packed_path = HERE / 'final-evidence.json.gz'
    packed = json.loads(gzip.decompress(packed_path.read_bytes()))

    def record(path):
        key = str(path.relative_to(ROOT))
        data = load(path) if path.is_file() else packed.get(key)
        require(data is not None, 'missing evidence: ' + key)
        evidence[key] = data
        return data

    build = record(RAW / (args.build + '.json'))
    baseline = record(RAW / 'terminal-final2.json')
    for item in (build, baseline):
        require(item['execution_pass'] is True and item['source_unchanged'] is True, 'invalid build')
        require(digest(ROOT / item['binary']) == item['binary_sha256'], 'binary hash mismatch')
    require(digest(ROOT / build['source_archive']) == build['source_archive_sha256'], 'source archive hash mismatch')
    runtime = {}
    with zipfile.ZipFile(ROOT / build['source_archive']) as archive:
        for entry in archive.infolist():
            name = entry.filename
            if entry.is_dir():
                continue
            if name.startswith(('crates/', 'app/', '.cargo/')) or name in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'build.rs'):
                path = ROOT / name
                require(path.is_file() and path.read_bytes() == archive.read(name), 'post-freeze source change: ' + name)
                runtime[name] = digest(path)
    require(len(runtime) > 500, 'empty source coverage')

    regression = record(HERE / 'final-maintained.json')
    require(regression['passed'] is True and regression['listed_tests'] >= 1288, 'maintained regression incomplete')
    passed = sum(regression[key]['ok'] for key in ('serial_event_counts', 'cpu_event_counts'))
    ignored = sum(regression[key]['ignored'] for key in ('serial_event_counts', 'cpu_event_counts'))
    require(passed + ignored == regression['listed_tests'], 'regression count mismatch')
    require(all(regression[key]['failed'] == 0 for key in ('serial_event_counts', 'cpu_event_counts')), 'regression failures')
    targeted = record(HERE / 'final-targeted0.json')['runs']
    require(len(targeted) == 3 and all(r['passed'] and r['exit_code'] == 0 for r in targeted), 'targeted tests failed')
    consumers = record(HERE / 'final-consumers.json')['runs']
    require({r['name'] for r in consumers} == {'tb-doctests', 'stda-all-features', 'all-target-check'}, 'consumer coverage mismatch')
    for item in consumers:
        require(item['exit_code'] == 0, 'consumer failed: ' + item['name'])
        if item['name'] != 'all-target-check':
            counts = [int(x) for x in re.findall(r'test result: ok\. (\d+) passed;', item['stdout'])]
            require(sum(counts) >= (5 if item['name'] == 'tb-doctests' else 123), 'empty consumer test selection')

    physical = record(HERE / (args.physical + '-summary.json'))
    require(physical['all_passed'] is True and physical['binary_sha256'] == build['binary_sha256'], 'physical build mismatch')
    require(physical['source_archive_sha256'] == build['source_archive_sha256'], 'physical archive mismatch')
    expected_modes = {'runtime-fresh': 2, 'runtime-restart': 5, 'device-restart': 6, 'geometry-update': 7}
    require({(r['n'], r['mode']) for r in physical['rows']} == {(n, m) for n in (792, 1024) for m in expected_modes}, 'physical coverage mismatch')
    observations = []
    for row in physical['rows']:
        path = HERE / row['evidence']
        require(digest(path) == row['sha256'], 'physical evidence changed')
        raw = record(path)
        require(raw['exit_code'] == 0 and raw['binary_sha256'] == build['binary_sha256'], 'physical execution failed')
        require(row['passed'] and len(row['observations']) == expected_modes[row['mode']], 'physical count mismatch')
        for item in row['observations']:
            m, c = item['metrics'], item['certificate']
            require(all(item['gates'].values()), 'physical gate failure')
            require(all(math.isfinite(v) for data in (m, c, item['stationarity']) for v in data.values()), 'nonfinite physical evidence')
            require(0 <= m['residual_full'] <= 2e-5 and 0 <= c['canonical_residual'] <= 2e-5, 'canonical residual failure')
            require(abs(m['residual_full'] - c['canonical_residual']) <= 1e-6, 'residual oracle disagreement')
            require(m['metric_full'] <= 2e-6 and m['projector_max'] <= 2e-6, 'metric/projector failure')
            require(abs(m['electrons'] - m['expected']) <= 5e-5, 'particle-count failure')
            require(abs(m['cpu_total'] - m['device_total']) <= 2e-5, 'fixed-density energy failure')
            require(c['failed'] == 0 and 0 <= c['corrections'] <= 4, 'terminal control failure')
            observations.append((row['n'], item))
    require(len(observations) == 40, 'physical observation count mismatch')

    campaign = record(HERE / (args.campaign + '-summary.json'))
    expected = {(n, m) for n in (792, 1024) for m in ('runtime-fresh', 'device-restart', 'geometry-update')}
    require(campaign['all_passed'] is True and campaign['expected_rows'] == 6, 'partial performance campaign')
    require({(r['n'], r['mode']) for r in campaign['rows']} == expected, 'performance coverage mismatch')
    require(campaign['candidate'] == build['binary_sha256'] and campaign['baseline'] == baseline['binary_sha256'], 'performance binary mismatch')
    rows, audit_count, warm_count, timed_count = [], 0, 0, 0
    for row in campaign['rows']:
        n, mode = row['n'], row['mode']
        count = {'runtime-fresh': 3, 'device-restart': 6, 'geometry-update': 7}[mode]
        cpu_path = ROOT / row['cpu']['evidence']
        require(digest(cpu_path) == row['cpu']['sha256'], 'CPU evidence changed')
        cpu = record(cpu_path)
        require(cpu['execution_pass'] and cpu['binary_sha256'] == build['binary_sha256'] and len(cpu['observations']) == count, 'CPU reference failed')
        signature = lambda r: [(o['iterations'], o['energy_hartree']) for o in r['observations']]
        variants = {}
        candidate_reference = None
        for variant, expected_build in (('baseline', baseline), ('candidate', build)):
            cases = []
            for order in ('ab', 'ba'):
                key = order + '-' + variant
                path = RAW / f'{args.campaign}-{n}-{mode}-{key}.json'
                require(digest(path) == row['evidence'][key], 'timing evidence changed')
                r = record(path)
                require(r['execution_pass'] and r['binary_unchanged'] and r['binary_sha256'] == expected_build['binary_sha256'], 'timing build failed')
                require(r['fixture_sha256'] == digest(ROOT / r['fixture']) == cpu['fixture_sha256'], 'timing fixture changed')
                require(len(r['observations']) == count, 'timing count mismatch')
                timed_count += count
                for i, o in enumerate(r['observations']):
                    require(o['converged'] and o['iterations'] > 0 and math.isfinite(o['wall_ms']) and o['wall_ms'] > 0, 'invalid timed state')
                    require(math.isfinite(o['energy_hartree']) and abs(o['energy_hartree']-cpu['observations'][i]['energy_hartree']) <= 5e-5, 'CPU energy gate failed')
                    if i > 0:
                        require(all(o['gpu'][k] == 0 for k in ('buffer_allocations', 'pipeline_compilations', 'device_requests')), 'warm resource regression')
                        if variant == 'candidate':
                            warm_count += 1
                cases.append(r)
            require(signature(cases[0]) == signature(cases[1]), 'reverse-order numerical mismatch')
            median = statistics.median(o['wall_ms'] for r in cases for o in r['observations'][1:])
            require(close(median, row['variants'][variant]['median_ms']), 'incorrect median')
            variants[variant] = dict(median_ms=median, max_rss_bytes=max(r['max_rss_bytes'] for r in cases),
                sequence_ms=[sum(o['wall_ms'] for o in r['observations'][1:]) for r in cases], cycles=[o['iterations'] for o in cases[0]['observations']])
            if variant == 'candidate':
                candidate_reference = cases[0]
        require(len(row['audits']) == (0 if mode == 'runtime-fresh' else 6), 'incomplete exact-trajectory audits')
        for item in row['audits']:
            path = HERE / item['evidence']
            require(digest(path) == item['sha256'], 'prefix evidence changed')
            r = record(path)
            require(r['exit_code'] == 0 and r['binary_sha256'] == build['binary_sha256'], 'prefix execution failed')
            records = [json.loads(line) for line in r['stdout'].splitlines() if line.startswith('{')]
            actual = [o for o in records if o.get('record') == 'observation']
            outputs = [o for o in records if o.get('record') == 'canonical_final_audit']
            expected_count = item['prefix'] + int(mode == 'geometry-update')
            require(len(actual) == expected_count and signature({'observations': actual}) == signature(candidate_reference)[:expected_count], 'prefix changed trajectory')
            require(len(outputs) == 1 and outputs[0]['passed'] and outputs[0]['raw_residual'] <= 2e-5, 'prefix canonical failure')
            require(outputs[0]['repeated_readback_bytes'] == 0, 'repeated state readback')
            audit_count += 1
        a, b = variants['baseline'], variants['candidate']
        rows.append(dict(n=n, mode=mode, **variants, cpu=row['cpu'],
            delta_percent=100*(b['median_ms']/a['median_ms']-1),
            sequence_delta_percent=[100*(x/y-1) for x,y in zip(b['sequence_ms'],a['sequence_ms'])]))
    require(audit_count == 24 and warm_count == 52 and timed_count == 128, 'campaign coverage totals mismatch')
    summary = dict(verified=True, correctness_accepted=True, performance_measured=True,
        universal_speedup=all(r['delta_percent'] <= 0 for r in rows),
        build=build, baseline_sha256=baseline['binary_sha256'], runtime_files=runtime,
        tests_passed=passed, tests_ignored=ignored, physical_observations=40,
        residual_by_ao={str(n):max(o['metrics']['residual_full'] for nn,o in observations if nn==n) for n in (792,1024)},
        exact_trajectory_audits=audit_count, candidate_warm_observations=warm_count,
        gpu_timing_observations=timed_count, benchmark_rows=rows,
        limitations=['Performance overhead is retained explicitly; the historical baseline fails the stronger canonical gate.',
                      'Native CPU and this Apple GPU are validated; optional OpenBLAS linking and cross-vendor GPU portability are outside this acceptance.'])
    (HERE/'FINAL_AUDIT.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    evidence['FINAL_AUDIT.json'] = summary
    for path in HERE.glob('*.json'):
        evidence.setdefault(str(path.relative_to(ROOT)), load(path))
    bundle = gzip.compress(json.dumps(evidence,allow_nan=False).encode(),mtime=0)
    require(len(bundle) < 15*1024*1024, 'evidence bundle exceeds review size')
    (HERE/'final-evidence.json.gz').write_bytes(bundle)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('runtime_files','build')},indent=2))
    print('EVIDENCE_SHA256',digest(HERE/'final-evidence.json.gz'))


if __name__ == '__main__':
    main()
