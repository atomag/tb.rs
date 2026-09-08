#!/usr/bin/env python3
"""Validate and archive the completed Rust-only D3 delivery measurements."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'target/d3-rust-fortran-bench'
OUT = ROOT / 'benchmarks/d3-rust-delivery-20260909'
FILES = ['rust-only-v3-caffeine-energy.json', 'rust-only-v3-tio2-energy.json',
         'rust-only-v3b-caffeine-gradient.json', 'rust-only-v3-tio2-gradient.json']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    data = [json.loads((BASE / name).read_text()) for name in FILES]
    reference = data[0]
    for result in data:
        assert result['metadata']['provenance_unchanged']
        assert len(result['cases']) == 4
        assert result['binary_sha256'] == reference['binary_sha256']
        assert result['metadata']['source_sha256'] == reference['metadata']['source_sha256']
    for path, digest in reference['binary_sha256'].items():
        assert sha(Path(path)) == digest, path
    for path, digest in reference['metadata']['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    assert sha(ROOT / 'Cargo.lock') == reference['metadata']['cargo_lock_sha256']
    assert sha(ROOT / 'crates/dftd3/Cargo.toml') == reference['metadata']['manifest_sha256']
    assert sha(ROOT / 'crates/tb/examples/d3_file_benchmark.rs') == reference['metadata']['driver_sha256']
    rows = []
    inputs = {}
    max_errors = dict(energy=0.0, gradient_l2_sq=0.0, sigma_l2_sq=0.0)
    for result in data:
        for case in result['cases']:
            path = ROOT / case['input']
            assert sha(path) == case['sha256']
            inputs[case['input']] = case['sha256']
            records = {(r['version'], r['threads']): r for r in case['summary']}
            old = records['before', 1]['median_ms']
            new = {n: records['after', n]['median_ms'] for n in [1, 2, 4, 8]}
            row = dict(family=result['family'], atoms=records['before', 1]['atoms'],
                       mode=result['mode'], original_1_ms=old,
                       **{f'optimized_{n}_ms': new[n] for n in [1,2,4,8]},
                       serial_speedup=old/new[1], parallel_1_to_8=new[1]/new[8],
                       total_speedup_8=old/new[8], saved_ms=old-new[8],
                       reduction_percent=100*(1-new[8]/old),
                       original_peak_rss_bytes=records['before',1]['max_rss_bytes'],
                       optimized_peak_rss_bytes=records['after',8]['max_rss_bytes'],
                       original_cycles_per_eval=records['before',1]['process_cycles_per_evaluation'],
                       optimized_cycles_per_eval=records['after',8]['process_cycles_per_evaluation'])
            rows.append(row)
            old_result = case['pilot'][0]
            for run in case['runs']:
                for key in max_errors:
                    max_errors[key] = max(max_errors[key], abs(run[key]-old_result[key]))
    metadata = dict(binary_sha256=reference['binary_sha256'],
                    source_sha256=reference['metadata']['source_sha256'],
                    hardware=reference['metadata']['hardware'], rustc=reference['metadata']['rustc'],
                    inputs=inputs, max_result_checksum_errors=max_errors,
                    campaigns=[dict(file=name, metadata=d['metadata']) for name,d in zip(FILES,data)],
                    rows=rows)
    OUT.mkdir(exist_ok=True)
    (OUT/'inputs').mkdir(exist_ok=True)
    for name,digest in inputs.items():
        destination=OUT/'inputs'/Path(name).name
        content=(ROOT/name).read_bytes()
        assert hashlib.sha256(content).hexdigest()==digest
        destination.write_bytes(content)
    (OUT/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    (OUT/'summary.csv').write_text(buffer.getvalue())
    (OUT/'raw-results.json.gz').write_bytes(gzip.compress(json.dumps(data).encode(),mtime=0))
    print('ARCHIVED',OUT.relative_to(ROOT))
    print('BINARY_HASHES',json.dumps(reference['binary_sha256']))
    print('HARDWARE',json.dumps(reference['metadata']['hardware']))
    print('MAX_CHECKSUM_ERRORS',json.dumps(max_errors))
    print('family,atoms,mode,old1,new1,new2,new4,new8,serial_gain,parallel_gain,total_gain,rss_old_MiB,rss_new_MiB')
    for r in rows:
        print(','.join([r['family'],str(r['atoms']),r['mode']]+[f'{r[k]:.6f}' for k in
                       ['original_1_ms','optimized_1_ms','optimized_2_ms','optimized_4_ms','optimized_8_ms',
                        'serial_speedup','parallel_1_to_8','total_speedup_8']]+
                       [f'{r[k]/1048576:.3f}' for k in ['original_peak_rss_bytes','optimized_peak_rss_bytes']]))

if __name__=='__main__': main()
