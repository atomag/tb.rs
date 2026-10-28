// Canonical source: crates/tb/shaders/native_f32/wgsl/jacobi_eigensolve_main.wgsl
// One-workgroup cyclic Jacobi diagonalization. Matrix state remains in storage;
// a round-robin schedule gives every invocation disjoint row/column rotations.

struct JacobiParams {
    n: u32,
    rounds: u32,
    pairs_per_round: u32,
    max_sweeps: u32,
    tolerance: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

@group(0) @binding(0) var<uniform> params: JacobiParams;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(3) var<storage, read_write> vectors: array<f32>;
@group(0) @binding(4) var<storage, read_write> sorted_vectors: array<f32>;
@group(0) @binding(5) var<storage, read_write> eigenvalues: array<f32>;
@group(0) @binding(6) var<storage, read> round_pairs: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> vertex_map: array<vec2<u32>>;

var<workgroup> rotation_c: array<f32, 128>;
var<workgroup> rotation_s: array<f32, 128>;
var<workgroup> reduce_offdiag: array<f32, 256>;
var<workgroup> reduce_diagonal: array<f32, 256>;
var<workgroup> eigen_order: array<u32, 256>;
var<workgroup> converged: u32;

fn sync_storage() {
    storageBarrier();
    workgroupBarrier();
}

@compute @workgroup_size(256, 1, 1)
fn jacobi_eigensolve_main(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    let square = params.n * params.n;

    var index = lane;
    loop {
        if index >= square {
            break;
        }
        let row = index / params.n;
        let col = index - row * params.n;
        scratch[index] = 0.5 * (matrix[index] + matrix[col * params.n + row]);
        vectors[index] = select(0.0, 1.0, row == col);
        index = index + 256u;
    }
    sync_storage();
    index = lane;
    loop {
        if index >= square {
            break;
        }
        matrix[index] = scratch[index];
        index = index + 256u;
    }
    sync_storage();

    converged = 0u;
    workgroupBarrier();
    for (var sweep = 0u; sweep < params.max_sweeps; sweep = sweep + 1u) {
        for (var round = 0u; round < params.rounds; round = round + 1u) {
            if lane < params.pairs_per_round {
                let pair = round_pairs[round * params.pairs_per_round + lane];
                var c = 1.0;
                var s = 0.0;
                if pair.x < params.n && pair.y < params.n {
                    let app = matrix[pair.x * params.n + pair.x];
                    let aqq = matrix[pair.y * params.n + pair.y];
                    let apq = matrix[pair.x * params.n + pair.y];
                    if abs(apq) > params.tolerance * (1.0 + max(abs(app), abs(aqq))) {
                        let tau = (aqq - app) / (2.0 * apq);
                        let signed_one = select(-1.0, 1.0, tau >= 0.0);
                        let t = signed_one / (abs(tau) + sqrt(1.0 + tau * tau));
                        c = inverseSqrt(1.0 + t * t);
                        s = t * c;
                    }
                }
                rotation_c[lane] = c;
                rotation_s[lane] = s;
            }
            workgroupBarrier();

            index = lane;
            loop {
                if index >= square {
                    break;
                }
                let row = index / params.n;
                let col = index - row * params.n;
                let mapping = vertex_map[round * params.n + row];
                if mapping.x == 0xffffffffu {
                    scratch[index] = matrix[index];
                } else {
                    let pair_index = mapping.y & 0x7fffffffu;
                    let role = mapping.y >> 31u;
                    let c = rotation_c[pair_index];
                    let s = rotation_s[pair_index];
                    let own = matrix[index];
                    let partner = matrix[mapping.x * params.n + col];
                    scratch[index] = select(
                        fma(s, partner, c * own),
                        fma(-s, partner, c * own),
                        role == 0u,
                    );
                }
                index = index + 256u;
            }
            sync_storage();

            index = lane;
            loop {
                if index >= square {
                    break;
                }
                let row = index / params.n;
                let col = index - row * params.n;
                let mapping = vertex_map[round * params.n + col];
                if mapping.x == 0xffffffffu {
                    matrix[index] = scratch[index];
                } else {
                    let pair_index = mapping.y & 0x7fffffffu;
                    let role = mapping.y >> 31u;
                    let c = rotation_c[pair_index];
                    let s = rotation_s[pair_index];
                    let own = scratch[index];
                    let partner = scratch[row * params.n + mapping.x];
                    matrix[index] = select(
                        fma(s, partner, c * own),
                        fma(-s, partner, c * own),
                        role == 0u,
                    );
                }
                index = index + 256u;
            }
            sync_storage();

            index = lane;
            loop {
                if index >= square {
                    break;
                }
                let row = index / params.n;
                let col = index - row * params.n;
                let mapping = vertex_map[round * params.n + col];
                if mapping.x == 0xffffffffu {
                    scratch[index] = vectors[index];
                } else {
                    let pair_index = mapping.y & 0x7fffffffu;
                    let role = mapping.y >> 31u;
                    let c = rotation_c[pair_index];
                    let s = rotation_s[pair_index];
                    let own = vectors[index];
                    let partner = vectors[row * params.n + mapping.x];
                    scratch[index] = select(
                        fma(s, partner, c * own),
                        fma(-s, partner, c * own),
                        role == 0u,
                    );
                }
                index = index + 256u;
            }
            sync_storage();
            index = lane;
            loop {
                if index >= square {
                    break;
                }
                vectors[index] = scratch[index];
                index = index + 256u;
            }
            sync_storage();
        }

        var lane_offdiag = 0.0;
        var lane_diagonal = 0.0;
        index = lane;
        loop {
            if index >= square {
                break;
            }
            let row = index / params.n;
            let col = index - row * params.n;
            let magnitude = abs(matrix[index]);
            if row == col {
                lane_diagonal = max(lane_diagonal, magnitude);
            } else {
                lane_offdiag = max(lane_offdiag, magnitude);
            }
            index = index + 256u;
        }
        reduce_offdiag[lane] = lane_offdiag;
        reduce_diagonal[lane] = lane_diagonal;
        workgroupBarrier();
        var stride = 128u;
        loop {
            if stride == 0u {
                break;
            }
            if lane < stride {
                reduce_offdiag[lane] = max(reduce_offdiag[lane], reduce_offdiag[lane + stride]);
                reduce_diagonal[lane] = max(reduce_diagonal[lane], reduce_diagonal[lane + stride]);
            }
            workgroupBarrier();
            stride = stride / 2u;
        }
        if lane == 0u {
            converged = select(
                0u,
                1u,
                reduce_offdiag[0] <= params.tolerance * (1.0 + reduce_diagonal[0]),
            );
        }
        workgroupBarrier();
        if workgroupUniformLoad(&converged) != 0u {
            break;
        }
    }

    if lane == 0u {
        for (var i = 0u; i < params.n; i = i + 1u) {
            eigenvalues[i] = matrix[i * params.n + i];
            eigen_order[i] = i;
        }
        for (var i = 0u; i < params.n; i = i + 1u) {
            var best = i;
            for (var j = i + 1u; j < params.n; j = j + 1u) {
                if eigenvalues[j] < eigenvalues[best] {
                    best = j;
                }
            }
            if best != i {
                let value = eigenvalues[i];
                eigenvalues[i] = eigenvalues[best];
                eigenvalues[best] = value;
                let order = eigen_order[i];
                eigen_order[i] = eigen_order[best];
                eigen_order[best] = order;
            }
        }
    }
    sync_storage();
    index = lane;
    loop {
        if index >= square {
            break;
        }
        let row = index / params.n;
        let col = index - row * params.n;
        sorted_vectors[index] = vectors[row * params.n + eigen_order[col]];
        index = index + 256u;
    }
}
