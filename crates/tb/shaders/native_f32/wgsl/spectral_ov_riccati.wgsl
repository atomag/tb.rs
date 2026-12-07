// Occupied-subspace (OV) update of the warm SCF basis.
// With the previous S-orthonormal basis B (occupied columns first) and
// M = B^T F B = [[A, Bt^T], [Bt, V]], the occupied subspace of F is spanned by
// B_o + B_v X, where the virtual-by-occupied X solves the Riccati equation
// R(X) = Bt + V X - X (A + Bt^T X) = 0. Diagonally preconditioned sweeps
// X <- X - R(X) / D, D_ai = V_aa - A_ii, stop once max|R| is a fraction of the
// SCF DIIS residual (the adaptive block-Jacobi criterion). The accepted basis
// B + B W (W in ov_update.rs) is built by the generic GEMM below.
// CPU counterpart: crates/algebra/src/lapack/occupied_update.rs.
//
// Gate records (three u32 each) are listed in ov_update.rs. Init arms the
// Riccati records, control clears the sweep records, decide arms either the
// full-solve records or the rotation records, and disarm clears all of them.
// status: [engaged, evaluations, converged, final candidate, tolerance,
// max|R|, sum X^2, gap, accepted, active, first max|R|, max|X|, DIIS rmsd].
struct Params {
    n: u32, occupied: u32, virtuals: u32, max_evals: u32,
    adaptive_scale: f32, engage: f32, density_threshold: f32, energy_rise: f32,
    min_gap: f32, max_rotation: f32, energy_settle: f32, partial_count: u32,
    warm: u32, records: u32, riccati_records: u32, full_records: u32,
};
// out[i,j] = alpha sum_k L[i,k] R[k,j] + beta src[i,j] + gamma delta_ij.
// Operand vectors are [offset, row stride, column stride, 0]; for L the
// column is k, for R the row is k. flags: 1 src present.
struct Gemm {
    rows: u32, cols: u32, depth: u32, flags: u32,
    left: vec4<u32>, right: vec4<u32>, src: vec4<u32>, out: vec4<u32>,
    alpha: f32, beta: f32, gamma: f32, reserved: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<storage, read> y: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;
@group(0) @binding(6) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> status: array<u32>;
@group(0) @binding(8) var<storage, read_write> gate: array<u32>;
// DIIS state: [cycle, history, head, flags, error_rmsd, ...].
@group(0) @binding(9) var<storage, read> diis: array<u32>;
// SCF control: flags, latch [energy, density], energy [E(k-1) hi, lo,
// E(k-2) hi, lo], ...
@group(0) @binding(10) var<storage, read> control: array<u32>;
// Block-Jacobi state: [error, active, sweeps, converged], norms, limits.
@group(0) @binding(12) var<storage, read_write> jacobi_state: array<u32>;
@group(0) @binding(13) var<storage, read> templates: array<u32>;
@group(0) @binding(20) var<uniform> gemm: Gemm;
@group(0) @binding(21) var<storage, read> gemm_left: array<f32>;
@group(0) @binding(22) var<storage, read> gemm_right: array<f32>;
@group(0) @binding(23) var<storage, read> gemm_src: array<f32>;
@group(0) @binding(24) var<storage, read_write> gemm_out: array<f32>;

const TILE: u32 = 64u;
const STRIDE: u32 = 65u;
const F32_MAX: f32 = 3.402823466e+38;

var<workgroup> lhs: array<f32, 1040>;
var<workgroup> rhs: array<f32, 1040>;
var<workgroup> reduction: array<vec4<f32>, 256>;
var<workgroup> decision: u32;
var<private> acc: array<f32, 16>;

fn finite(value: f32) -> bool { return abs(value) <= F32_MAX; }

// [max|R|, sum X^2, max|X|, nonfinite].
fn combine(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(max(a.x, b.x), a.y + b.y, max(a.z, b.z), max(a.w, b.w));
}

fn reduce_partial(t: u32, value: vec4<f32>, slot: u32) {
    reduction[t] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if t < stride { reduction[t] = combine(reduction[t], reduction[t + stride]); }
        workgroupBarrier();
    }
    if t == 0u && slot < arrayLength(&partials) { partials[slot] = reduction[0]; }
}

fn clear_acc() {
    for (var i = 0u; i < 16u; i += 1u) { acc[i] = 0.0; }
}

// 64x64 output tile, 16x16 threads; thread (tx, ty) owns rows ty + 16r and
// columns tx + 16c. Shared tiles are k-major with a padded stride.
fn accumulate(tx: u32, ty: u32) {
    for (var k = 0u; k < 16u; k += 1u) {
        let base = k * STRIDE;
        let a0 = lhs[base + ty]; let a1 = lhs[base + ty + 16u];
        let a2 = lhs[base + ty + 32u]; let a3 = lhs[base + ty + 48u];
        let b0 = rhs[base + tx]; let b1 = rhs[base + tx + 16u];
        let b2 = rhs[base + tx + 32u]; let b3 = rhs[base + tx + 48u];
        acc[0] = fma(a0, b0, acc[0]); acc[1] = fma(a0, b1, acc[1]);
        acc[2] = fma(a0, b2, acc[2]); acc[3] = fma(a0, b3, acc[3]);
        acc[4] = fma(a1, b0, acc[4]); acc[5] = fma(a1, b1, acc[5]);
        acc[6] = fma(a1, b2, acc[6]); acc[7] = fma(a1, b3, acc[7]);
        acc[8] = fma(a2, b0, acc[8]); acc[9] = fma(a2, b1, acc[9]);
        acc[10] = fma(a2, b2, acc[10]); acc[11] = fma(a2, b3, acc[11]);
        acc[12] = fma(a3, b0, acc[12]); acc[13] = fma(a3, b1, acc[13]);
        acc[14] = fma(a3, b2, acc[14]); acc[15] = fma(a3, b3, acc[15]);
    }
}

fn diagonal(index: u32) -> f32 { return matrix[index * params.n + index]; }

fn denominator(a: u32, j: u32) -> f32 {
    return diagonal(params.occupied + a) - diagonal(j);
}

@compute @workgroup_size(256, 1, 1)
fn spectral_ov_init_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let n = params.n;
    let no = params.occupied;
    // x: max occupied diagonal, y: -min virtual diagonal, z: max|diagonal|.
    var value = vec4<f32>(-F32_MAX, -F32_MAX, 0.0, 0.0);
    for (var i = lane; i < n; i += 256u) {
        let d = matrix[i * n + i];
        if !finite(d) { value.w = 1.0; }
        if i < no { value.x = max(value.x, d); } else { value.y = max(value.y, -d); }
        value.z = max(value.z, abs(d));
    }
    reduction[lane] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if lane < stride { reduction[lane] = max(reduction[lane], reduction[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u {
        let v = reduction[0];
        let gap = -v.y - v.x;
        let cycle = diis[0];
        let rmsd = bitcast<f32>(diis[4]);
        // gxtb_resident_scf_control_main accepts only canonical solves and
        // latches both criteria. A cycle that may converge (density criterion
        // met, energy criterion met or within reach) takes the full solve, so
        // an accepted SCF state carries canonical orbitals and eigenvalues.
        let density = control[5] != 0u || (cycle > 1u && rmsd < params.density_threshold);
        var rose = false;
        var settling = false;
        if control[1] >= 2u {
            let high = bitcast<f32>(control[8]) - bitcast<f32>(control[10]);
            let low = bitcast<f32>(control[9]) - bitcast<f32>(control[11]);
            rose = high + low > params.energy_rise;
            settling = abs(high + low) < params.energy_settle;
        }
        let candidate = density && (control[4] != 0u || settling);
        let engaged = params.warm != 0u && cycle > 1u && v.w == 0.0 && rmsd == rmsd
            && rmsd < params.engage && !candidate && !rose && gap > params.min_gap
            && no > 0u && no < n;
        let tolerance = max(params.adaptive_scale * rmsd, 1.0e-7 * (1.0 + v.z));
        for (var i = 0u; i < 16u; i += 1u) { status[i] = 0u; }
        status[0] = select(0u, 1u, engaged);
        status[3] = select(0u, 1u, candidate);
        status[4] = bitcast<u32>(tolerance);
        status[7] = bitcast<u32>(gap);
        status[9] = select(0u, 1u, engaged);
        status[12] = bitcast<u32>(rmsd);
        decision = select(0u, 1u, engaged);
    }
    workgroupBarrier();
    let armed = workgroupUniformLoad(&decision) != 0u;
    for (var i = lane; i < 3u * params.records; i += 256u) {
        gate[i] = select(0u, templates[i], armed && i < 3u * params.riccati_records);
    }
}

// X0 = -Bt / D, the first-order rotation; partials hold max|Bt| = max|R(0)|.
@compute @workgroup_size(16, 16, 1)
fn spectral_ov_start_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let n = params.n;
    let no = params.occupied;
    let t = local.y * 16u + local.x;
    var value = vec4<f32>(0.0);
    for (var row = 0u; row < 4u; row += 1u) {
        let a = group.y * TILE + local.y + 16u * row;
        for (var col = 0u; col < 4u; col += 1u) {
            let j = group.x * TILE + local.x + 16u * col;
            if a < params.virtuals && j < no {
                let bt = matrix[(no + a) * n + j];
                let rotation = -bt / denominator(a, j);
                x[a * no + j] = rotation;
                if !finite(rotation) || !finite(bt) { value.w = 1.0; }
                value = combine(value, vec4<f32>(abs(bt), rotation * rotation, abs(rotation), 0.0));
            }
        }
    }
    reduce_partial(t, value, group.y * groups.x + group.x);
}

// R = Bt + V X - X Y with Y = A + Bt^T X; partials describe X - R / D.
@compute @workgroup_size(16, 16, 1)
fn spectral_ov_residual_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let n = params.n;
    let no = params.occupied;
    let nv = params.virtuals;
    let t = local.y * 16u + local.x;
    let a0 = group.y * TILE;
    let j0 = group.x * TILE;
    clear_acc();
    // V X over the virtual index.
    for (var k0 = 0u; k0 < nv; k0 += 16u) {
        for (var s = 0u; s < 4u; s += 1u) {
            let e = t + 256u * s;
            let row = e / 16u;
            let kk = e % 16u;
            var left = 0.0;
            if a0 + row < nv && k0 + kk < nv { left = matrix[(no + a0 + row) * n + no + k0 + kk]; }
            lhs[kk * STRIDE + row] = left;
            let m = e % TILE;
            let k = e / TILE;
            var right = 0.0;
            if j0 + m < no && k0 + k < nv { right = x[(k0 + k) * no + j0 + m]; }
            rhs[k * STRIDE + m] = right;
        }
        workgroupBarrier();
        accumulate(local.x, local.y);
        workgroupBarrier();
    }
    // -X Y over the occupied index.
    for (var k0 = 0u; k0 < no; k0 += 16u) {
        for (var s = 0u; s < 4u; s += 1u) {
            let e = t + 256u * s;
            let row = e / 16u;
            let kk = e % 16u;
            var left = 0.0;
            if a0 + row < nv && k0 + kk < no { left = -x[(a0 + row) * no + k0 + kk]; }
            lhs[kk * STRIDE + row] = left;
            let m = e % TILE;
            let k = e / TILE;
            var right = 0.0;
            if j0 + m < no && k0 + k < no { right = y[(k0 + k) * no + j0 + m]; }
            rhs[k * STRIDE + m] = right;
        }
        workgroupBarrier();
        accumulate(local.x, local.y);
        workgroupBarrier();
    }
    var value = vec4<f32>(0.0);
    for (var row = 0u; row < 4u; row += 1u) {
        let a = a0 + local.y + 16u * row;
        for (var col = 0u; col < 4u; col += 1u) {
            let j = j0 + local.x + 16u * col;
            if a < nv && j < no {
                let residual = matrix[(no + a) * n + j] + acc[row * 4u + col];
                r[a * no + j] = residual;
                let next = x[a * no + j] - residual / denominator(a, j);
                if !finite(next) || !finite(residual) { value.w = 1.0; }
                value = combine(value, vec4<f32>(abs(residual), next * next, abs(next), 0.0));
            }
        }
    }
    reduce_partial(t, value, group.y * groups.x + group.x);
}

// X <- X - R / D, after the residual of the same sweep.
@compute @workgroup_size(256, 1, 1)
fn spectral_ov_update_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let index = (group.y * groups.x + group.x) * 256u + local.x;
    let no = params.occupied;
    if index < params.virtuals * no {
        let a = index / no;
        let j = index % no;
        x[index] = x[index] - r[index] / denominator(a, j);
    }
}

// Direct one-group dispatch after each evaluation; inactive solves return.
@compute @workgroup_size(256, 1, 1)
fn spectral_ov_control_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    if lane == 0u { decision = status[9]; }
    if workgroupUniformLoad(&decision) == 0u { return; }
    var value = vec4<f32>(0.0);
    for (var i = lane; i < params.partial_count; i += 256u) { value = combine(value, partials[i]); }
    reduction[lane] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if lane < stride { reduction[lane] = combine(reduction[lane], reduction[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u {
        let v = reduction[0];
        let evals = status[1] + 1u;
        status[1] = evals;
        status[5] = bitcast<u32>(v.x);
        status[6] = bitcast<u32>(v.y);
        status[11] = bitcast<u32>(v.z);
        if evals == 1u { status[10] = bitcast<u32>(v.x); }
        var running = 1u;
        if v.w != 0.0 || !finite(v.x) || !finite(v.y) {
            running = 0u;
        } else if v.x <= bitcast<f32>(status[4]) {
            status[2] = 1u;
            running = 0u;
        } else if evals >= params.max_evals {
            running = 0u;
        }
        status[9] = running;
        if running == 0u {
            // Records 1..riccati_records are the sweep (all but the start).
            for (var i = 3u; i < 3u * params.riccati_records; i += 1u) { gate[i] = 0u; }
        }
    }
}

// Accept a converged, finite OV rotation small enough for the fourth-order
// normalization; otherwise arm the full solve. Full-solve records follow the
// Riccati records; rotation records follow the full-solve records.
@compute @workgroup_size(64, 1, 1)
fn spectral_ov_decide_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    if lane == 0u {
        let norm = sqrt(bitcast<f32>(status[6]));
        let accepted = status[0] != 0u && status[2] != 0u && norm <= params.max_rotation;
        status[8] = select(0u, 1u, accepted);
        status[9] = 0u;
        if accepted {
            // No sweep ran: report the OV solve, never as a canonical endpoint.
            jacobi_state[0] = 0u;
            jacobi_state[1] = 0u;
            jacobi_state[2] = status[1];
            jacobi_state[3] = 0u;
            jacobi_state[4] = status[5];
            jacobi_state[5] = bitcast<u32>(norm);
            jacobi_state[6] = status[7];
            jacobi_state[7] = status[4];
        }
        decision = select(0u, 1u, accepted);
    }
    workgroupBarrier();
    let accepted = workgroupUniformLoad(&decision) != 0u;
    let first = 3u * params.riccati_records;
    let split = first + 3u * params.full_records;
    for (var index = first + lane; index < 3u * params.records; index += 64u) {
        gate[index] = select(0u, templates[index], (index < split) != accepted);
    }
}

fn gemm_left_value(i: u32, k: u32) -> f32 {
    return gemm_left[gemm.left.x + i * gemm.left.y + k * gemm.left.z];
}

fn gemm_right_value(k: u32, j: u32) -> f32 {
    return gemm_right[gemm.right.x + k * gemm.right.y + j * gemm.right.z];
}

// General tiled f32 GEMM for the Riccati product and the basis rotation;
// depth 0 copies beta src.
@compute @workgroup_size(16, 16, 1)
fn spectral_ov_gemm_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let t = local.y * 16u + local.x;
    let i0 = group.y * TILE;
    let j0 = group.x * TILE;
    let left_k_contiguous = gemm.left.z == 1u;
    let right_j_contiguous = gemm.right.z == 1u;
    clear_acc();
    for (var k0 = 0u; k0 < gemm.depth; k0 += 16u) {
        for (var s = 0u; s < 4u; s += 1u) {
            let e = t + 256u * s;
            var m = e % TILE;
            var k = e / TILE;
            if left_k_contiguous { m = e / 16u; k = e % 16u; }
            var left = 0.0;
            if i0 + m < gemm.rows && k0 + k < gemm.depth { left = gemm_left_value(i0 + m, k0 + k); }
            lhs[k * STRIDE + m] = left;
            var c = e % TILE;
            var kk = e / TILE;
            if !right_j_contiguous { c = e / 16u; kk = e % 16u; }
            var right = 0.0;
            if j0 + c < gemm.cols && k0 + kk < gemm.depth { right = gemm_right_value(k0 + kk, j0 + c); }
            rhs[kk * STRIDE + c] = right;
        }
        workgroupBarrier();
        accumulate(local.x, local.y);
        workgroupBarrier();
    }
    for (var row = 0u; row < 4u; row += 1u) {
        let i = i0 + local.y + 16u * row;
        for (var col = 0u; col < 4u; col += 1u) {
            let j = j0 + local.x + 16u * col;
            if i < gemm.rows && j < gemm.cols {
                let index = gemm.out.x + i * gemm.out.y + j * gemm.out.z;
                var value = gemm.alpha * acc[row * 4u + col];
                if (gemm.flags & 1u) != 0u {
                    value += gemm.beta * gemm_src[gemm.src.x + i * gemm.src.y + j * gemm.src.z];
                }
                if i == j { value += gemm.gamma; }
                gemm_out[index] = value;
            }
        }
    }
}

// Clears every record after the gated work so a stopped SCF runs none of it.
@compute @workgroup_size(64, 1, 1)
fn spectral_ov_disarm_main(@builtin(local_invocation_id) local: vec3<u32>) {
    for (var i = local.x; i < 3u * params.records; i += 64u) { gate[i] = 0u; }
    if local.x == 0u { status[9] = 0u; }
}
