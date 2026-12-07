// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_rotation_main.wgsl
// A 32x32 pivot comprises two 16-column blocks. Only the local pivot is
// diagonalized by one workgroup; the full matrix updates use separate dispatches.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32>, limits: vec4<u32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> rotations: array<f32>;
@group(0) @binding(4) var<storage, read> state: State;
var<workgroup> a: array<f32, 1024>;
var<workgroup> u: array<f32, 1024>;
var<workgroup> cs: array<vec2<f32>, 16>;
var<workgroup> norms: array<vec2<f32>, 128>;
var<workgroup> done: u32;
fn node_at(position: u32, round: u32) -> u32 {
    if position == 0u { return 0u; }
    return 1u + (position - 1u + 31u - round) % 31u;
}
fn global_index(pair: vec2<u32>, local: u32) -> u32 {
    return select(pair.y * 16u + local - 16u, pair.x * 16u + local, local < 16u);
}
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_rotation_main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    if state.flags.y == 0u { return; }
    let lane = local.x;
    let pair = pairs[params.round * params.pairs + group.x];
    for (var index = lane; index < 1024u; index += 128u) {
        let row = index / 32u;
        let col = index % 32u;
        let gr = global_index(pair, row);
        let gc = global_index(pair, col);
        var value = 0.0;
        if gr < params.n && gc < params.n {
            value = 0.5 * (matrix[gr * params.n + gc] + matrix[gc * params.n + gr]);
        }
        a[index] = value;
        u[index] = select(0.0, 1.0, row == col);
    }
    // Reuse the existing local residual tolerance before entering the costly
    // rotation rounds. Warm SCF frames contain many already-diagonal pivots.
    var initial_off = 0.0;
    var initial_diagonal = 0.0;
    workgroupBarrier();
    for (var index = lane; index < 1024u; index += 128u) {
        if index / 32u == index % 32u { initial_diagonal = max(initial_diagonal, abs(a[index])); }
        else { initial_off = max(initial_off, abs(a[index])); }
    }
    norms[lane] = vec2<f32>(initial_off, initial_diagonal);
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride { norms[lane] = max(norms[lane], norms[lane + stride]); }
        workgroupBarrier();
    }
    let tol = select(params.tolerance, min(params.tolerance, 1.0e-7), params.pairs == 1u);
    // Adaptive SCF solves skip pivots already below the solve tolerance;
    // active pivots still rotate every pair above the fixed f32 threshold.
    let done_tol = select(0.125 * tol, state.norms.w, state.limits.y != 0u);
    if lane == 0u {
        done = select(0u, 1u, norms[0].x <= done_tol * (1.0 + norms[0].y));
        rotations[params.pairs * 1024u + group.x] = select(1.0, 0.0, done != 0u);
    }
    workgroupBarrier();
    if workgroupUniformLoad(&done) != 0u {
        for (var index = lane; index < 1024u; index += 128u) {
            rotations[group.x * 1024u + index] = u[index];
        }
        return;
    }
    for (var sweep = 0u; sweep < params.local_sweeps; sweep += 1u) {
        for (var round = 0u; round < 31u; round += 1u) {
            if lane < 16u {
                let p = node_at(lane, round);
                let q = node_at(31u - lane, round);
                let app = a[p * 32u + p];
                let aqq = a[q * 32u + q];
                let apq = a[p * 32u + q];
                var c = 1.0;
                var s = 0.0;
                if abs(apq) > 0.125 * tol * (1.0 + max(abs(app), abs(aqq))) {
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(1.0 + tau * tau));
                    c = inverseSqrt(1.0 + t * t);
                    s = t * c;
                }
                cs[lane] = vec2<f32>(c, s);
            }
            workgroupBarrier();
            // Each invocation owns both entries of a disjoint row pair.
            // The barrier separates the complete left and right transformations.
            for (var index = lane; index < 512u; index += 128u) {
                let pi = index / 32u;
                let col = index % 32u;
                let p = node_at(pi, round) * 32u + col;
                let q = node_at(31u - pi, round) * 32u + col;
                let ap = a[p];
                let aq = a[q];
                let rotation = cs[pi];
                a[p] = fma(-rotation.y, aq, rotation.x * ap);
                a[q] = fma(rotation.y, ap, rotation.x * aq);
            }
            workgroupBarrier();
            for (var index = lane; index < 512u; index += 128u) {
                let row = index / 16u;
                let pi = index % 16u;
                let p = row * 32u + node_at(pi, round);
                let q = row * 32u + node_at(31u - pi, round);
                let ap = a[p];
                let aq = a[q];
                let up = u[p];
                let uq = u[q];
                let rotation = cs[pi];
                a[p] = fma(-rotation.y, aq, rotation.x * ap);
                a[q] = fma(rotation.y, ap, rotation.x * aq);
                u[p] = fma(-rotation.y, uq, rotation.x * up);
                u[q] = fma(rotation.y, up, rotation.x * uq);
            }
            workgroupBarrier();
        }
        var off = 0.0;
        var diagonal = 0.0;
        for (var index = lane; index < 1024u; index += 128u) {
            if index / 32u == index % 32u { diagonal = max(diagonal, abs(a[index])); }
            else { off = max(off, abs(a[index])); }
        }
        norms[lane] = vec2<f32>(off, diagonal);
        workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride /= 2u) {
            if lane < stride { norms[lane] = max(norms[lane], norms[lane + stride]); }
            workgroupBarrier();
        }
        if lane == 0u { done = select(0u, 1u, norms[0].x <= done_tol * (1.0 + norms[0].y)); }
        workgroupBarrier();
        if workgroupUniformLoad(&done) != 0u { break; }
    }
    for (var index = lane; index < 1024u; index += 128u) {
        rotations[group.x * 1024u + index] = u[index];
    }
}
