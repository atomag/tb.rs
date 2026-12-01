// @include matmul_bindings.inc
struct RectParams { rows: u32, cols: u32, inner: u32, flags: u32, };
@group(0) @binding(4) var<uniform> rect: RectParams;
// VV10 topology: tile ranges, CSR row offsets, source-tile indices.
@group(0) @binding(5) var<storage, read> vv_topology: array<u32>;
var<workgroup> vv_sources: array<vec2<f32>, 192>;
var<workgroup> vv_adjacency: vec2<u32>;
fn recip_ds(a: vec2<f32>) -> vec2<f32> {
    let seed = rounded(1.0 / a.x);
    let residual = add_ds(vec2<f32>(1.0, 0.0), -mul_scalar(a, seed));
    return add_ds(vec2<f32>(seed, 0.0), mul_scalar(residual, seed));
}
// Rectangular extension of the gxtb product above. Flags 1/2 transpose left/right.
// Flag 4 splits K into 512-row chunks; keep aligned with GRID_CONTRACTION_CHUNK.
// Each tail lane reaches both barriers. All products retain high and low parts.
@compute @workgroup_size(8, 8, 1)
fn wgxtb_matmul_main(@builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    let row = gid.y; let col = gid.x; let lane = lid.y * 8u + lid.x;
    let split_k = (rect.flags & 4u) != 0u;
    let accumulate = (rect.flags & 32u) != 0u;
    // Tall-skinny AO -> occupied-grid product: one lane owns one row and
    // keeps all (at most four) outputs in registers. No padded AO tail or barriers.
    if rect.flags == 2u && rect.cols <= 4u {
        let r = group.y * 64u + lane;
        if r < rect.rows {
            var s0 = vec2<f32>(0.0); var s1 = s0; var s2 = s0; var s3 = s0;
            for (var k = 0u; k < rect.inner; k += 1u) {
                let a = left[r * rect.inner + k];
                s0 = add_ds(s0, mul_ds(a, right[k]));
                if rect.cols > 1u { s1 = add_ds(s1, mul_ds(a, right[rect.inner + k])); }
                if rect.cols > 2u { s2 = add_ds(s2, mul_ds(a, right[2u * rect.inner + k])); }
                if rect.cols > 3u { s3 = add_ds(s3, mul_ds(a, right[3u * rect.inner + k])); }
            }
            output[r * rect.cols] = s0;
            if rect.cols > 1u { output[r * rect.cols + 1u] = s1; }
            if rect.cols > 2u { output[r * rect.cols + 2u] = s2; }
            if rect.cols > 3u { output[r * rect.cols + 3u] = s3; }
        }
        return;
    }
    // Small occupied dimension in the grid back-contraction. Split K retains
    // enough parallel output tiles; every lane computes a useful element.
    if (rect.flags & 3u) == 1u && (rect.flags & 16u) == 0u && rect.rows <= 4u {
        let q = group.x * 64u + lane;
        if q < rect.rows * rect.cols {
            let r = q / rect.cols; let c = q % rect.cols;
            let first = select(0u, group.z * 512u, split_k);
            let last = select(rect.inner, min(rect.inner, first + 512u), split_k);
            var sum = vec2<f32>(0.0);
            for (var k = first; k < last; k += 1u) {
                sum = add_ds(sum, mul_ds(left[k * rect.rows + r], right[k * rect.cols + c]));
            }
            let idx = group.z * rect.rows * rect.cols + q;
            output[idx] = select(sum, add_ds(output[idx], sum), accumulate);
        }
        return;
    }
    if rect.cols == 1u && (rect.flags & 16u) != 0u && !split_k {
        var sum = vec2<f32>(0.0);
        for (var base = 0u; base < rect.inner; base += 64u) {
            var b = vec2<f32>(0.0);
            if base + lane < rect.inner { b = right[base + lane]; }
            tile_right[lane] = b;
            workgroupBarrier();
            if row < rect.rows {
                for (var sub = 0u; sub < 64u; sub += 8u) {
                    let k = base + sub + lid.x;
                    if k < rect.inner {
                        let hi = max(row, k); let lo = min(row, k);
                        let a = left[hi * (hi + 1u) / 2u + lo];
                        sum = add_ds(sum, mul_ds(a, tile_right[sub + lid.x]));
                    }
                }
            }
            workgroupBarrier();
        }
        tile_left[lane] = sum;
        workgroupBarrier();
        if lid.x < 4u { tile_left[lane] = add_ds(tile_left[lane], tile_left[lane + 4u]); }
        workgroupBarrier();
        if lid.x < 2u { tile_left[lane] = add_ds(tile_left[lane], tile_left[lane + 2u]); }
        workgroupBarrier();
        if lid.x == 0u && row < rect.rows {
            output[row] = add_ds(tile_left[lane], tile_left[lane + 1u]);
        }
        return;
    }
    let first = select(0u, group.z * 512u, split_k);
    let last = select(rect.inner, min(rect.inner, first + 512u), split_k);
    var sum = vec2<f32>(0.0);
    for (var base = first; base < last; base += 8u) {
        var a = vec2<f32>(0.0); var b = vec2<f32>(0.0);
        if row < rect.rows && base + lid.x < rect.inner {
            let k = base + lid.x;
            if (rect.flags & 16u) != 0u {
                let hi = max(row, k); let lo = min(row, k);
                a = left[hi * (hi + 1u) / 2u + lo];
            } else if (rect.flags & 1u) != 0u { a = left[k * rect.rows + row]; }
            else { a = left[row * rect.inner + k]; }
        }
        if col < rect.cols && base + lid.y < rect.inner {
            if (rect.flags & 2u) != 0u { b = right[col * rect.inner + base + lid.y]; }
            else { b = right[(base + lid.y) * rect.cols + col]; }
        }
        tile_left[lane] = a; tile_right[lane] = b;
        workgroupBarrier();
        for (var k = 0u; k < 8u; k += 1u) {
            sum = add_ds(sum, mul_ds(tile_left[lid.y * 8u + k], tile_right[k * 8u + lid.x]));
        }
        workgroupBarrier();
    }
    if row < rect.rows && col < rect.cols {
        if (rect.flags & 64u) != 0u { sum = -sum; }
        if (rect.flags & 128u) != 0u { sum = mul_ds(sum, vec2<f32>(-0.15, 5.9604645e-9)); }
        if (rect.flags & 256u) != 0u { sum = mul_ds(sum, vec2<f32>(-0.85, 2.3841858e-8)); }
        let idx = (group.z * rect.rows + row) * rect.cols + col;
        output[idx] = select(sum, add_ds(output[idx], sum), accumulate);
    }
}

// Combine split-K planes without float atomics or loss of low parts.
@compute @workgroup_size(64, 1, 1)
fn wgxtb_grid_reduce_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let stride = rect.rows * rect.cols;
    if index >= stride { return; }
    var sum = vec2<f32>(0.0);
    for (var chunk = 0u; chunk < rect.inner; chunk += 1u) {
        sum = add_ds(sum, left[chunk * stride + index]);
    }
    output[index] = sum;
}

// CPU provenance: PhysicalWb97mV::energy_fock_occ, closed-shell occupations = 2.
// Input is (4 * grids, occupied), ordered value/dx/dy/dz at each grid point.
// Output is (grids, 6): rho, grad-rho xyz, sigma, tau.
@compute @workgroup_size(64, 1, 1)
fn wgxtb_grid_density_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if g >= rect.rows { return; }
    let out_g = (rect.flags >> 8u) + g;
    let base = 4u * g * rect.cols;
    var rho = vec2<f32>(0.0); var gx = rho; var gy = rho; var gz = rho; var tau = rho;
    for (var i = 0u; i < rect.cols; i += 1u) {
        let psi = left[base + i];
        let dx = left[base + rect.cols + i];
        let dy = left[base + 2u * rect.cols + i];
        let dz = left[base + 3u * rect.cols + i];
        rho = add_ds(rho, mul_scalar(mul_ds(psi, psi), 2.0));
        gx = add_ds(gx, mul_scalar(mul_ds(psi, dx), 4.0));
        gy = add_ds(gy, mul_scalar(mul_ds(psi, dy), 4.0));
        gz = add_ds(gz, mul_scalar(mul_ds(psi, dz), 4.0));
        tau = add_ds(tau, add_ds(add_ds(mul_ds(dx, dx), mul_ds(dy, dy)), mul_ds(dz, dz)));
    }
    output[6u * out_g] = rho;
    output[6u * out_g + 1u] = gx; output[6u * out_g + 2u] = gy; output[6u * out_g + 3u] = gz;
    // Resident semilocal evaluation uses an exact binary scale to protect low words.
    var sx = gx; var sy = gy; var sz = gz;
    if (rect.flags & 8u) != 0u {
        sx = mul_scalar(sx, 4294967296.0); sy = mul_scalar(sy, 4294967296.0); sz = mul_scalar(sz, 4294967296.0);
    }
    output[6u * out_g + 4u] = add_ds(add_ds(mul_ds(sx, sx), mul_ds(sy, sy)), mul_ds(sz, sz));
    output[6u * out_g + 5u] = tau;
}

// Factors per grid point: w*vrho, 2*w*vsigma*grad-rho xyz, 0.5*w*vtau.
// This is the same variational XC action as the CPU occupied-orbital path.
@compute @workgroup_size(8, 8, 1)
fn wgxtb_grid_weight_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.y; let i = gid.x;
    if g >= rect.rows || i >= rect.cols { return; }
    let in_g = (rect.flags >> 8u) + g;
    let base = 4u * g * rect.cols + i;
    let psi = output[base]; let dx = output[base + rect.cols];
    let dy = output[base + 2u * rect.cols]; let dz = output[base + 3u * rect.cols];
    let a = left[5u * in_g]; let bx = left[5u * in_g + 1u];
    let by = left[5u * in_g + 2u]; let bz = left[5u * in_g + 3u]; let c = left[5u * in_g + 4u];
    output[base] = add_ds(add_ds(add_ds(mul_ds(a, psi), mul_ds(bx, dx)), mul_ds(by, dy)), mul_ds(bz, dz));
    output[base + rect.cols] = add_ds(mul_ds(bx, psi), mul_ds(c, dx));
    output[base + 2u * rect.cols] = add_ds(mul_ds(by, psi), mul_ds(c, dy));
    output[base + 3u * rect.cols] = add_ds(mul_ds(bz, psi), mul_ds(c, dz));
}

// CPU provenance: wgxtb/vv10.rs::Vv10Plan::evaluate pair contraction.
// Points: x/y/z/omega/kappa/weighted-rho. Output: f/u/w before host derivatives.
// The host retains the same symmetric error-bounded tile screening and density cutoff.
@compute @workgroup_size(32, 1, 1)
fn wgxtb_vv10_sum_main(@builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>) {
    let tile = group.x;
    let lane = local.x;
    let tile_count = rect.rows;
    let first = vv_topology[2u * tile];
    let last = vv_topology[2u * tile + 1u];
    let point_index = first + lane;
    let has_point = point_index < last;
    var p0 = vec2<f32>(0.0); var p1 = p0; var p2 = p0;
    var p3 = p0; var p4 = p0;
    if has_point {
        p0 = left[6u * point_index];
        p1 = left[6u * point_index + 1u];
        p2 = left[6u * point_index + 2u];
        p3 = left[6u * point_index + 3u];
        p4 = left[6u * point_index + 4u];
    }
    if lane == 0u {
        vv_adjacency = vec2<u32>(vv_topology[2u * tile_count + tile],
            vv_topology[2u * tile_count + tile + 1u]);
    }
    // Uniform loads keep the CSR loop uniform even though its bounds come from storage.
    let adjacency = workgroupUniformLoad(&vv_adjacency);
    var f = vec2<f32>(0.0); var u = f; var w = f;
    for (var edge = adjacency.x; edge < adjacency.y; edge += 1u) {
        let source_tile = vv_topology[3u * tile_count + 1u + edge];
        let source_first = vv_topology[2u * source_tile];
        let source_last = vv_topology[2u * source_tile + 1u];
        if source_first + lane < source_last {
            for (var d = 0u; d < 6u; d += 1u) {
                vv_sources[6u * lane + d] = left[6u * (source_first + lane) + d];
            }
        }
        workgroupBarrier();
        if has_point {
            for (var j = 0u; j < source_last - source_first; j += 1u) {
                let dx = add_ds(vv_sources[6u * j], -p0);
                let dy = add_ds(vv_sources[6u * j + 1u], -p1);
                let dz = add_ds(vv_sources[6u * j + 2u], -p2);
                let r2 = add_ds(add_ds(mul_ds(dx, dx), mul_ds(dy, dy)), mul_ds(dz, dz));
                let g = add_ds(mul_ds(p3, r2), p4);
                let gp = add_ds(mul_ds(vv_sources[6u * j + 3u], r2), vv_sources[6u * j + 4u]);
                let inv_g = recip_ds(g);
                let inv_gp = recip_ds(gp);
                let inv_total = recip_ds(add_ds(g, gp));
                // Inverse products avoid forming the fifth-power denominator in f32.
                let t = mul_ds(mul_ds(mul_ds(vv_sources[6u * j + 5u], inv_g), inv_gp), inv_total);
                let d = mul_ds(t, add_ds(inv_g, inv_total));
                f = add_ds(f, t); u = add_ds(u, d); w = add_ds(w, mul_ds(d, r2));
            }
        }
        workgroupBarrier();
    }
    if has_point { output[3u * point_index] = f; output[3u * point_index + 1u] = u; output[3u * point_index + 2u] = w; }
}
