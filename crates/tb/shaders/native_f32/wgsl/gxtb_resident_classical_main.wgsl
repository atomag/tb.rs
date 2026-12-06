// Finite-system ATM energy follows D4Dispersion::compute_non_scf_energies.
// Each atom owns one third of every distinct triple containing that atom.
struct ClassicalParams {
    counts: vec4<u32>,
    damping: vec4<f32>,
    screening: vec4<f32>,
    cutoff: vec4<f32>, // radius, numerical switch width; width=0 retains hard cutoff
};

@group(0) @binding(0) var<uniform> params: ClassicalParams;
@group(0) @binding(1) var<storage, read> atoms: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> c6: array<f32>;
@group(0) @binding(3) var<storage, read> increments: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> atom_words: array<u32>;
@group(0) @binding(5) var<storage, read> electronic_energy: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> final_energy: array<vec4<f32>>;

var<workgroup> partial: array<vec2<f32>, 256>;

// Preserve TwoSum rounding boundaries under the native backend's fast-math.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.counts.y);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

// Same approximation as the native AES and shell-potential kernels.
fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if magnitude == 0.0 { return 0.0; }
    let t = 1.0 / (1.0 + 0.3275911 * magnitude);
    let polynomial = t * (0.254829592 + t * (-0.284496736
        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(-result, result, value >= 0.0);
}

fn screened_edge(distance: f32, reference: f32) -> f32 {
    let screen = 0.5 * (1.0 + portable_erf(
        -params.screening.x * (distance - params.screening.y * reference)));
    let denominator = distance + (params.damping.z * reference + params.damping.w) * screen;
    let ratio = distance / denominator;
    return ratio * ratio * ratio;
}

// Same quintic as disp/d4/mod.rs::smooth_cutoff; this is an explicit
// numerical truncation policy, separate from the physical damping law.
fn cutoff_switch(distance: f32) -> f32 {
    let width = params.cutoff.y;
    if width == 0.0 || distance <= params.cutoff.x - width { return 1.0; }
    if distance >= params.cutoff.x { return 0.0; }
    let x = (params.cutoff.x - distance) / width;
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x));
}

// The first 2*n words retain the original atom-energy byte layout. Each
// workgroup owns a disjoint row of ordered neighbor indices in the suffix.
fn store_atom_energy(atom: u32, value: vec2<f32>) {
    let bits = bitcast<vec2<u32>>(value);
    atom_words[2u * atom] = bits.x;
    atom_words[2u * atom + 1u] = bits.y;
}
fn load_atom_energy(atom: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(vec2<u32>(atom_words[2u * atom], atom_words[2u * atom + 1u]));
}

struct AtmFactors {
    angular: f32,
    damping: f32,
    c9: f32,
    accepted: u32,
};
var<workgroup> neighbor_scan: array<u32, 64>;
var<workgroup> triangle_angular: array<f32, 64>;
var<workgroup> triangle_damping: array<f32, 64>;
var<workgroup> triangle_c9: array<f32, 64>;
var<workgroup> triangle_accepted: array<u32, 64>;

fn atm_triangle_factors(atom: u32, j: u32, k: u32) -> AtmFactors {
    let n = params.counts.x;
    let a = max(atom, max(j, k));
    let c = min(atom, min(j, k));
    let b = atom + j + k - a - c;
    // Keep the original displacement and dot-product expressions.
    // The outer i-j calculation serves only the candidate guard.
    let ab = atoms[b].xyz - atoms[a].xyz;
    let ac = atoms[c].xyz - atoms[a].xyz;
    let bc = atoms[c].xyz - atoms[b].xyz;
    let ab2 = dot(ab, ab);
    let ac2 = dot(ac, ac);
    let bc2 = dot(bc, bc);
    if min(ab2, min(ac2, bc2)) < 2.220446049250313e-16
        || max(ab2, max(ac2, bc2)) > params.damping.x { return AtmFactors(0.0, 0.0, 0.0, 0u); }
    // Retain the canonical radial expression in each triangle.
    // Hoisting these values changes native shader rounding for real elements.
    let rab = sqrt(3.0 * atoms[b].w * atoms[a].w);
    let rac = sqrt(3.0 * atoms[c].w * atoms[a].w);
    let rbc = sqrt(3.0 * atoms[c].w * atoms[b].w);
    let r2 = ab2 * ac2 * bc2;
    let r1 = sqrt(r2);
    let r3 = r2 * r1;
    let r5 = r3 * r2;
    var damping: f32;
    if params.screening.w != 0.0 {
        damping = params.damping.y * screened_edge(sqrt(ab2), rab)
            * screened_edge(sqrt(ac2), rac) * screened_edge(sqrt(bc2), rbc);
    } else {
        let r0 = (params.damping.z * rab + params.damping.w)
            * (params.damping.z * rac + params.damping.w)
            * (params.damping.z * rbc + params.damping.w);
        damping = params.damping.y / (1.0 + 6.0 * pow(r0 / r1, params.screening.z));
    }
    damping *= cutoff_switch(sqrt(ab2)) * cutoff_switch(sqrt(ac2))
        * cutoff_switch(sqrt(bc2));
    let angular = 0.375 * (ab2 + bc2 - ac2) * (ab2 - bc2 + ac2)
        * (-ab2 + bc2 + ac2) / r5 + 1.0 / r3;
    let c9 = sqrt(abs(c6[b * n + a] * c6[c * n + a] * c6[c * n + b]));
    return AtmFactors(angular, damping, c9, 1u);
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_resident_classical_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>
) {
    let atom = group.x;
    let lane = local.x;
    let n = params.counts.x;
    if atom >= n { return; }
    var energy = increments[atom];
    if n >= 3u && params.damping.y != 0.0 {
        // One workgroup owns a contiguous row; each tile writes in atom order.
        let neighbor_base = 2u * n + atom * n;
        var degree = 0u;
        let candidate_cutoff = params.damping.x * (1.0 + 8.0 * 1.1920928955078125e-7);
        for (var base = 0u; base < n; base += 64u) {
            let j = base + lane;
            var present = 0u;
            if j < n && j != atom {
                let lower = min(atom, j);
                let upper = max(atom, j);
                let ij = atoms[lower].xyz - atoms[upper].xyz;
                let ij2 = dot(ij, ij);
                if !(ij2 > candidate_cutoff) { present = 1u; }
            }
            neighbor_scan[lane] = present;
            workgroupBarrier();
            for (var offset = 1u; offset < 64u; offset *= 2u) {
                let current = neighbor_scan[lane];
                var previous = 0u;
                if lane >= offset { previous = neighbor_scan[lane - offset]; }
                workgroupBarrier();
                neighbor_scan[lane] = current + previous;
                workgroupBarrier();
            }
            let prefix = neighbor_scan[lane];
            if present != 0u { atom_words[neighbor_base + degree + prefix - 1u] = j; }
            degree += workgroupUniformLoad(&neighbor_scan[63u]);
        }
        // Neighbor slots are written by other lanes of this workgroup.
        storageBarrier();
        for (var local_j = 1u; local_j < degree; local_j += 1u) {
            let j = atom_words[neighbor_base + local_j];
            for (var base = 0u; base < local_j; base += 64u) {
                let local_k = base + lane;
                var factors = AtmFactors(0.0, 0.0, 0.0, 0u);
                if local_k < local_j {
                    let k = atom_words[neighbor_base + local_k];
                    factors = atm_triangle_factors(atom, j, k);
                }
                triangle_angular[lane] = factors.angular;
                triangle_damping[lane] = factors.damping;
                triangle_c9[lane] = factors.c9;
                triangle_accepted[lane] = factors.accepted;
                workgroupBarrier();
                if lane == 0u {
                    let count = min(64u, local_j - base);
                    for (var slot = 0u; slot < count; slot += 1u) {
                        if triangle_accepted[slot] != 0u {
                            // Keep the original product inside add_ds to preserve contraction.
                            let angular = triangle_angular[slot];
                            let damping = triangle_damping[slot];
                            let c9 = triangle_c9[slot];
                            energy = add_ds(energy, vec2<f32>(angular * damping * c9 / 3.0, 0.0));
                        }
                    }
                }
                workgroupBarrier();
            }
        }
    }
    if lane == 0u { store_atom_energy(atom, energy); }
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_final_energy_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    var value = vec2<f32>(0.0);
    if lane < params.counts.x { value = load_atom_energy(lane); }
    for (var atom = lane + 256u; atom < params.counts.x; atom += 256u) {
        value = add_ds(value, load_atom_energy(atom));
    }
    partial[lane] = value;
    workgroupBarrier();
    for (var stride = 128u; stride != 0u; stride /= 2u) {
        if lane < stride { partial[lane] = add_ds(partial[lane], partial[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u {
        let total = add_ds(partial[0], electronic_energy[0]);
        final_energy[0] = vec4<f32>(partial[0], total);
    }
}
@group(0) @binding(7) var<storage,read> periodic_records:array<vec4<f32>>;
@compute @workgroup_size(64)
fn gxtb_d4_lattice_energy_main(@builtin(global_invocation_id) id:vec3<u32>) {
    let n=params.counts.x;let atom=id.x;if atom>=n {return;}
    let value=vec2<f32>(periodic_records[8u*atom+2u].w,periodic_records[8u*(n+atom)+2u].w);
    store_atom_energy(atom,add_ds(increments[atom],value));
}
