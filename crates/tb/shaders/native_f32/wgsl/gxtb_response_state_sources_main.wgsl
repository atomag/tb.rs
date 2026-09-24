// Canonical direct WGSL source: gxtb_response_state_sources_main.wgsl
// Accepted restricted Mulliken state and final-Fock scalar handoff only.
// TB switch, repulsion polynomial and D4 factor match their resident energy owners.
struct Params {
    counts: vec4<u32>,
    offsets0: vec4<u32>,
    offsets1: vec4<u32>,
    offsets2: vec4<u32>,
    offsets3: vec4<u32>,
    switch_values: vec4<f32>,
};
struct AtomState {
    charge_magnet: vec4<f32>, dipole_charge: vec4<f32>, dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>, quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>, quadrupole_magnet1: vec4<f32>,
};
struct AtomPotential {
    dipole_charge: vec4<f32>, dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>, quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>, quadrupole_magnet1: vec4<f32>,
};
// One record per max(nsh,nat); shell owner and atom charge-law parameters
// occupy independent fields. No electronic state is uploaded in this table.
struct StaticRecord { owner: vec4<u32>, repulsion: vec4<f32>, d4: vec4<f32>, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> atom_state: array<AtomState>;
@group(0) @binding(3) var<storage, read> shell_potential: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> atom_potential: array<AtomPotential>;
@group(0) @binding(5) var<storage, read> exchange_scalar: array<f32>;
@group(0) @binding(6) var<storage, read> constants: array<StaticRecord>;
@group(0) @binding(7) var<storage, read_write> sources: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> status: atomic<u32>;
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.offsets3.w);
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
fn mul_scalar(a: vec2<f32>, b: f32) -> vec2<f32> {
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + a.y * b));
}
fn store_source(index: u32, value: vec2<f32>) {
    sources[index] = value;
    if any((bitcast<vec2<u32>>(value) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u)) {
        atomicOr(&status, 2u);
    }
}
fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if magnitude == 0.0 { return 0.0; }
    let t = 1.0 / (1.0 + 0.32759109139442444 * magnitude);
    let polynomial = t * (0.25482958555221558 + t * (-0.2844967246055603
        + t * (1.42141377925872803 + t * (-1.45315206050872803 + t * 1.06140542030334473))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(result, -result, value < 0.0);
}
fn first_order_switch(charge: f32) -> f32 {
    let v = params.switch_values;
    return 1.0 + (v.z * v.w) * (portable_erf((charge - v.y) * v.x) + portable_erf((charge + v.y) * v.x));
}
@compute @workgroup_size(64, 1, 1)
fn gxtb_response_state_sources_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index == 0u { sources[0] = vec2<f32>(1.0, 0.0); }
    if index < params.counts.y {
        let q = shell_state[index].x;
        let atom = constants[index].owner.x;
        store_source(params.offsets0.z + index, two_sum(shell_potential[index].x, exchange_scalar[index]));
        store_source(params.offsets1.y + index, vec2<f32>(q, 0.0));
        store_source(params.offsets1.z + index, mul_scalar(vec2<f32>(q, 0.0), q));
        store_source(params.offsets1.w + index,
            mul_scalar(vec2<f32>(q, 0.0), first_order_switch(atom_state[atom].charge_magnet.x)));
    }
    if index < params.counts.z {
        let state = atom_state[index];
        let potential = atom_potential[index];
        let q = state.charge_magnet.x;
        store_source(params.offsets2.x + index, vec2<f32>(q, 0.0));
        for (var axis = 0u; axis < 3u; axis += 1u) {
            store_source(params.offsets0.w + 3u * index + axis, vec2<f32>(potential.dipole_charge[axis], 0.0));
            store_source(params.offsets2.y + 3u * index + axis, vec2<f32>(state.dipole_charge[axis], 0.0));
        }
        for (var axis = 0u; axis < 6u; axis += 1u) {
            var moment: f32;
            var field: f32;
            if axis < 4u {
                moment = state.quadrupole_charge0[axis]; field = potential.quadrupole_charge0[axis];
            } else {
                moment = state.quadrupole_charge1[axis - 4u]; field = potential.quadrupole_charge1[axis - 4u];
            }
            store_source(params.offsets1.x + 6u * index + axis, vec2<f32>(field, 0.0));
            store_source(params.offsets2.z + 6u * index + axis, vec2<f32>(moment, 0.0));
        }
        let rep = constants[index].repulsion;
        let polynomial = add_ds(mul_scalar(vec2<f32>(rep.z, 0.0), q), vec2<f32>(-rep.y, 0.0));
        let scale = mul_scalar(add_ds(vec2<f32>(1.0, 0.0), mul_scalar(polynomial, q)), rep.x);
        store_source(params.offsets2.w + index, scale);
        let d4 = constants[index].d4;
        store_source(params.offsets3.y + index, vec2<f32>(d4.x + d4.y * tanh(d4.z * q + d4.w), 0.0));
        // Reserved source ranges are reset on every generation, including restarts.
        sources[params.offsets3.x + index] = vec2<f32>(0.0);
        sources[params.offsets3.z + index] = vec2<f32>(0.0);
    }
}
