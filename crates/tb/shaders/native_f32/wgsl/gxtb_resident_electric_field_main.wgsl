// Uniform electric field at the laboratory origin, in atomic units.
// Reference: ref/tblite/src/tblite/external/field.f90:get_potential/get_energy.
// The shared AES contraction includes half of this linear potential. Add the
// other half here, so E_field = -E . sum_A (R_A q_A + d_A), with no double count.
struct FieldParams {
    field: vec4<f32>,
    counts: vec4<u32>, // atom count, extra-energy slot, zero rounding mask, reserved
};
struct AtomMullikenState {
    charge_magnet: vec4<f32>,
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};
struct AtomPotential {
    dipole_charge: vec4<f32>,
    dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>,
    quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>,
    quadrupole_magnet1: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: FieldParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> atoms: array<AtomMullikenState>;
@group(0) @binding(3) var<storage, read_write> scalar_potential: array<f32>;
@group(0) @binding(4) var<storage, read_write> atom_potential: array<AtomPotential>;
@group(0) @binding(5) var<storage, read_write> extra_energy: array<vec2<f32>>;

var<workgroup> partial: array<vec2<f32>, 256>;

fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.counts.z);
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

@compute @workgroup_size(256)
fn gxtb_resident_electric_field_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let field = params.field.xyz;
    var energy = vec2<f32>(0.0);
    for (var atom = lane; atom < params.counts.x; atom += 256u) {
        let scalar = -dot(field, positions[atom].xyz);
        scalar_potential[atom] += scalar;
        atom_potential[atom].dipole_charge =
            vec4<f32>(atom_potential[atom].dipole_charge.xyz - field,
                atom_potential[atom].dipole_charge.w);
        let state = atoms[atom];
        energy = add_ds(energy, vec2<f32>(0.5 * scalar * state.charge_magnet.x, 0.0));
        energy = add_ds(energy, vec2<f32>(-0.5 * dot(field, state.dipole_charge.xyz), 0.0));
    }
    partial[lane] = energy;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        extra_energy[params.counts.y] = partial[0];
    }
}
