// Device-resident g-xTB TB1--TB4 energy evaluation and reduction. Inputs are
// the authoritative Mulliken state and packed static tables used by the fused
// density-to-Fock graph, so the energy and Fock always refer to the same state.

struct PotentialEnergyParams {
    counts: vec4<u32>,
    offsets0: vec4<u32>,
    offsets1: vec4<u32>,
    switch_values: vec4<f32>,
};

struct ScfControl {
    flags: vec4<u32>,
    latch: vec4<u32>,
    energy: vec4<f32>,
    diagnostics: vec4<f32>,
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
    dipole_charge: vec4<f32>, dipole_magnet: vec4<f32>,
    quadrupole_charge0: vec4<f32>, quadrupole_charge1: vec4<f32>,
    quadrupole_magnet0: vec4<f32>, quadrupole_magnet1: vec4<f32>,
};

struct CompensatedF32 {
    hi: f32,
    lo: f32,
};

@group(0) @binding(0) var<uniform> params: PotentialEnergyParams;
@group(0) @binding(1) var<storage, read> control: ScfControl;
@group(0) @binding(2) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> atom_state: array<AtomMullikenState>;
@group(0) @binding(4) var<storage, read> shell_to_atom: array<u32>;
@group(0) @binding(5) var<storage, read> static_data: array<f32>;
@group(0) @binding(6) var<storage, read_write> output_energy: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> aes_scalar: array<f32>;
@group(0) @binding(8) var<storage, read> aes_potential: array<AtomPotential>;

var<workgroup> partial_hi: array<f32, 256>;
var<workgroup> partial_lo: array<f32, 256>;

const ERF_P: f32 = 0.32759109139442444;
const ERF_A1: f32 = 0.25482958555221558;
const ERF_A2: f32 = -0.2844967246055603;
const ERF_A3: f32 = 1.42141377925872803;
const ERF_A4: f32 = -1.45315206050872803;
const ERF_A5: f32 = 1.06140542030334473;

fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if (magnitude == 0.0) {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(result, -result, value < 0.0);
}

fn first_order_switch(charge: f32) -> f32 {
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    let weight = params.switch_values.z * params.switch_values.w;
    return 1.0 + weight * (
        portable_erf((charge - offset) * x)
        + portable_erf((charge + offset) * x));
}

fn make_ds(hi: f32, lo: f32) -> CompensatedF32 {
    var result: CompensatedF32;
    result.hi = hi;
    result.lo = lo;
    return result;
}

// Match the total-energy kernel's TwoSum rounding boundaries. The uniform
// mask is zero; its opacity prevents Metal fast-math from deleting low parts.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.counts.w);
}

fn two_sum(a: f32, b: f32) -> CompensatedF32 {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return make_ds(sum, rounded(a_error + b_error));
}

fn add_ds(lhs: CompensatedF32, rhs: CompensatedF32) -> CompensatedF32 {
    let sum = two_sum(lhs.hi, rhs.hi);
    return two_sum(sum.hi, rounded(rounded(sum.lo + lhs.lo) + rhs.lo));
}

fn add_scalar(value: CompensatedF32, scalar: f32) -> CompensatedF32 {
    return add_ds(value, make_ds(scalar, 0.0));
}

// Workgroup (x, y) owns target shells [256x, 256x+256) against source shells
// [256y, 256y+256); the y = 0 column also owns the local terms and the AES
// atoms [256x, 256x+256). Each group writes one compensated partial at
// y * groups.x + x; gxtb_resident_total_energy_reduce_main folds them in index
// order, so the energy does not depend on scheduling.
@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_potential_energy_reduce_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (control.flags.x == 0u) {
        return;
    }
    let lane = local.x;
    let shell_count = params.counts.x;
    let onsite_offset = params.offsets0.x;
    let offsite_offset = params.offsets0.y;
    let second_offset = params.offsets0.z;
    let third_gamma_offset = params.offsets0.w;
    let third_tau_offset = params.offsets1.x;
    let fourth_offset = params.offsets1.y;
    let owner = group.y == 0u;
    let source_start = group.y * 256u;
    let source_end = min(shell_count, source_start + 256u);

    var local_sum = make_ds(0.0, 0.0);
    let shell = group.x * 256u + lane;
    if (shell < shell_count) {
        let charge = shell_state[shell].x;
        if (owner) {
            let atom_charge = atom_state[shell_to_atom[shell]].charge_magnet.x;
            let first_energy = charge * (
                static_data[onsite_offset + shell] * first_order_switch(atom_charge)
                + static_data[offsite_offset + shell]);
            local_sum = add_scalar(local_sum, first_energy);
        }

        var second_potential = 0.0;
        for (var source = source_start; source < source_end; source = source + 1u) {
            second_potential = fma(
                static_data[second_offset + source * shell_count + shell],
                shell_state[source].x,
                second_potential);
        }
        local_sum = add_scalar(local_sum, 0.5 * charge * second_potential);

        if (params.counts.z != 0u) {
            var row_contraction = 0.0;
            for (var source = source_start; source < source_end; source = source + 1u) {
                row_contraction = fma(
                    static_data[third_tau_offset + shell * shell_count + source],
                    shell_state[source].x,
                    row_contraction);
            }
            let third_energy = static_data[third_gamma_offset + shell]
                * charge * charge * row_contraction / 3.0;
            local_sum = add_scalar(local_sum, third_energy);
        }

        if (owner) {
            let charge2 = charge * charge;
            local_sum = add_scalar(
                local_sum,
                charge2 * charge2 * static_data[fourth_offset + shell] / 24.0,
            );
        }
        if (params.offsets1.w != 0u) {
            let magnet = shell_state[shell].y;
            let spin_offset = params.offsets1.z;
            var spin_potential = 0.0;
            for (var source = source_start; source < source_end; source = source + 1u) {
                spin_potential = fma(
                    static_data[spin_offset + source * shell_count + shell],
                    shell_state[source].y,
                    spin_potential);
            }
            local_sum = add_scalar(local_sum, 0.5 * magnet * spin_potential);
        }
    }
    // ref/tblite/src/tblite/coulomb/multipole.f90::get_energy_aes:
    // E = 1/2 M.V for the symmetric bilinear operator. All five released
    // g-xTB rank blocks obey this identity at fixed geometry/CN scaling.
    // Atomic moments are Fortran ordered; the potential uses native order.
    let atom = group.x * 256u + lane;
    if (owner && atom < params.counts.y) {
        let m = atom_state[atom];
        let v = aes_potential[atom];
        var aes = m.charge_magnet.x * aes_scalar[atom];
        aes += dot(m.dipole_charge.xyz, v.dipole_charge.xyz);
        aes += dot(m.quadrupole_charge0.xywz, v.quadrupole_charge0);
        aes += dot(m.quadrupole_charge1.xy, v.quadrupole_charge1.xy);
        local_sum = add_scalar(local_sum, 0.5 * aes);
    }
    partial_hi[lane] = local_sum.hi;
    partial_lo[lane] = local_sum.lo;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lane < stride) {
            let combined = add_ds(
                make_ds(partial_hi[lane], partial_lo[lane]),
                make_ds(partial_hi[lane + stride], partial_lo[lane + stride]),
            );
            partial_hi[lane] = combined.hi;
            partial_lo[lane] = combined.lo;
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) {
        output_energy[group.y * groups.x + group.x] = vec2<f32>(partial_hi[0], partial_lo[0]);
    }
}
