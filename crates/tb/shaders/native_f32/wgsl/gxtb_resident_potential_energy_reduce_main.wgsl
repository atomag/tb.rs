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

fn add_ds(lhs: CompensatedF32, rhs: CompensatedF32) -> CompensatedF32 {
    let sum = lhs.hi + rhs.hi;
    let virtual_rhs = sum - lhs.hi;
    let error = (lhs.hi - (sum - virtual_rhs))
        + (rhs.hi - virtual_rhs)
        + lhs.lo
        + rhs.lo;
    let hi = sum + error;
    return make_ds(hi, error - (hi - sum));
}

fn add_scalar(value: CompensatedF32, scalar: f32) -> CompensatedF32 {
    return add_ds(value, make_ds(scalar, 0.0));
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_resident_potential_energy_reduce_main(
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

    var local_sum = make_ds(0.0, 0.0);
    var shell = lane;
    loop {
        if (shell >= shell_count) {
            break;
        }
        let charge = shell_state[shell].x;
        let atom_charge = atom_state[shell_to_atom[shell]].charge_magnet.x;
        let first_energy = charge * (
            static_data[onsite_offset + shell] * first_order_switch(atom_charge)
            + static_data[offsite_offset + shell]);
        local_sum = add_scalar(local_sum, first_energy);

        var second_potential = 0.0;
        for (var source = 0u; source < shell_count; source = source + 1u) {
            second_potential = fma(
                static_data[second_offset + source * shell_count + shell],
                shell_state[source].x,
                second_potential);
        }
        local_sum = add_scalar(local_sum, 0.5 * charge * second_potential);

        if (params.counts.z != 0u) {
            var row_contraction = 0.0;
            for (var source = 0u; source < shell_count; source = source + 1u) {
                row_contraction = fma(
                    static_data[third_tau_offset + shell * shell_count + source],
                    shell_state[source].x,
                    row_contraction);
            }
            let third_energy = static_data[third_gamma_offset + shell]
                * charge * charge * row_contraction / 3.0;
            local_sum = add_scalar(local_sum, third_energy);
        }

        let charge2 = charge * charge;
        local_sum = add_scalar(
            local_sum,
            charge2 * charge2 * static_data[fourth_offset + shell] / 24.0,
        );
        shell = shell + 256u;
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
        output_energy[0] = vec2<f32>(partial_hi[0], partial_lo[0]);
    }
}
