// Canonical direct WGSL source: gxtb_scf_shell_potential_resident_main.wgsl
// One invocation owns one shell and evaluates all charge/spin potentials in
// the released contribution order before adding CPU and AES residual terms.

struct ShellParams {
    counts: vec4<u32>,
    offsets0: vec4<u32>,
    offsets1: vec4<u32>,
    switch_values: vec4<f32>,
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

@group(0) @binding(0) var<uniform> params: ShellParams;
@group(0) @binding(1) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> atom_state: array<AtomMullikenState>;
@group(0) @binding(3) var<storage, read> shell_to_atom: array<u32>;
@group(0) @binding(4) var<storage, read> static_data: array<f32>;
@group(0) @binding(5) var<storage, read> cpu_shell: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> aes_scalar: array<f32>;
@group(0) @binding(7) var<storage, read_write> packed_shell: array<vec4<f32>>;
// Combined charge-dependent repulsion and D4 atom energy/potential.
@group(0) @binding(8) var<storage, read> repulsion_atom: array<vec2<f32>>;

const ERF_P: f32 = 0.32759109139442444;
const ERF_A1: f32 = 0.25482958555221558;
const ERF_A2: f32 = -0.2844967246055603;
const ERF_A3: f32 = 1.42141377925872803;
const ERF_A4: f32 = -1.45315206050872803;
const ERF_A5: f32 = 1.06140542030334473;

fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if magnitude == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let result = 1.0 - t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))))
        * exp(-magnitude * magnitude);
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

fn portable_erf_derivative(value: f32) -> f32 {
    let magnitude = abs(value);
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    return exp(-magnitude * magnitude) * (
        2.0 * magnitude * (
            t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5)))))
        + ERF_P * (t * t) * (
            ERF_A1 + t * (
                -0.56899344921112061 + t * (
                    4.26424121856689453 + t * (
                        -5.81260824203491211 + t * 5.0 * ERF_A5)))));
}

fn first_order_switch_derivative(charge: f32) -> f32 {
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    return params.switch_values.w * params.switch_values.z * x * (
        portable_erf_derivative((charge - offset) * x)
        + portable_erf_derivative((charge + offset) * x));
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_scf_shell_potential_resident_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shell = gid.x;
    let shell_count = params.counts.x;
    if shell >= shell_count {
        return;
    }

    let atom = shell_to_atom[shell];
    let charge = shell_state[shell].x;
    let atom_charge = atom_state[atom].charge_magnet.x;
    let onsite_offset = params.offsets0.x;
    let offsite_offset = params.offsets0.y;
    let second_offset = params.offsets0.z;
    let third_gamma_offset = params.offsets0.w;
    let third_tau_offset = params.offsets1.x;
    let fourth_offset = params.offsets1.y;
    let spin_offset = params.offsets1.z;

    let onsite = static_data[onsite_offset + shell];
    var charge_potential = onsite * first_order_switch(atom_charge)
        + static_data[offsite_offset + shell];

    let switch_derivative = first_order_switch_derivative(atom_charge);
    var atom_potential = 0.0;
    for (var source = 0u; source < shell_count; source = source + 1u) {
        if shell_to_atom[source] == atom {
            atom_potential = fma(
                static_data[onsite_offset + source] * shell_state[source].x,
                switch_derivative,
                atom_potential);
        }
    }
    charge_potential = charge_potential + atom_potential;

    var second_potential = 0.0;
    for (var source = 0u; source < shell_count; source = source + 1u) {
        second_potential = fma(
            static_data[second_offset + source * shell_count + shell],
            shell_state[source].x,
            second_potential);
    }
    charge_potential = charge_potential + second_potential;

    let charge2 = charge * charge;
    let fourth_potential = charge2 * charge
        * static_data[fourth_offset + shell] / 6.0;
    charge_potential = charge_potential + fourth_potential;

    if params.counts.z != 0u {
        var row_contraction = 0.0;
        var transpose_contraction = 0.0;
        for (var source = 0u; source < shell_count; source = source + 1u) {
            let source_charge = shell_state[source].x;
            row_contraction = fma(
                static_data[third_tau_offset + shell * shell_count + source],
                source_charge,
                row_contraction);
            transpose_contraction = fma(
                static_data[third_tau_offset + source * shell_count + shell],
                static_data[third_gamma_offset + source]
                    * source_charge * source_charge,
                transpose_contraction);
        }
        let third_potential = (
            2.0 * charge * static_data[third_gamma_offset + shell] * row_contraction
            + transpose_contraction) / 3.0;
        charge_potential = charge_potential + third_potential;
    }

    var magnet_potential = 0.0;
    if params.counts.w != 0u {
        for (var source = 0u; source < shell_count; source = source + 1u) {
            if shell_to_atom[source] == atom {
                magnet_potential = fma(
                    shell_state[source].y,
                    static_data[spin_offset + source * shell_count + shell],
                    magnet_potential);
            }
        }
    }

    let residual = cpu_shell[shell];
    packed_shell[shell] = vec4<f32>(
        residual.x + charge_potential + aes_scalar[atom] + repulsion_atom[atom].y,
        residual.y + magnet_potential,
        0.0,
        0.0);
}
