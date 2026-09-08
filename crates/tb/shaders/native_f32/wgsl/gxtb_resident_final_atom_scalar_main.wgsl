// Canonical direct WGSL source: gxtb_resident_final_atom_scalar_main.wgsl
// Materialize vat from the accepted populations, using the atom contribution
// in gxtb_scf_shell_potential_resident_main. This terminal-only dispatch leaves
// the recurrence kernel unchanged (tblite scf/potential.f90:add_vat_to_vsh).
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
@group(0) @binding(5) var<storage, read> aes_scalar: array<f32>;
@group(0) @binding(6) var<storage, read> repulsion_atom: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> atom_scalar: array<f32>;

const ERF_P: f32 = 0.32759109139442444;
const ERF_A1: f32 = 0.25482958555221558;
const ERF_A2: f32 = -0.2844967246055603;
const ERF_A3: f32 = 1.42141377925872803;
const ERF_A4: f32 = -1.45315206050872803;
const ERF_A5: f32 = 1.06140542030334473;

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

@compute @workgroup_size(64)
fn gxtb_resident_final_atom_scalar_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let atom = gid.x;
    if atom >= params.counts.y {
        return;
    }
    let charge = atom_state[atom].charge_magnet.x;
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    let derivative = params.switch_values.w * params.switch_values.z * x * (
        portable_erf_derivative((charge - offset) * x)
        + portable_erf_derivative((charge + offset) * x));
    var value = 0.0;
    for (var shell = 0u; shell < params.counts.x; shell = shell + 1u) {
        if shell_to_atom[shell] == atom {
            value = fma(static_data[params.offsets0.x + shell] * shell_state[shell].x,
                derivative, value);
        }
    }
    atom_scalar[atom] = value + aes_scalar[atom] + repulsion_atom[atom].y;
}
