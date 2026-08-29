// Canonical direct WGSL source: gxtb_h1_binary_field_main.wgsl
// Separately named released-binary g-xTB static-H1 field kernel.
// Host-prepared CSR adjacency preserves pair/image ownership and reduction order.

const ERF_P: f32 = 0.3275911;
const ERF_A1: f32 = 0.254829592;
const ERF_A2: f32 = -0.284496736;
const ERF_A3: f32 = 1.421413741;
const ERF_A4: f32 = -1.453152027;
const ERF_A5: f32 = 1.061405429;

struct H1FieldParams {
    atom_count: u32,
    term_count: u32,
    reserved0: u32,
    reserved1: u32,
    steepness: f32,
    reserved2: f32,
    reserved3: f32,
    reserved4: f32,
};

struct H1FieldTerm {
    // displacement xyz, pair scale
    displacement_scale: vec4<f32>,
    // reference distance, destination sign, reserved, reserved
    reference_sign: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: H1FieldParams;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> terms: array<H1FieldTerm>;
@group(0) @binding(3) var<storage, read_write> field: array<vec4<f32>>;

fn portable_erf(value: f32) -> f32 {
    let magnitude = abs(value);
    if magnitude == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (
        ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5)))
    );
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    if value < 0.0 {
        return -result;
    }
    return result;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_h1_binary_field_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let atom = invocation.x;
    if atom >= params.atom_count {
        return;
    }
    var value = vec3<f32>(0.0);
    var term_index = offsets[atom];
    let end = offsets[atom + 1u];
    while term_index < end {
        let term = terms[term_index];
        let displacement = term.displacement_scale.xyz;
        let distance = sqrt(dot(displacement, displacement));
        let argument = -params.steepness * (distance - term.reference_sign.x);
        let count = 0.5 * (1.0 + portable_erf(argument));
        let signed_prefactor =
            term.reference_sign.y * term.displacement_scale.w * count;
        value = fma(vec3<f32>(signed_prefactor), displacement, value);
        term_index += 1u;
    }
    field[atom] = vec4<f32>(value, 0.0);
}
