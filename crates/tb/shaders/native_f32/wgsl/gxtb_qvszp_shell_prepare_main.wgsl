// Canonical direct WGSL source: gxtb_qvszp_shell_prepare_main.wgsl
// g-xTB SI Sec. 1.2, Eqs. 26-28, with the source/binary q-vSZP quadratic sign
// and guarded square-root convention retained explicitly.
// The shell callback evaluates its contracted self-overlap, N=S^-1/2,
// dN/dq_eff, normalized primitive coefficients, and their q_eff derivatives.

const CN_SQRT_EPS: f32 = 1.0e-12;
const CN_SQRT_SHIFT: f32 = 1.0e-6;
const SQRT_PI3: f32 = 5.568328;
const DFACT: array<f32, 4> = array<f32, 4>(1.0, 1.0, 3.0, 15.0);

struct QvszpParams {
    atom_count: u32,
    shell_count: u32,
    primitive_count: u32,
    reserved0: u32,
};

struct QvszpAtom {
    // q, CN, q_EEQBC, reserved
    charge_cn: vec4<f32>,
    // k0, k1, k2, k3
    parameters: vec4<f32>,
};

struct QvszpShell {
    // primitive offset, primitive count, angular momentum, atom index
    offset_count_angular_atom: vec4<u32>,
};

struct QvszpPrimitive {
    // exponent, base coefficient, charge coefficient, reserved
    exponent_coefficients: vec4<f32>,
};

struct QvszpShellOutput {
    // q_eff, self-overlap, normalization, normalization derivative
    state: vec4<f32>,
};

struct QvszpPrimitiveOutput {
    // exponent, normalized coefficient, q_eff derivative, reserved
    exponent_coefficient_derivative: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: QvszpParams;
@group(0) @binding(1) var<storage, read> atoms: array<QvszpAtom>;
@group(0) @binding(2) var<storage, read> shells: array<QvszpShell>;
@group(0) @binding(3) var<storage, read> primitives: array<QvszpPrimitive>;
@group(0) @binding(4) var<storage, read_write> shell_output: array<QvszpShellOutput>;
@group(0) @binding(5) var<storage, read_write> primitive_output: array<QvszpPrimitiveOutput>;

fn effective_charge(atom: QvszpAtom) -> f32 {
    let q = atom.charge_cn.x;
    let cn = atom.charge_cn.y;
    let q_eeqbc = atom.charge_cn.z;
    let k = atom.parameters;
    return k.x * (q - k.y * q * q)
        + k.z * (sqrt(cn + CN_SQRT_EPS) - CN_SQRT_SHIFT)
        + k.w * cn * q_eeqbc;
}

fn primitive_self_overlap(angular: u32, exponent_i: f32, exponent_j: f32) -> f32 {
    let exponent_sum = exponent_i + exponent_j;
    return DFACT[angular] * SQRT_PI3
        / (pow(2.0, f32(angular)) * pow(exponent_sum, f32(angular) + 1.5));
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_qvszp_shell_prepare_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let shell_index = invocation.x;
    if shell_index >= params.shell_count {
        return;
    }
    let shell = shells[shell_index].offset_count_angular_atom;
    let offset = shell.x;
    let count = shell.y;
    let angular = shell.z;
    let q_eff = effective_charge(atoms[shell.w]);

    var self_overlap = 0.0;
    var overlap_derivative = 0.0;
    var i = 0u;
    while i < count {
        let primitive_i = primitives[offset + i].exponent_coefficients;
        let coefficient_i = fma(primitive_i.z, q_eff, primitive_i.y);
        var j = 0u;
        while j < count {
            let primitive_j = primitives[offset + j].exponent_coefficients;
            let coefficient_j = fma(primitive_j.z, q_eff, primitive_j.y);
            let overlap = primitive_self_overlap(angular, primitive_i.x, primitive_j.x);
            self_overlap = fma(coefficient_i * coefficient_j, overlap, self_overlap);
            let derivative = primitive_i.z * coefficient_j + coefficient_i * primitive_j.z;
            overlap_derivative = fma(derivative, overlap, overlap_derivative);
            j += 1u;
        }
        i += 1u;
    }

    let normalization = inverseSqrt(self_overlap);
    let normalization_derivative =
        -0.5 * overlap_derivative * normalization / self_overlap;
    shell_output[shell_index].state = vec4<f32>(
        q_eff,
        self_overlap,
        normalization,
        normalization_derivative,
    );

    i = 0u;
    while i < count {
        let primitive = primitives[offset + i].exponent_coefficients;
        let unnormalized = fma(primitive.z, q_eff, primitive.y);
        let coefficient = normalization * unnormalized;
        let derivative = fma(
            normalization_derivative,
            unnormalized,
            normalization * primitive.z,
        );
        primitive_output[offset + i].exponent_coefficient_derivative =
            vec4<f32>(primitive.x, coefficient, derivative, 0.0);
        i += 1u;
    }
}
