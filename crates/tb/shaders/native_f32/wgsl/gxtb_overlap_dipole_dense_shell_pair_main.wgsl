// Canonical direct WGSL source: gxtb_overlap_dipole_dense_shell_pair_main.wgsl
// Normal q-vSZP overlap and column-origin multipole integrals for H1 and SCF.
// Every ordered shell pair writes one disjoint rectangle in the dense AO planes.

const SQRT_PI3: f32 = 5.568328;
const MAX_CARTESIAN_VALUES: u32 = 100u;

const D_TRAFO: array<f32, 30> = array<f32, 30>(
    0.0, 0.0, 0.0, 1.7320508, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 1.7320508,
    -0.5, -0.5, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.7320508, 0.0,
    0.8660254, -0.8660254, 0.0, 0.0, 0.0, 0.0,
);

const F_TRAFO: array<f32, 70> = array<f32, 70>(
    0.0, -0.7905694, 0.0, 2.3717082, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.8729835,
    0.0, -0.61237246, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0, 2.4494898, 0.0,
    0.0, 0.0, 1.0, 0.0, -1.5, 0.0, -1.5, 0.0, 0.0, 0.0,
    -0.61237246, 0.0, 0.0, 0.0, 0.0, -0.61237246, 0.0, 2.4494898, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.9364917, 0.0, -1.9364917, 0.0, 0.0, 0.0,
    0.7905694, 0.0, 0.0, 0.0, 0.0, -2.3717082, 0.0, 0.0, 0.0, 0.0,
);

struct OverlapDipoleParams {
    shell_count: u32,
    pair_count: u32,
    primitive_count: u32,
    nao: u32,
};

struct GaussianShell {
    // primitive offset, primitive count, angular momentum, atom index/reserved
    offset_count_angular_reserved: vec4<u32>,
};

struct GaussianPrimitive {
    // exponent, contraction coefficient, derivative/reserved, reserved
    exponent_coefficient: vec4<f32>,
};

struct OverlapDipolePair {
    // row shell, column shell, reserved, reserved
    shell_indices_reserved: vec4<u32>,
    // global row AO start, global column AO start, reserved, reserved
    dense_target: vec4<u32>,
    // displacement xyz = R_col - R_row, integral screening exponent
    displacement_intcut: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OverlapDipoleParams;
@group(0) @binding(1) var<storage, read> shells: array<GaussianShell>;
@group(0) @binding(2) var<storage, read> primitives: array<GaussianPrimitive>;
@group(0) @binding(3) var<storage, read> pairs: array<OverlapDipolePair>;
@group(0) @binding(4) var<storage, read_write> dense_overlap: array<f32>;
@group(0) @binding(5) var<storage, read_write> dense_dipole: array<vec4<f32>>;

struct AoIntegral {
    overlap_and_pad: vec4<f32>,
    dipole: vec4<f32>,
    quadrupole0: vec4<f32>,
    quadrupole1: vec4<f32>,
};
@group(0) @binding(6) var<storage, read_write> dense_integrals: array<AoIntegral>;

var<workgroup> cartesian: array<vec4<f32>, 100>;
var<workgroup> cartesian_q0: array<vec4<f32>, 100>;
var<workgroup> cartesian_q1: array<vec2<f32>, 100>;

fn cartesian_count(angular: u32) -> u32 {
    return (angular + 1u) * (angular + 2u) / 2u;
}

fn spherical_count(angular: u32) -> u32 {
    return 2u * angular + 1u;
}

fn cartesian_exponents(angular: u32, index: u32) -> vec3<u32> {
    if angular == 0u {
        return vec3<u32>(0u, 0u, 0u);
    }
    if angular == 1u {
        if index == 0u { return vec3<u32>(0u, 1u, 0u); }
        if index == 1u { return vec3<u32>(0u, 0u, 1u); }
        return vec3<u32>(1u, 0u, 0u);
    }
    if angular == 2u {
        if index == 0u { return vec3<u32>(2u, 0u, 0u); }
        if index == 1u { return vec3<u32>(0u, 2u, 0u); }
        if index == 2u { return vec3<u32>(0u, 0u, 2u); }
        if index == 3u { return vec3<u32>(1u, 1u, 0u); }
        if index == 4u { return vec3<u32>(1u, 0u, 1u); }
        return vec3<u32>(0u, 1u, 1u);
    }
    if index == 0u { return vec3<u32>(3u, 0u, 0u); }
    if index == 1u { return vec3<u32>(0u, 3u, 0u); }
    if index == 2u { return vec3<u32>(0u, 0u, 3u); }
    if index == 3u { return vec3<u32>(2u, 1u, 0u); }
    if index == 4u { return vec3<u32>(2u, 0u, 1u); }
    if index == 5u { return vec3<u32>(1u, 2u, 0u); }
    if index == 6u { return vec3<u32>(0u, 2u, 1u); }
    if index == 7u { return vec3<u32>(1u, 0u, 2u); }
    if index == 8u { return vec3<u32>(0u, 1u, 2u); }
    return vec3<u32>(1u, 1u, 1u);
}

fn transform_coefficient(angular: u32, spherical: u32, cart_index: u32) -> f32 {
    if angular <= 1u {
        return select(0.0, 1.0, spherical == cart_index);
    }
    if angular == 2u {
        return D_TRAFO[spherical * 6u + cart_index];
    }
    return F_TRAFO[spherical * 10u + cart_index];
}

fn binomial(degree: u32, index: u32) -> f32 {
    if degree == 0u { return select(0.0, 1.0, index == 0u); }
    if degree == 1u { return select(0.0, 1.0, index <= 1u); }
    if degree == 2u {
        if index == 1u { return 2.0; }
        return select(0.0, 1.0, index == 0u || index == 2u);
    }
    if index == 1u || index == 2u { return 3.0; }
    return select(0.0, 1.0, index == 0u || index == 3u);
}

fn powi_small(value: f32, exponent: u32) -> f32 {
    if exponent == 0u { return 1.0; }
    if exponent == 1u { return value; }
    if exponent == 2u { return value * value; }
    return value * value * value;
}

fn overlap_1d(moment: u32, exponent_sum: f32) -> f32 {
    if (moment & 1u) == 1u { return 0.0; }
    let half_inverse = 0.5 / exponent_sum;
    if moment == 0u { return 1.0; }
    if moment == 2u { return half_inverse; }
    if moment == 4u { return 3.0 * half_inverse * half_inverse; }
    if moment == 6u { return 15.0 * half_inverse * half_inverse * half_inverse; }
    let square = half_inverse * half_inverse;
    return 105.0 * square * square;
}

fn one_dim_moments(
    li: u32,
    lj: u32,
    rpi: f32,
    rpj: f32,
    exponent_sum: f32,
) -> vec3<f32> {
    var product: array<f32, 7>;
    var clear = 0u;
    while clear < 7u {
        product[clear] = 0.0;
        clear += 1u;
    }
    var ki = 0u;
    while ki <= li {
        let coefficient_i = binomial(li, ki) * powi_small(rpi, li - ki);
        var kj = 0u;
        while kj <= lj {
            let coefficient_j = binomial(lj, kj) * powi_small(rpj, lj - kj);
            product[ki + kj] = fma(coefficient_i, coefficient_j, product[ki + kj]);
            kj += 1u;
        }
        ki += 1u;
    }
    var moments = vec3<f32>(0.0);
    var moment = 0u;
    while moment <= li + lj {
        let coefficient = product[moment];
        moments.x = fma(coefficient, overlap_1d(moment, exponent_sum), moments.x);
        moments.y = fma(coefficient, overlap_1d(moment + 1u, exponent_sum), moments.y);
        moments.z = fma(coefficient, overlap_1d(moment + 2u, exponent_sum), moments.z);
        moment += 1u;
    }
    return moments;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_overlap_dipole_dense_shell_pair_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let pair_index = workgroup_id.x + workgroup_id.y * 65535u;
    if pair_index >= params.pair_count {
        return;
    }
    let pair = pairs[pair_index];
    let row_shell = shells[pair.shell_indices_reserved.x].offset_count_angular_reserved;
    let col_shell = shells[pair.shell_indices_reserved.y].offset_count_angular_reserved;
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let cart_count = cart_rows * cart_cols;

    var clear = local_index;
    while clear < MAX_CARTESIAN_VALUES {
        cartesian[clear] = vec4<f32>(0.0);
        cartesian_q0[clear] = vec4<f32>(0.0);
        cartesian_q1[clear] = vec2<f32>(0.0);
        clear += 64u;
    }
    workgroupBarrier();

    var element = local_index;
    while element < cart_count {
        let cart_row = element / cart_cols;
        let cart_col = element - cart_row * cart_cols;
        let lj = cartesian_exponents(row_shell.z, cart_row);
        let li = cartesian_exponents(col_shell.z, cart_col);
        let displacement = pair.displacement_intcut.xyz;
        let r2 = dot(displacement, displacement);
        var sum = vec4<f32>(0.0);
        var q0 = vec4<f32>(0.0);
        var q1 = vec2<f32>(0.0);

        var ip = 0u;
        while ip < col_shell.y {
            let primitive_i = primitives[col_shell.x + ip].exponent_coefficient;
            var jp = 0u;
            while jp < row_shell.y {
                let primitive_j = primitives[row_shell.x + jp].exponent_coefficient;
                let exponent_sum = primitive_i.x + primitive_j.x;
                let inverse_sum = 1.0 / exponent_sum;
                let estimate = primitive_i.x * primitive_j.x * r2 * inverse_sum;
                if estimate <= pair.displacement_intcut.w {
                    let root_inverse = sqrt(inverse_sum);
                    let prefactor = exp(-estimate) * SQRT_PI3
                        * root_inverse * root_inverse * root_inverse;
                    let rpi = -displacement * (primitive_j.x * inverse_sum);
                    let rpj = displacement * (primitive_i.x * inverse_sum);
                    let mx = one_dim_moments(li.x, lj.x, rpi.x, rpj.x, exponent_sum);
                    let my = one_dim_moments(li.y, lj.y, rpi.y, rpj.y, exponent_sum);
                    let mz = one_dim_moments(li.z, lj.z, rpi.z, rpj.z, exponent_sum);
                    let scale = primitive_i.y * primitive_j.y * prefactor;
                    let overlap = mx.x * my.x * mz.x;
                    let dipole = vec3<f32>(
                        (mx.y + rpi.x * mx.x) * my.x * mz.x,
                        mx.x * (my.y + rpi.y * my.x) * mz.x,
                        mx.x * my.x * (mz.y + rpi.z * mz.x),
                    );
                    sum = fma(vec4<f32>(scale), vec4<f32>(overlap, dipole), sum);
                    let d = vec3<f32>(mx.y, my.y, mz.y) + rpi * vec3<f32>(mx.x, my.x, mz.x);
                    let q = vec3<f32>(mx.z, my.z, mz.z)
                        + 2.0 * rpi * vec3<f32>(mx.y, my.y, mz.y)
                        + rpi * rpi * vec3<f32>(mx.x, my.x, mz.x);
                    q0 = fma(vec4<f32>(scale), vec4<f32>(
                        q.x * my.x * mz.x, d.x * d.y * mz.x,
                        d.x * my.x * d.z, mx.x * q.y * mz.x), q0);
                    q1 = fma(vec2<f32>(scale), vec2<f32>(mx.x * d.y * d.z, mx.x * my.x * q.z), q1);
                }
                jp += 1u;
            }
            ip += 1u;
        }
        cartesian[element] = sum;
        cartesian_q0[element] = q0;
        cartesian_q1[element] = q1;
        element += 64u;
    }
    workgroupBarrier();

    let rows = spherical_count(row_shell.z);
    let cols = spherical_count(col_shell.z);
    let output_count = rows * cols;
    element = local_index;
    while element < output_count {
        let row = element / cols;
        let col = element - row * cols;
        var sum = vec4<f32>(0.0);
        var q0 = vec4<f32>(0.0);
        var q1 = vec2<f32>(0.0);
        var cart_row = 0u;
        while cart_row < cart_rows {
            let row_scale = transform_coefficient(row_shell.z, row, cart_row);
            var cart_col = 0u;
            while cart_col < cart_cols {
                let scale = row_scale * transform_coefficient(col_shell.z, col, cart_col);
                sum = fma(
                    vec4<f32>(scale),
                    cartesian[cart_row * cart_cols + cart_col],
                    sum,
                );
                q0 = fma(vec4<f32>(scale), cartesian_q0[cart_row * cart_cols + cart_col], q0);
                q1 = fma(vec2<f32>(scale), cartesian_q1[cart_row * cart_cols + cart_col], q1);
                cart_col += 1u;
            }
            cart_row += 1u;
        }
        let target_row = pair.dense_target.x + row;
        let target_col = pair.dense_target.y + col;
        if target_row < params.nao && target_col < params.nao {
            let target_index = target_row * params.nao + target_col;
            dense_overlap[target_index] = sum.x;
            dense_dipole[target_index] = vec4<f32>(sum.yzw, 0.0);
            // Match integral::multipole::apply_traceless_cartesian_projection.
            let half_trace = 0.5 * (q0.x + q0.w + q1.y);
            dense_integrals[target_index].overlap_and_pad = vec4<f32>(sum.x, 0.0, 0.0, 0.0);
            dense_integrals[target_index].dipole = vec4<f32>(sum.yzw, 0.0);
            dense_integrals[target_index].quadrupole0 = 1.5 * q0 - vec4<f32>(half_trace, 0.0, 0.0, half_trace);
            dense_integrals[target_index].quadrupole1 = vec4<f32>(1.5 * q1 - vec2<f32>(0.0, half_trace), 0.0, 0.0);
        }
        element += 64u;
    }
}
