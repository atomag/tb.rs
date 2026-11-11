// Canonical direct WGSL source: gxtb_overlap_shell_pair_positions_main.wgsl
// Source-backed tblite contracted-Gaussian overlap path through s/p/d/f shells.
// Every workgroup evaluates one directed shell pair and writes directly into a
// disjoint cumulative atom-pair overlap block for resident H0 construction.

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

struct OverlapParams {
    shell_count: u32,
    pair_count: u32,
    primitive_count: u32,
    value_count: u32,
    ao_shell_count: u32,
    naux: u32,
    image_count: u32,
    intcut: f32,
};

struct GaussianShell {
    // primitive offset, primitive count, angular momentum, atom index
    offset_count_angular_reserved: vec4<u32>,
};

struct GaussianPrimitive {
    // exponent, contraction coefficient, local coefficient derivative, reserved
    exponent_coefficient: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OverlapParams;
@group(0) @binding(1) var<storage, read> shells: array<GaussianShell>;
@group(0) @binding(2) var<storage, read> primitives: array<GaussianPrimitive>;
@group(0) @binding(3) var<storage, read> shell_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> overlap_values: array<f32>;
@group(0) @binding(6) var<storage, read> images: array<vec4<f32>>;

var<workgroup> cartesian_overlap: array<f32, 100>;
var<workgroup> workgroup_pair_active: bool;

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

fn transform_coefficient(angular: u32, spherical: u32, cartesian: u32) -> f32 {
    if angular <= 1u {
        return select(0.0, 1.0, spherical == cartesian);
    }
    if angular == 2u {
        return D_TRAFO[spherical * 6u + cartesian];
    }
    return F_TRAFO[spherical * 10u + cartesian];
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
    return 15.0 * half_inverse * half_inverse * half_inverse;
}

fn one_dim_overlap(
    li: u32,
    lj: u32,
    rpi: f32,
    rpj: f32,
    exponent_sum: f32,
) -> f32 {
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
    var overlap = 0.0;
    var moment = 0u;
    while moment <= li + lj {
        overlap = fma(product[moment], overlap_1d(moment, exponent_sum), overlap);
        moment += 1u;
    }
    return overlap;
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_overlap_shell_pair_positions_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let pair_index = workgroup_id.x + workgroup_id.y * 65535u;
    if pair_index >= params.pair_count {
        return;
    }
    let projector_index = pair_index / params.ao_shell_count;
    let ao_shell_index = pair_index - projector_index * params.ao_shell_count;
    let col_shell_index = params.ao_shell_count + projector_index;
    let row_shell = shells[ao_shell_index].offset_count_angular_reserved;
    let col_shell = shells[col_shell_index].offset_count_angular_reserved;
    let row_ao_offset = shell_offsets[ao_shell_index];
    let col_aux_offset = shell_offsets[col_shell_index];
    let rows = spherical_count(row_shell.z);
    let cols = spherical_count(col_shell.z);
    let output_count = rows * cols;

    if local_index == 0u {
        var pair_is_active = false;
        let base_displacement = positions[col_shell.w].xyz - positions[row_shell.w].xyz;
        for (var image = 0u; image < params.image_count; image += 1u) {
            let displacement = base_displacement + images[image].xyz;
            let r2 = dot(displacement, displacement);
            var ip = 0u;
            while ip < col_shell.y {
                let ai = primitives[col_shell.x + ip].exponent_coefficient.x;
                var jp = 0u;
                while jp < row_shell.y {
                    let aj = primitives[row_shell.x + jp].exponent_coefficient.x;
                    let estimate = ai * aj * r2 / (ai + aj);
                    if estimate <= params.intcut {
                        pair_is_active = true;
                        break;
                    }
                    jp += 1u;
                }
                if pair_is_active {
                    break;
                }
                ip += 1u;
            }
            if pair_is_active {
                break;
            }
        }
        workgroup_pair_active = pair_is_active;
    }
    if !workgroupUniformLoad(&workgroup_pair_active) {
        var zero_elem = local_index;
        while zero_elem < output_count {
            let r = zero_elem / cols;
            let c = zero_elem - r * cols;
            overlap_values[(row_ao_offset + r) * params.naux + col_aux_offset + c] = 0.0;
            zero_elem += 64u;
        }
        return;
    }

    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let cart_count = cart_rows * cart_cols;

    var clear = local_index;
    while clear < MAX_CARTESIAN_VALUES {
        cartesian_overlap[clear] = 0.0;
        clear += 64u;
    }
    workgroupBarrier();

    var element = local_index;
    while element < cart_count {
        let cart_row = element / cart_cols;
        let cart_col = element - cart_row * cart_cols;
        let lj = cartesian_exponents(row_shell.z, cart_row);
        let li = cartesian_exponents(col_shell.z, cart_col);
        var value = 0.0;
        let base_displacement = positions[col_shell.w].xyz - positions[row_shell.w].xyz;
        for (var image = 0u; image < params.image_count; image += 1u) {
            let displacement = base_displacement + images[image].xyz;
            let r2 = dot(displacement, displacement);
            var ip = 0u;
            while ip < col_shell.y {
                let primitive_i = primitives[col_shell.x + ip].exponent_coefficient;
                var jp = 0u;
                while jp < row_shell.y {
                    let primitive_j = primitives[row_shell.x + jp].exponent_coefficient;
                    let exponent_sum = primitive_i.x + primitive_j.x;
                    let inverse_sum = 1.0 / exponent_sum;
                    let estimate = primitive_i.x * primitive_j.x * r2 * inverse_sum;
                    if estimate <= params.intcut {
                        let root_inverse = sqrt(inverse_sum);
                        let prefactor = exp(-estimate) * SQRT_PI3
                            * root_inverse * root_inverse * root_inverse;
                        let rpi = -displacement * (primitive_j.x * inverse_sum);
                        let rpj = displacement * (primitive_i.x * inverse_sum);
                        let sx = one_dim_overlap(li.x, lj.x, rpi.x, rpj.x, exponent_sum);
                        let sy = one_dim_overlap(li.y, lj.y, rpi.y, rpj.y, exponent_sum);
                        let sz = one_dim_overlap(li.z, lj.z, rpi.z, rpj.z, exponent_sum);
                        let scale = primitive_i.y * primitive_j.y * prefactor;
                        value = fma(scale, sx * sy * sz, value);
                    }
                    jp += 1u;
                }
                ip += 1u;
            }
        }
        cartesian_overlap[element] = value;
        element += 64u;
    }
    workgroupBarrier();

    element = local_index;
    while element < output_count {
        let row = element / cols;
        let col = element - row * cols;
        var value = 0.0;
        var cart_row = 0u;
        while cart_row < cart_rows {
            let row_scale = transform_coefficient(row_shell.z, row, cart_row);
            var cart_col = 0u;
            while cart_col < cart_cols {
                let scale = row_scale * transform_coefficient(col_shell.z, col, cart_col);
                value = fma(scale, cartesian_overlap[cart_row * cart_cols + cart_col], value);
                cart_col += 1u;
            }
            cart_row += 1u;
        }
        let target_row = row_ao_offset + row;
        let target_col = col_aux_offset + col;
        overlap_values[target_row * params.naux + target_col] = value;
        element += 64u;
    }
}
