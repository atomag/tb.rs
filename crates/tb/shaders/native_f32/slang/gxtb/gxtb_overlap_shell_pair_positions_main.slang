#include "common/intrinsics.slang"
typedef float FloatArray7[7];
typedef float FloatArray70[70];
typedef float FloatArray30[30];
// Source-backed tblite contracted-Gaussian overlap path through s/p/d/f shells.
// Every workgroup evaluates one directed shell pair and writes directly into a
// disjoint cumulative atom-pair overlap block for resident H0 construction.

static const float SQRT_PI3 = 5.568328;
// pi^(3/2) - SQRT_PI3: the f32 constant alone scales every overlap by 1 - 1.7e-8.
static const float SQRT_PI3_LOW = 9.3084147e-8;

// Device f32 division and sqrt are approximate; one Newton step each keeps
// the Gaussian product prefactors at f32 resolution.

float refined_inverse(float value)
{
    let inverse = 1.0 / value;
    return fma(inverse, fma(-value, inverse, 1.0), inverse);
}

// sqrt(inverse) for inverse = 1 / value.

float refined_root(float inverse, float value)
{
    let root = sqrt(inverse);
    return fma(fma(-root, root, inverse), 0.5 * root * value, root);
}

static const uint MAX_CARTESIAN_VALUES = 100u;

static const FloatArray30 D_TRAFO = FloatArray30(
    0.0, 0.0, 0.0, 1.7320508, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7320508, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.7320508, 0.0, 0.8660254, -0.8660254, 0.0, 0.0, 0.0, 0.0);

static const FloatArray70 F_TRAFO = FloatArray70(
    0.0, -0.7905694, 0.0, 2.3717082, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 3.8729835, 0.0, -0.61237246, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0, 2.4494898, 0.0, 0.0, 0.0, 1.0,
    0.0, -1.5, 0.0, -1.5, 0.0, 0.0, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0, -0.61237246, 0.0, 2.4494898, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 1.9364917, 0.0, -1.9364917, 0.0, 0.0, 0.0, 0.7905694, 0.0, 0.0, 0.0, 0.0,
    -2.3717082, 0.0, 0.0, 0.0, 0.0);

struct OverlapParams
{
    uint shell_count;
    uint pair_count;
    uint primitive_count;
    uint value_count;
    uint ao_shell_count;
    uint naux;
    uint image_count;
    float intcut;
};

struct GaussianShell
{
    // primitive offset, primitive count, angular momentum, atom index
    uint4 offset_count_angular_reserved;
};

struct GaussianPrimitive
{
    // exponent, contraction coefficient, local coefficient derivative, reserved
    float4 exponent_coefficient;
};

[[vk::binding(0, 0)]] ConstantBuffer<OverlapParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<GaussianShell> shells;
[[vk::binding(2, 0)]] StructuredBuffer<GaussianPrimitive> primitives;
[[vk::binding(3, 0)]] StructuredBuffer<uint> shell_offsets;
[[vk::binding(4, 0)]] StructuredBuffer<float4> periodic_data;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> overlap_values;
[[vk::binding(6, 0)]] StructuredBuffer<float4> images;

#include "common/periodic_geometry.slang"

float3 projector_displacement(uint row, uint col)
{
    // Only the finite resident producer marks the central image and supplies both coordinate words.
    if (images[0].w == 1.0)
    {
        let parts = periodic_displacement(row, col, 0u);
        return parts[0] + parts[1];
    }
    return periodic_data[col].xyz - periodic_data[row].xyz;
}

groupshared float cartesian_overlap[100];
groupshared bool workgroup_pair_active;

uint cartesian_count(uint angular)
{
    return (angular + 1u) * (angular + 2u) / 2u;
}

uint spherical_count(uint angular)
{
    return 2u * angular + 1u;
}

uint3 cartesian_exponents(uint angular, uint index)
{
    if (angular == 0u)
    {
        return uint3(0u, 0u, 0u);
    }
    if (angular == 1u)
    {
        if (index == 0u)
        {
            return uint3(0u, 1u, 0u);
        }
        if (index == 1u)
        {
            return uint3(0u, 0u, 1u);
        }
        return uint3(1u, 0u, 0u);
    }
    if (angular == 2u)
    {
        if (index == 0u)
        {
            return uint3(2u, 0u, 0u);
        }
        if (index == 1u)
        {
            return uint3(0u, 2u, 0u);
        }
        if (index == 2u)
        {
            return uint3(0u, 0u, 2u);
        }
        if (index == 3u)
        {
            return uint3(1u, 1u, 0u);
        }
        if (index == 4u)
        {
            return uint3(1u, 0u, 1u);
        }
        return uint3(0u, 1u, 1u);
    }
    if (index == 0u)
    {
        return uint3(3u, 0u, 0u);
    }
    if (index == 1u)
    {
        return uint3(0u, 3u, 0u);
    }
    if (index == 2u)
    {
        return uint3(0u, 0u, 3u);
    }
    if (index == 3u)
    {
        return uint3(2u, 1u, 0u);
    }
    if (index == 4u)
    {
        return uint3(2u, 0u, 1u);
    }
    if (index == 5u)
    {
        return uint3(1u, 2u, 0u);
    }
    if (index == 6u)
    {
        return uint3(0u, 2u, 1u);
    }
    if (index == 7u)
    {
        return uint3(1u, 0u, 2u);
    }
    if (index == 8u)
    {
        return uint3(0u, 1u, 2u);
    }
    return uint3(1u, 1u, 1u);
}

float transform_coefficient(uint angular, uint spherical, uint cartesian)
{
    if (angular <= 1u)
    {
        return select(spherical == cartesian, 1.0, 0.0);
    }
    if (angular == 2u)
    {
        return D_TRAFO[spherical * 6u + cartesian];
    }
    return F_TRAFO[spherical * 10u + cartesian];
}

float binomial(uint degree, uint index)
{
    if (degree == 0u)
    {
        return select(index == 0u, 1.0, 0.0);
    }
    if (degree == 1u)
    {
        return select(index <= 1u, 1.0, 0.0);
    }
    if (degree == 2u)
    {
        if (index == 1u)
        {
            return 2.0;
        }
        return select(index == 0u || index == 2u, 1.0, 0.0);
    }
    if (index == 1u || index == 2u)
    {
        return 3.0;
    }
    return select(index == 0u || index == 3u, 1.0, 0.0);
}

float powi_small(float value, uint exponent)
{
    if (exponent == 0u)
    {
        return 1.0;
    }
    if (exponent == 1u)
    {
        return value;
    }
    if (exponent == 2u)
    {
        return value * value;
    }
    return value * value * value;
}

float overlap_1d(uint moment, float half_inverse)
{
    if ((moment & 1u) == 1u)
    {
        return 0.0;
    }
    if (moment == 0u)
    {
        return 1.0;
    }
    if (moment == 2u)
    {
        return half_inverse;
    }
    if (moment == 4u)
    {
        return 3.0 * half_inverse * half_inverse;
    }
    return 15.0 * half_inverse * half_inverse * half_inverse;
}

float one_dim_overlap(uint li, uint lj, float rpi, float rpj, float half_inverse)
{
    float product[7] = {};
    var clear = 0u;
    while (clear < 7u)
    {
        product[clear] = 0.0;
        clear += 1u;
    }
    var ki = 0u;
    while (ki <= li)
    {
        let coefficient_i = binomial(li, ki) * powi_small(rpi, li - ki);
        var kj = 0u;
        while (kj <= lj)
        {
            let coefficient_j = binomial(lj, kj) * powi_small(rpj, lj - kj);
            product[ki + kj] = fma(coefficient_i, coefficient_j, product[ki + kj]);
            kj += 1u;
        }
        ki += 1u;
    }
    var overlap = 0.0;
    var moment = 0u;
    while (moment <= li + lj)
    {
        overlap = fma(product[moment], overlap_1d(moment, half_inverse), overlap);
        moment += 1u;
    }
    return overlap;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_overlap_shell_pair_positions_main(uint3 workgroup_id : SV_GroupID,
                                            uint local_index : SV_GroupIndex)
{
    let pair_index = workgroup_id.x + workgroup_id.y * 65535u;
    if (pair_index >= params.pair_count)
    {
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

    if (local_index == 0u)
    {
        var pair_is_active = false;
        let base_displacement = projector_displacement(row_shell.w, col_shell.w);
        for (var image = 0u; image < params.image_count; image += 1u)
        {
            let displacement = base_displacement + images[image].xyz;
            let r2 = dot(displacement, displacement);
            var ip = 0u;
            while (ip < col_shell.y)
            {
                let ai = primitives[col_shell.x + ip].exponent_coefficient.x;
                var jp = 0u;
                while (jp < row_shell.y)
                {
                    let aj = primitives[row_shell.x + jp].exponent_coefficient.x;
                    let estimate = ai * aj * r2 / (ai + aj);
                    if (estimate <= params.intcut)
                    {
                        pair_is_active = true;
                        break;
                    }
                    jp += 1u;
                }
                if (pair_is_active)
                {
                    break;
                }
                ip += 1u;
            }
            if (pair_is_active)
            {
                break;
            }
        }
        workgroup_pair_active = pair_is_active;
    }
    before_uniform_load();
    if (!uniform_load(workgroup_pair_active))
    {
        var zero_elem = local_index;
        while (zero_elem < output_count)
        {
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
    while (clear < MAX_CARTESIAN_VALUES)
    {
        cartesian_overlap[clear] = 0.0;
        clear += 64u;
    }
    GroupMemoryBarrierWithGroupSync();

    var element = local_index;
    while (element < cart_count)
    {
        let cart_row = element / cart_cols;
        let cart_col = element - cart_row * cart_cols;
        let lj = cartesian_exponents(row_shell.z, cart_row);
        let li = cartesian_exponents(col_shell.z, cart_col);
        var value = 0.0;
        let base_displacement = projector_displacement(row_shell.w, col_shell.w);
        for (var image = 0u; image < params.image_count; image += 1u)
        {
            let displacement = base_displacement + images[image].xyz;
            let r2 = dot(displacement, displacement);
            var ip = 0u;
            while (ip < col_shell.y)
            {
                let primitive_i = primitives[col_shell.x + ip].exponent_coefficient;
                var jp = 0u;
                while (jp < row_shell.y)
                {
                    let primitive_j = primitives[row_shell.x + jp].exponent_coefficient;
                    let exponent_sum = primitive_i.x + primitive_j.x;
                    let inverse_sum = refined_inverse(exponent_sum);
                    let estimate = primitive_i.x * primitive_j.x * r2 * inverse_sum;
                    if (estimate <= params.intcut)
                    {
                        let root_inverse = refined_root(inverse_sum, exponent_sum);
                        let half_inverse = 0.5 * inverse_sum;
                        let radial = exp(-estimate) * root_inverse * root_inverse * root_inverse;
                        let prefactor = fma(radial, SQRT_PI3_LOW, radial * SQRT_PI3);
                        let rpi = -displacement * (primitive_j.x * inverse_sum);
                        let rpj = displacement * (primitive_i.x * inverse_sum);
                        let sx = one_dim_overlap(li.x, lj.x, rpi.x, rpj.x, half_inverse);
                        let sy = one_dim_overlap(li.y, lj.y, rpi.y, rpj.y, half_inverse);
                        let sz = one_dim_overlap(li.z, lj.z, rpi.z, rpj.z, half_inverse);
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
    GroupMemoryBarrierWithGroupSync();

    element = local_index;
    while (element < output_count)
    {
        let row = element / cols;
        let col = element - row * cols;
        var value = 0.0;
        var cart_row = 0u;
        while (cart_row < cart_rows)
        {
            let row_scale = transform_coefficient(row_shell.z, row, cart_row);
            var cart_col = 0u;
            while (cart_col < cart_cols)
            {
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
