#include "common/intrinsics.slang"
typedef float3 Float3Array2[2];
typedef float2 Float2Array11[11];
typedef float FloatArray7[7];
typedef float FloatArray10[10];
typedef float FloatArray70[70];
typedef float FloatArray30[30];
// Normal q-vSZP overlap and column-origin multipole integrals for H1 and SCF.
// Every ordered shell pair writes one disjoint rectangle in the dense AO planes.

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

struct OverlapDipoleParams
{
    uint shell_count;
    uint pair_count;
    float intcut;
    uint nao;
};

struct GaussianShell
{
    // primitive offset, primitive count, angular momentum, atom index/reserved
    uint4 offset_count_angular_reserved;
};

struct GaussianPrimitive
{
    // exponent, contraction coefficient, derivative/reserved, reserved
    float4 exponent_coefficient;
};

[[vk::binding(0, 0)]] ConstantBuffer<OverlapDipoleParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<GaussianShell> shells;
[[vk::binding(2, 0)]] StructuredBuffer<GaussianPrimitive> primitives;
// Per-shell starts; each ordered pair is implicit in its workgroup index.
[[vk::binding(3, 0)]] StructuredBuffer<uint> ao_starts;
[[vk::binding(4, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dense_overlap;

struct AoIntegral
{
    float4 overlap_and_pad;
    float4 dipole;
    float4 quadrupole0;
    float4 quadrupole1;
};

[[vk::binding(7, 0)]] RWStructuredBuffer<FloatArray10> dense_integrals;

// Storage has a 40-byte scalar stride; register arithmetic retains its vectors.
FloatArray10 pack_integral(AoIntegral v)
{
    return FloatArray10(v.overlap_and_pad.x, v.dipole.x, v.dipole.y, v.dipole.z, v.quadrupole0.x,
                        v.quadrupole0.y, v.quadrupole0.z, v.quadrupole0.w, v.quadrupole1.x,
                        v.quadrupole1.y);
}

groupshared float4 cartesian[100];
groupshared float4 cartesian_q0[100];
groupshared float2 cartesian_q1[100];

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

float transform_coefficient(uint angular, uint spherical, uint cart_index)
{
    if (angular <= 1u)
    {
        return select(spherical == cart_index, 1.0, 0.0);
    }
    if (angular == 2u)
    {
        return D_TRAFO[spherical * 6u + cart_index];
    }
    return F_TRAFO[spherical * 10u + cart_index];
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
    if (moment == 6u)
    {
        return 15.0 * half_inverse * half_inverse * half_inverse;
    }
    let square = half_inverse * half_inverse;
    return 105.0 * square * square;
}

float3 one_dim_moments(uint li, uint lj, float rpi, float rpj, float half_inverse)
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
    var moments = float3(0.0);
    var moment = 0u;
    while (moment <= li + lj)
    {
        let coefficient = product[moment];
        moments.x = fma(coefficient, overlap_1d(moment, half_inverse), moments.x);
        moments.y = fma(coefficient, overlap_1d(moment + 1u, half_inverse), moments.y);
        moments.z = fma(coefficient, overlap_1d(moment + 2u, half_inverse), moments.z);
        moment += 1u;
    }
    return moments;
}

void evaluate_shell_image(uint4 row_shell, uint4 col_shell, float3 displacement, uint local_index)
{
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let cart_count = cart_rows * cart_cols;

    var clear = local_index;
    while (clear < MAX_CARTESIAN_VALUES)
    {
        cartesian[clear] = float4(0.0);
        cartesian_q0[clear] = float4(0.0);
        cartesian_q1[clear] = float2(0.0);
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
        let r2 = dot(displacement, displacement);
        var sum = float4(0.0);
        var q0 = float4(0.0);
        var q1 = float2(0.0);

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
                    let mx = one_dim_moments(li.x, lj.x, rpi.x, rpj.x, half_inverse);
                    let my = one_dim_moments(li.y, lj.y, rpi.y, rpj.y, half_inverse);
                    let mz = one_dim_moments(li.z, lj.z, rpi.z, rpj.z, half_inverse);
                    let scale = primitive_i.y * primitive_j.y * prefactor;
                    let overlap = mx.x * my.x * mz.x;
                    let dipole =
                        float3((mx.y + rpi.x * mx.x) * my.x * mz.x, mx.x * (my.y + rpi.y * my.x) * mz.x,
                               mx.x * my.x * (mz.y + rpi.z * mz.x));
                    sum = fma(float4(scale), float4(overlap, dipole), sum);
                    let d = float3(mx.y, my.y, mz.y) + rpi * float3(mx.x, my.x, mz.x);
                    let q = float3(mx.z, my.z, mz.z) + 2.0 * rpi * float3(mx.y, my.y, mz.y) +
                            rpi * rpi * float3(mx.x, my.x, mz.x);
                    q0 = fma(
                        float4(scale),
                        float4(q.x * my.x * mz.x, d.x * d.y * mz.x, d.x * my.x * d.z, mx.x * q.y * mz.x),
                        q0);
                    q1 = fma(float2(scale), float2(mx.x * d.y * d.z, mx.x * my.x * q.z), q1);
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
    GroupMemoryBarrierWithGroupSync();
}

AoIntegral spherical_image(uint4 row_shell, uint4 col_shell, uint element)
{
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let cols = spherical_count(col_shell.z);
    let row = element / cols;
    let col = element - row * cols;
    var sum = float4(0.0);
    var q0 = float4(0.0);
    var q1 = float2(0.0);
    var cart_row = 0u;
    while (cart_row < cart_rows)
    {
        let row_scale = transform_coefficient(row_shell.z, row, cart_row);
        var cart_col = 0u;
        while (cart_col < cart_cols)
        {
            let scale = row_scale * transform_coefficient(col_shell.z, col, cart_col);
            sum = fma(float4(scale), cartesian[cart_row * cart_cols + cart_col], sum);
            q0 = fma(float4(scale), cartesian_q0[cart_row * cart_cols + cart_col], q0);
            q1 = fma(float2(scale), cartesian_q1[cart_row * cart_cols + cart_col], q1);
            cart_col += 1u;
        }
        cart_row += 1u;
    }
    // ref/tblite integral/multipole.f90: traceless projection per image.
    let half_trace = 0.5 * (q0.x + q0.w + q1.y);
    return AoIntegral(float4(sum.x, 0.0, 0.0, 0.0), float4(sum.yzw, 0.0),
                      1.5 * q0 - float4(half_trace, 0.0, 0.0, half_trace),
                      float4(1.5 * q1 - float2(0.0, half_trace), 0.0, 0.0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_overlap_dipole_dense_shell_pair_main(uint3 workgroup_id : SV_GroupID, uint lane : SV_GroupIndex)
{
    let pair_index = workgroup_id.x + workgroup_id.y * 65535u;
    if (pair_index >= params.pair_count)
    {
        return;
    }
    let row_index = pair_index / params.shell_count;
    let col_index = pair_index % params.shell_count;
    let row_shell = shells[row_index].offset_count_angular_reserved;
    let col_shell = shells[col_index].offset_count_angular_reserved;
    if (lane == 0u)
    {
        live_integral_tile =
            shell_has_integral_tile(ao_starts[row_index], ao_starts[col_index],
                                    spherical_count(row_shell.z), spherical_count(col_shell.z));
    }
    before_uniform_load();
    if (!uniform_load(live_integral_tile))
    {
        return;
    }

    evaluate_shell_image(row_shell, col_shell, positions[col_shell.w].xyz - positions[row_shell.w].xyz,
                         lane);
    let cols = spherical_count(col_shell.z);
    if (lane < spherical_count(row_shell.z) * cols)
    {
        let row = ao_starts[row_index] + lane / cols;
        let col = ao_starts[col_index] + lane % cols;
        if (row < params.nao && col < params.nao)
        {
            var value = spherical_image(row_shell, col_shell, lane);
            if (row_index == col_index)
            {
                // A normalized shell is orthonormal on its own center. The f32
                // contraction cancels about tenfold and would leave a bias near
                // 1e-7 that is identical for every atom of an element.
                value.overlap_and_pad.x = select(row == col, 1.0, 0.0);
            }
            dense_overlap[row * params.nao + col] = value.overlap_and_pad.x;
            store_integral(row, col, value);
        }
    }
}

// Header, atom fields, twofold positions and unique lattice translations.
// Range headers index image-membership words; selected bits retain canonical order.
[[vk::binding(6, 0)]] StructuredBuffer<float4> periodic_data;
[[vk::binding(8, 0)]] StructuredBuffer<uint> periodic_ranges;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> dense_h1;
[[vk::binding(10, 0)]] StructuredBuffer<float> dense_eht;

uint dense_integrals_length()
{
    uint count, stride;
    dense_integrals.GetDimensions(count, stride);
    return count;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_h0_h1_sum_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    if (index < params.nao * params.nao)
    {
        dense_h1[index] += dense_eht[index];
    }
}

#include "common/periodic_geometry.slang"

// Twofold arithmetic is restricted to the metric-producing overlap. The same
// Gaussian product, screening and spherical transform are evaluated with retained
// low parts; no fitted correction or modified physical tolerance is involved.

float pround(float x)
{
    return asfloat(asuint(x) ^ asuint(periodic_data[0].z));
}

float2 psum(float a, float b)
{
    let high = pround(a + b);
    let back = pround(high - a);
    return float2(high, pround(pround(a - pround(high - back)) + pround(b - back)));
}

float2 padd(float2 a, float2 b)
{
    let s = psum(a.x, b.x);
    return psum(s.x, pround(pround(s.y + a.y) + b.y));
}

float2 pmul(float2 a, float2 b)
{
    let high = pround(a.x * b.x);
    let low = pround(pround(fma(a.x, b.x, -high) + a.x * b.y) + a.y * b.x);
    return psum(high, low);
}

float2 pinv(float2 a)
{
    let high = pround(1.0 / a.x);
    let error = padd(float2(1.0, 0.0), -pmul(a, float2(high, 0.0)));
    return psum(high, pround((error.x + error.y) * high));
}

float2 psqrt(float2 a)
{
    let high = pround(sqrt(a.x));
    return psum(high, pround((fma(-high, high, a.x) + a.y) / (2.0 * high)));
}

static const Float2Array11 P_INV_FACTORIAL = Float2Array11(
    float2(1.0, 0.0), float2(1.0, 0.0), float2(0.5, 0.0), float2(0.1666666716337204, -4.967053879312289e-9),
    float2(0.0416666679084301, -1.2417634698280722e-9), float2(0.008333333767950535, -4.34617203337595e-10),
    float2(0.0013888889225199819, -3.3631094437103215e-11),
    float2(0.00019841270113829523, -2.725596874933456e-12),
    float2(2.4801587642286904e-5, -3.40699609366682e-13),
    float2(2.7557318844628753e-6, 3.793571224297229e-14),
    float2(2.755731998149713e-7, -7.575112209051195e-15));

float2 pexp_negative(float2 a)
{
    let k = int(round(-a.x * 1.4426950408889634));
    if (k < -126)
    {
        return float2(0.0);
    }
    let r = padd(-a, -pmul(float2(float(k), 0.0), float2(0.6931471824645996, -1.9046542121259336e-9)));
    var value = P_INV_FACTORIAL[10];
    for (var j = 9; j >= 0; j -= 1)
    {
        value = padd(pmul(value, r), P_INV_FACTORIAL[uint(j)]);
    }
    let scale = asfloat(uint(k + 127) << 23u);
    return pmul(value, float2(scale, 0.0));
}

float2 ppow(float2 a, uint n)
{
    var value = float2(1.0, 0.0);
    for (var k = 0u; k < n; k += 1u)
    {
        value = pmul(value, a);
    }
    return value;
}

float2 poverlap_1d(uint li, uint lj, float2 rpi, float2 rpj, float2 inv)
{
    var value = float2(0.0);
    for (var i = 0u; i <= li; i += 1u)
    {
        for (var j = 0u; j <= lj; j += 1u)
        {
            let degree = i + j;
            if ((degree & 1u) != 0u)
            {
                continue;
            }
            var moment = float2(1.0, 0.0);
            for (var m = 1u; m < degree; m += 2u)
            {
                moment = pmul(moment, pmul(inv, float2(0.5 * float(m), 0.0)));
            }
            let coefficient = pmul(ppow(rpi, li - i), ppow(rpj, lj - j));
            value = padd(value,
                         pmul(pmul(coefficient, moment), float2(binomial(li, i) * binomial(lj, j), 0.0)));
        }
    }
    return value;
}

groupshared float2 precise_overlap[100];

void evaluate_precise_overlap(uint4 row_shell, uint4 col_shell, Float3Array2 dr, uint lane)
{
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let dx = psum(dr[0].x, dr[1].x);
    let dy = psum(dr[0].y, dr[1].y);
    let dz = psum(dr[0].z, dr[1].z);
    let r2 = padd(padd(pmul(dx, dx), pmul(dy, dy)), pmul(dz, dz));
    for (var element = lane; element < cart_rows * cart_cols; element += 64u)
    {
        let lj = cartesian_exponents(row_shell.z, element / cart_cols);
        let li = cartesian_exponents(col_shell.z, element % cart_cols);
        var sum = float2(0.0);
        for (var i = 0u; i < col_shell.y; i += 1u)
        {
            let pi = primitives[col_shell.x + i].exponent_coefficient;
            let ai = pi.xz;
            for (var j = 0u; j < row_shell.y; j += 1u)
            {
                let pj = primitives[row_shell.x + j].exponent_coefficient;
                let aj = pj.xz;
                let inv = pinv(padd(ai, aj));
                let estimate = pmul(pmul(pmul(ai, aj), r2), inv);
                if (estimate.x > params.intcut || (estimate.x == params.intcut && estimate.y > 0.0))
                {
                    continue;
                }
                let wi = -pmul(aj, inv);
                let wj = pmul(ai, inv);
                let mx = poverlap_1d(li.x, lj.x, pmul(dx, wi), pmul(dx, wj), inv);
                let my = poverlap_1d(li.y, lj.y, pmul(dy, wi), pmul(dy, wj), inv);
                let mz = poverlap_1d(li.z, lj.z, pmul(dz, wi), pmul(dz, wj), inv);
                let prefactor = pmul(pexp_negative(estimate), pmul(inv, psqrt(inv)));
                let scale = pmul(pmul(pi.yw, pj.yw),
                                 pmul(prefactor, float2(5.568327903747559, 9.308414661290954e-8)));
                sum = padd(sum, pmul(scale, pmul(pmul(mx, my), mz)));
            }
        }
        precise_overlap[element] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
}

float2 ptransform(uint l, uint row, uint col)
{
    let value = transform_coefficient(l, row, col);
    var low = 0.0;
    if (l == 2u)
    {
        if (abs(value) == 1.7320508)
        {
            low = sign(value) * 3.1087250107475484e-8;
        }
        if (abs(value) == 0.8660254)
        {
            low = sign(value) * 1.5543625053737742e-8;
        }
    }
    return float2(value, low);
}

float2 spherical_precise_overlap(uint4 row_shell, uint4 col_shell, uint element)
{
    let rows = cartesian_count(row_shell.z);
    let cols = cartesian_count(col_shell.z);
    let spherical_cols = spherical_count(col_shell.z);
    var sum = float2(0.0);
    for (var r = 0u; r < rows; r += 1u)
    {
        for (var c = 0u; c < cols; c += 1u)
        {
            let weight = pmul(ptransform(row_shell.z, element / spherical_cols, r),
                              ptransform(col_shell.z, element % spherical_cols, c));
            sum = padd(sum, pmul(weight, precise_overlap[r * cols + c]));
        }
    }
    return sum;
}

AoIntegral shift_image(AoIntegral value, float3 dr)
{
    let s = value.overlap_and_pad.x;
    let d = value.dipole.xyz;
    let diagonal = 2.0 * dr * d + dr * dr * s;
    let xy = dr.x * d.y + dr.y * d.x + dr.x * dr.y * s;
    let xz = dr.x * d.z + dr.z * d.x + dr.x * dr.z * s;
    let yz = dr.y * d.z + dr.z * d.y + dr.y * dr.z * s;
    let trace = 0.5 * (diagonal.x + diagonal.y + diagonal.z);
    return AoIntegral(value.overlap_and_pad, float4(d + dr * s, 0.0),
                      value.quadrupole0 + 1.5 * float4(diagonal.x, xy, xz, diagonal.y) -
                          float4(trace, 0.0, 0.0, trace),
                      value.quadrupole1 + float4(1.5 * yz, 1.5 * diagonal.z - trace, 0.0, 0.0));
}

AoIntegral sum_integral(AoIntegral a, AoIntegral b)
{
    return AoIntegral(a.overlap_and_pad + b.overlap_and_pad, a.dipole + b.dipole,
                      a.quadrupole0 + b.quadrupole0, a.quadrupole1 + b.quadrupole1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_multipole_h1_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let pair = group.x + group.y * 65535u;
    if (pair >= params.pair_count)
    {
        return;
    }
    let row_index = pair / params.shell_count;
    let col_index = pair % params.shell_count;
    // Canonical shell pair owns both directed AO rectangles, including self images.
    if (row_index > col_index)
    {
        return;
    }
    let row_shell = shells[row_index].offset_count_angular_reserved;
    let col_shell = shells[col_index].offset_count_angular_reserved;
    if (lane == 0u)
    {
        live_integral_tile =
            shell_has_integral_tile(ao_starts[row_index], ao_starts[col_index],
                                    spherical_count(row_shell.z), spherical_count(col_shell.z));
    }
    before_uniform_load();
    if (!uniform_load(live_integral_tile))
    {
        return;
    }

    let cols = spherical_count(col_shell.z);
    let live = lane < spherical_count(row_shell.z) * cols;
    let owner = col_shell.w * (col_shell.w + 1u) / 2u + row_shell.w;
    let range = uint2(periodic_ranges[2u * owner], periodic_ranges[2u * owner + 1u]);
    AoIntegral forward = (AoIntegral)0;
    AoIntegral reverse = (AoIntegral)0;
    var h1 = 0.0;
    var overlap_sum = float2(0.0);
    // Canonical order is fixed; no float atomics or global image intermediates.
    var word = range.x;
    var bits = 0u;
    while (true)
    {
        if (bits == 0u)
        {
            if (word >= range.y)
            {
                break;
            }
            bits = periodic_ranges[word];
            word += 1u;
            continue;
        }
        let image = 32u * (word - 1u - range.x) + uint(firstbitlow(bits));
        bits &= bits - 1u;
        let parts = periodic_displacement(row_shell.w, col_shell.w, image);
        let dr = parts[0] + parts[1];
        evaluate_shell_image(row_shell, col_shell, dr, lane);
        evaluate_precise_overlap(row_shell, col_shell, parts, lane);
        if (live)
        {
            var value = spherical_image(row_shell, col_shell, lane);
            let precise_overlap = spherical_precise_overlap(row_shell, col_shell, lane);
            overlap_sum = padd(overlap_sum, precise_overlap);
            value.overlap_and_pad.x = precise_overlap.x + precise_overlap.y;
            let shifted = shift_image(value, dr);
            forward = sum_integral(forward, value);
            reverse = sum_integral(reverse, shifted);
            // The released H1 worker contracts before the per-image origin is lost.
            h1 -= 0.5 * (dot(periodic_data[1u + col_shell.w].xyz, value.dipole.xyz) +
                         dot(periodic_data[1u + row_shell.w].xyz, shifted.dipole.xyz));
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (live)
    {
        let row = ao_starts[row_index] + lane / cols;
        let col = ao_starts[col_index] + lane % cols;
        let index = row * params.nao + col;
        forward.overlap_and_pad.x = overlap_sum.x + overlap_sum.y;
        reverse.overlap_and_pad.x = forward.overlap_and_pad.x;
        dense_overlap[index] = forward.overlap_and_pad.x;
        store_integral(row, col, forward);
        dense_h1[index] = h1;
        if (row_index != col_index)
        {
            let opposite = col * params.nao + row;
            dense_overlap[opposite] = forward.overlap_and_pad.x;
            store_integral(col, row, reverse);
            dense_h1[opposite] = h1;
        }
    }
}

// A zero directory entry is structurally screened. It has no writable payload.

uint integral_slot(uint row, uint col)
{
    if (dense_integrals_length() == params.nao * params.nao)
    {
        return row * params.nao + col;
    }
    let side = asuint(dense_integrals[0][0]);
    let tile = (row >> 4u) * side + (col >> 4u);
    let start = asuint(dense_integrals[1u + tile / 10u][tile % 10u]);
    if (start == 0u)
    {
        return 0xffffffffu;
    }
    return start + (row & 15u) * 16u + (col & 15u);
}

void store_integral(uint row, uint col, AoIntegral value)
{
    let slot = integral_slot(row, col);
    if (slot != 0xffffffffu)
    {
        dense_integrals[slot] = pack_integral(value);
    }
}

groupshared bool live_integral_tile;

bool shell_has_integral_tile(uint r, uint c, uint nr, uint nc)
{
    return integral_slot(r, c) != 0xffffffffu || integral_slot(r + nr - 1u, c) != 0xffffffffu ||
           integral_slot(r, c + nc - 1u) != 0xffffffffu ||
           integral_slot(r + nr - 1u, c + nc - 1u) != 0xffffffffu;
}
