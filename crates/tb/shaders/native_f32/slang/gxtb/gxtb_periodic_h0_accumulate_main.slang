typedef float3 Float3Array2[2];
typedef float2 Float2Array11[11];
typedef float FloatArray70[70];
typedef float FloatArray30[30];
// Image-complete Gamma-point g-xTB H0 producer. One workgroup owns one
// canonical atom pair, loops its lattice images on device, forms the H0-adapted
// Gaussian overlap, applies the released diatomic scaling, contracts EHT shell
// factors, and writes the resident dense H0 rectangle exactly once.

static const float SQRT_PI3_HI = 5.568327903747559;
static const float SQRT_PI3_LO = 9.308414661290954e-8;
static const uint MAX_CARTESIAN_VALUES = 100u;
static const uint MAX_DIATOMIC_DIMENSION = 16u;
static const uint MAX_DIATOMIC_VALUES = 256u;

static const FloatArray30 D_TRAFO = FloatArray30(
    0.0, 0.0, 0.0, 1.7320508, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7320508, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.7320508, 0.0, 0.8660254, -0.8660254, 0.0, 0.0, 0.0, 0.0);

static const FloatArray70 F_TRAFO = FloatArray70(
    0.0, -0.7905694, 0.0, 2.3717082, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 3.8729835, 0.0, -0.61237246, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0, 2.4494898, 0.0, 0.0, 0.0, 1.0,
    0.0, -1.5, 0.0, -1.5, 0.0, 0.0, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0, -0.61237246, 0.0, 2.4494898, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 1.9364917, 0.0, -1.9364917, 0.0, 0.0, 0.0, 0.7905694, 0.0, 0.0, 0.0, 0.0,
    -2.3717082, 0.0, 0.0, 0.0, 0.0);

static const Float2Array11 P_INV_FACTORIAL = Float2Array11(
    float2(1.0, 0.0), float2(1.0, 0.0), float2(0.5, 0.0), float2(0.1666666716337204, -4.967053879312289e-9),
    float2(0.0416666679084301, -1.2417634698280722e-9), float2(0.008333333767950535, -4.34617203337595e-10),
    float2(0.0013888889225199819, -3.3631094437103215e-11),
    float2(0.00019841270113829523, -2.725596874933456e-12),
    float2(2.4801587642286904e-5, -3.40699609366682e-13),
    float2(2.7557318844628753e-6, 3.793571224297229e-14),
    float2(2.755731998149713e-7, -7.575112209051195e-15));

struct PeriodicH0Params
{
    uint shell_count;
    uint owner_count;
    float intcut;
    uint nao;
};

struct GaussianShell
{
    // primitive offset, primitive count, angular momentum, atom index
    uint4 offset_count_angular_atom;
};

struct GaussianPrimitive
{
    // exponent high, coefficient high, exponent low, coefficient low
    float4 exponent_coefficient;
};

struct EhtShell
{
    // Base level high, CN coefficient high, base level low, radius.
    float4 level_cn;
    // Square root, linear, quadratic coefficients and CN coefficient low.
    float4 polynomial;
};

struct PeriodicH0Group
{
    // row shell start/count, column shell start/count
    uint4 shell_meta;
    // row AO start, column AO start, row AO dimension, column AO dimension
    uint4 ao_meta;
    // row atom, column atom, mirror flag, reserved
    uint4 atom_meta;
    // sigma, pi, delta, reserved
    float4 scales;
};

[[vk::binding(0, 0)]] ConstantBuffer<PeriodicH0Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<GaussianShell> shells;
[[vk::binding(2, 0)]] StructuredBuffer<GaussianPrimitive> primitives;
[[vk::binding(3, 0)]] StructuredBuffer<EhtShell> eht_shells;
[[vk::binding(4, 0)]] StructuredBuffer<PeriodicH0Group> grid;
// Four vec4 rows per owner; row r stores hscale(r, s/p/d/f).
[[vk::binding(5, 0)]] StructuredBuffer<float4> hscale_rows;
// Shared periodic geometry packing used by the multipole/H1 producer.
[[vk::binding(6, 0)]] StructuredBuffer<float4> periodic_data;
[[vk::binding(7, 0)]] StructuredBuffer<uint> periodic_ranges;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> dense_h_eht;
struct MembershipParams
{
    uint4 counts;
    float4 bounds;
};

[[vk::binding(9, 0)]] ConstantBuffer<MembershipParams> membership;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> membership_words;
[[vk::binding(11, 0)]] StructuredBuffer<float4> finite_bounds;

groupshared float2 precise_overlap[100];
groupshared float h0_transform[256];
groupshared float h0_raw[256];
groupshared float h0_stage0[256];
groupshared float h0_stage1[256];
groupshared float h0_accum[256];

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

float pround(float x)
{
    return asfloat(asuint(x) ^ asuint(periodic_data[0].z));
}

#include "common/periodic_twofold.slang"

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

#include "common/periodic_geometry.slang"

bool less_than(float2 left, float2 right)
{
    return left.x < right.x || (left.x == right.x && left.y < right.y);
}

// Both bases use image zero. Their ranges share one immutable image bit.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_image_membership_main(uint3 id : SV_DispatchThreadID, uint3 grid_size : NUM_WORKGROUPS)
{
    let nat = membership.counts.x;
    let index = id.x + grid_size.x * 64u * id.y;
    let first = index / nat;
    let second = index % nat;
    if (first >= nat || second > first)
    {
        return;
    }
    let owner = first * (first + 1u) / 2u + second;
    let owners = membership.counts.y;
    let start = 4u * owners;
    if (owner == 0u)
    {
        membership_words[start] = 1u;
    }
    let delta = periodic_displacement(second, first, 0u);
    let dx = psum(delta[0].x, delta[1].x);
    let dy = psum(delta[0].y, delta[1].y);
    let dz = psum(delta[0].z, delta[1].z);
    let distance = padd(padd(pmul(dx, dx), pmul(dy, dy)), pmul(dz, dz));
    for (var role = 0u; role < 2u; role++)
    {
        let limits = finite_bounds[role];
        let active = first == second ? role == 0u :
            !less_than(distance, limits.zw) && !less_than(limits.xy, distance);
        let slot = 2u * (owner + role * owners);
        membership_words[slot] = start;
        membership_words[slot + 1u] = start + select(active, 1u, 0u);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_image_membership_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                         uint lane : SV_GroupIndex)
{
    let nat = membership.counts.x;
    let index = group.x + grid.x * group.y;
    let first = index / nat;
    let second = index % nat;
    if (first >= nat || second > first)
    {
        return;
    }
    let owner = first * (first + 1u) / 2u + second;
    let start = membership.counts.w + owner * membership.counts.z;
    if (lane == 0u)
    {
        membership_words[2u * owner] = start;
        membership_words[2u * owner + 1u] = start + membership.counts.z;
    }
    for (var word = lane; word < membership.counts.z; word += 64u)
    {
        var bits = 0u;
        let first_image = 32u * word;
        let remaining = min(32u, membership.counts.y - first_image);
        for (var bit = 0u; bit < remaining; bit++)
        {
            let image = first_image + bit;
            let delta = periodic_displacement(second, first, image);
            let dx = psum(delta[0].x, delta[1].x);
            let dy = psum(delta[0].y, delta[1].y);
            let dz = psum(delta[0].z, delta[1].z);
            let distance = padd(padd(pmul(dx, dx), pmul(dy, dy)), pmul(dz, dz));
            if ((first == second && image == 0u) ||
                (!less_than(distance, membership.bounds.zw) && !less_than(membership.bounds.xy, distance)))
            {
                bits |= 1u << bit;
            }
        }
        membership_words[start + word] = bits;
    }
}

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
                let scale = pmul(pmul(pi.yw, pj.yw), pmul(prefactor, float2(SQRT_PI3_HI, SQRT_PI3_LO)));
                sum = padd(sum, pmul(scale, pmul(pmul(mx, my), mz)));
            }
        }
        precise_overlap[element] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
}

float2 ptransform(uint angular, uint row, uint col)
{
    let value = transform_coefficient(angular, row, col);
    var low = 0.0;
    if (angular == 2u)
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
    let cart_rows = cartesian_count(row_shell.z);
    let cart_cols = cartesian_count(col_shell.z);
    let spherical_cols = spherical_count(col_shell.z);
    var sum = float2(0.0);
    for (var row = 0u; row < cart_rows; row += 1u)
    {
        for (var col = 0u; col < cart_cols; col += 1u)
        {
            let weight = pmul(ptransform(row_shell.z, element / spherical_cols, row),
                              ptransform(col_shell.z, element % spherical_cols, col));
            sum = padd(sum, pmul(weight, precise_overlap[row * cart_cols + col]));
        }
    }
    return sum;
}

uint transform_index(uint row, uint col)
{
    return row * MAX_DIATOMIC_DIMENSION + col;
}

void set_h0_transform(uint row, uint col, float value)
{
    h0_transform[transform_index(row, col)] = value;
}

void build_gxtb_ordered_transform(uint shell_count, float3 displacement)
{
    set_h0_transform(0u, 0u, 1.0);
    if (shell_count == 1u)
    {
        return;
    }
    let length = sqrt(dot(displacement, displacement));
    let normalized = displacement / length;
    var cost = normalized.z;
    var sint = 0.0;
    var cosp = 1.0;
    var sinp = 0.0;
    if (displacement.x == 0.0 && displacement.y == 0.0)
    {
        cost = sign(displacement.z);
    }
    else if (abs(cost) == 1.0)
    {
        sint = 0.0;
        cosp = 1.0;
        sinp = 0.0;
    }
    else if (abs(cost) == 0.0)
    {
        sint = 1.0;
        cosp = normalized.x;
        sinp = normalized.y;
    }
    else
    {
        sint = sqrt(fma(normalized.x, normalized.x, normalized.y * normalized.y));
        cosp = normalized.x / sint;
        sinp = normalized.y / sint;
    }

    set_h0_transform(3u, 2u, sint * cosp);
    set_h0_transform(1u, 2u, sint * sinp);
    set_h0_transform(2u, 2u, cost);
    set_h0_transform(3u, 3u, cost * cosp);
    set_h0_transform(1u, 3u, cost * sinp);
    set_h0_transform(2u, 3u, -sint);
    set_h0_transform(3u, 1u, -sinp);
    set_h0_transform(1u, 1u, cosp);

    if (shell_count >= 3u)
    {
        let cos2t = cost * cost - sint * sint;
        let sin2t = 2.0 * sint * cost;
        let cos2p = cosp * cosp - sinp * sinp;
        let sin2p = 2.0 * sinp * cosp;
        let sqrt3 = sqrt(3.0);
        let dxy = 4u;
        let dyz = 5u;
        let dz2 = 6u;
        let dxz = 7u;
        let dx2y2 = 8u;
        set_h0_transform(dz2, dz2, 0.5 * (3.0 * cost * cost - 1.0));
        set_h0_transform(dxz, dz2, 0.5 * sqrt3 * sin2t * cosp);
        set_h0_transform(dyz, dz2, 0.5 * sqrt3 * sin2t * sinp);
        set_h0_transform(dx2y2, dz2, 0.5 * sqrt3 * sint * sint * cos2p);
        set_h0_transform(dxy, dz2, 0.5 * sqrt3 * sint * sint * sin2p);
        set_h0_transform(dz2, dxz, -0.5 * sqrt3 * sin2t);
        set_h0_transform(dxz, dxz, cos2t * cosp);
        set_h0_transform(dyz, dxz, cos2t * sinp);
        set_h0_transform(dx2y2, dxz, 0.5 * sin2t * cos2p);
        set_h0_transform(dxy, dxz, 0.5 * sin2t * sin2p);
        set_h0_transform(dxz, dyz, -cost * sinp);
        set_h0_transform(dyz, dyz, cost * cosp);
        set_h0_transform(dx2y2, dyz, -sint * sin2p);
        set_h0_transform(dxy, dyz, sint * cos2p);
        set_h0_transform(dz2, dx2y2, 0.5 * sqrt3 * sint * sint);
        set_h0_transform(dxz, dx2y2, -0.5 * sin2t * cosp);
        set_h0_transform(dyz, dx2y2, -0.5 * sin2t * sinp);
        set_h0_transform(dx2y2, dx2y2, 0.5 * (1.0 + cost * cost) * cos2p);
        set_h0_transform(dxy, dx2y2, 0.5 * (1.0 + cost * cost) * sin2p);
        set_h0_transform(dxz, dxy, sint * sinp);
        set_h0_transform(dyz, dxy, -sint * cosp);
        set_h0_transform(dx2y2, dxy, -cost * sin2p);
        set_h0_transform(dxy, dxy, cost * cos2p);
    }
    if (shell_count >= 4u)
    {
        for (var harmonic = 9u; harmonic < 16u; harmonic += 1u)
        {
            set_h0_transform(harmonic, harmonic, 1.0);
        }
    }
    if (shell_count >= 3u)
    {
        let dimension = shell_count * shell_count;
        for (var row = 0u; row < dimension; row += 1u)
        {
            let lhs = transform_index(row, 4u);
            let rhs = transform_index(row, 8u);
            let temporary = h0_transform[lhs];
            h0_transform[lhs] = h0_transform[rhs];
            h0_transform[rhs] = temporary;
        }
    }
}

float diatomic_element_scale(uint row, uint col, uint row_shell_count, uint col_shell_count, float3 scales)
{
    let sigma = (row == 0u && col == 0u) || (row_shell_count > 1u && row == 2u && col == 0u) ||
                (col_shell_count > 1u && row == 0u && col == 2u) ||
                (row_shell_count > 1u && col_shell_count > 1u && row == 2u && col == 2u) ||
                (row_shell_count > 2u && col_shell_count > 1u && row == 6u && col == 2u) ||
                (row_shell_count > 1u && col_shell_count > 2u && row == 2u && col == 6u) ||
                (row_shell_count > 2u && row == 6u && col == 0u) ||
                (col_shell_count > 2u && col == 6u && row == 0u) ||
                (row_shell_count > 2u && col_shell_count > 2u && row == 6u && col == 6u);
    if (sigma)
    {
        return scales.x;
    }
    let pi = (row_shell_count > 1u && col_shell_count > 1u &&
              ((row == 3u && col == 3u) || (row == 1u && col == 1u))) ||
             (row_shell_count > 2u && col_shell_count > 1u &&
              ((row == 7u && col == 3u) || (row == 5u && col == 1u))) ||
             (row_shell_count > 1u && col_shell_count > 2u &&
              ((row == 3u && col == 7u) || (row == 1u && col == 5u))) ||
             (row_shell_count > 2u && col_shell_count > 2u &&
              ((row == 7u && col == 7u) || (row == 5u && col == 5u)));
    if (pi)
    {
        return scales.y;
    }
    let delta = row_shell_count > 2u && col_shell_count > 2u &&
                ((row == 8u && col == 8u) || (row == 4u && col == 4u));
    return select(delta, scales.z, 1.0);
}

uint local_shell_from_ao(uint index)
{
    if (index == 0u)
    {
        return 0u;
    }
    if (index < 4u)
    {
        return 1u;
    }
    if (index < 9u)
    {
        return 2u;
    }
    return 3u;
}

float shell_polynomial(EhtShell shell, float distance, float radius_sum)
{
    let scaled_distance = max(distance / max(radius_sum, 1.0e-12), 0.0);
    return 1.0 + shell.polynomial.x * sqrt(scaled_distance) + shell.polynomial.y * scaled_distance +
           shell.polynomial.z * distance * scaled_distance;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_h0_accumulate_main(uint3 workgroup_id : SV_GroupID, uint lane : SV_GroupIndex)
{
    let owner = workgroup_id.x + workgroup_id.y * 65535u;
    if (owner >= params.owner_count)
    {
        return;
    }
    let group = grid[owner];
    let row_shell_start = group.shell_meta.x;
    let row_shell_count = group.shell_meta.y;
    let col_shell_start = group.shell_meta.z;
    let col_shell_count = group.shell_meta.w;
    let row_dimension = group.ao_meta.z;
    let col_dimension = group.ao_meta.w;
    let element_count = row_dimension * col_dimension;
    let position_start = 1u + uint(periodic_data[0].x);
    let row_position = position_start + 2u * group.atom_meta.x;
    let col_position = position_start + 2u * group.atom_meta.y;
    let row_cn = periodic_data[row_position].w;
    let col_cn = periodic_data[col_position].w;
    let slot = 2u * (owner + group.atom_meta.w);
    let range = uint2(periodic_ranges[slot], periodic_ranges[slot + 1u]);
    for (var element = lane; element < element_count; element += 64u)
    {
        h0_accum[element] = 0.0;
    }
    GroupMemoryBarrierWithGroupSync();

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
        let parts = periodic_displacement(group.atom_meta.x, group.atom_meta.y, image);
        let displacement = parts[0] + parts[1];
        if (dot(displacement, displacement) == 0.0)
        {
            continue;
        }

        for (var clear = lane; clear < MAX_DIATOMIC_VALUES; clear += 64u)
        {
            h0_transform[clear] = 0.0;
            h0_raw[clear] = 0.0;
            h0_stage0[clear] = 0.0;
            h0_stage1[clear] = 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        for (var local_row = 0u; local_row < row_shell_count; local_row += 1u)
        {
            let row_shell = shells[row_shell_start + local_row].offset_count_angular_atom;
            for (var local_col = 0u; local_col < col_shell_count; local_col += 1u)
            {
                let col_shell = shells[col_shell_start + local_col].offset_count_angular_atom;
                evaluate_precise_overlap(row_shell, col_shell, parts, lane);
                let spherical_cols = spherical_count(col_shell.z);
                let shell_values = spherical_count(row_shell.z) * spherical_cols;
                if (lane < shell_values)
                {
                    let row = local_row * local_row + lane / spherical_cols;
                    let col = local_col * local_col + lane % spherical_cols;
                    let value = spherical_precise_overlap(row_shell, col_shell, lane);
                    h0_raw[row * col_dimension + col] = value.x + value.y;
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }

        if (lane == 0u)
        {
            build_gxtb_ordered_transform(max(row_shell_count, col_shell_count), displacement);
        }
        GroupMemoryBarrierWithGroupSync();

        for (var element = lane; element < element_count; element += 64u)
        {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var sum = 0.0;
            for (var depth = 0u; depth < row_dimension; depth += 1u)
            {
                sum = fma(h0_transform[transform_index(depth, row)], h0_raw[depth * col_dimension + col],
                          sum);
            }
            h0_stage0[element] = sum;
        }
        GroupMemoryBarrierWithGroupSync();

        for (var element = lane; element < element_count; element += 64u)
        {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var sum = 0.0;
            for (var depth = 0u; depth < col_dimension; depth += 1u)
            {
                sum = fma(h0_stage0[row * col_dimension + depth], h0_transform[transform_index(depth, col)],
                          sum);
            }
            h0_stage1[element] =
                sum * diatomic_element_scale(row, col, row_shell_count, col_shell_count, group.scales.xyz);
        }
        GroupMemoryBarrierWithGroupSync();

        for (var element = lane; element < element_count; element += 64u)
        {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var sum = 0.0;
            for (var depth = 0u; depth < row_dimension; depth += 1u)
            {
                sum = fma(h0_transform[transform_index(row, depth)], h0_stage1[depth * col_dimension + col],
                          sum);
            }
            h0_stage0[element] = sum;
        }
        GroupMemoryBarrierWithGroupSync();

        let distance = sqrt(dot(displacement, displacement));
        for (var element = lane; element < element_count; element += 64u)
        {
            let row = element / col_dimension;
            let col = element - row * col_dimension;
            var scaled_overlap = 0.0;
            for (var depth = 0u; depth < col_dimension; depth += 1u)
            {
                scaled_overlap = fma(h0_stage0[row * col_dimension + depth],
                                     h0_transform[transform_index(col, depth)], scaled_overlap);
            }
            let local_row = local_shell_from_ao(row);
            let local_col = local_shell_from_ao(col);
            let shell_row = eht_shells[row_shell_start + local_row];
            let shell_col = eht_shells[col_shell_start + local_col];
            let radius_sum = shell_row.level_cn.w + shell_col.level_cn.w;
            let polynomial = shell_polynomial(shell_row, distance, radius_sum) *
                             shell_polynomial(shell_col, distance, radius_sum);
            let level_row = shell_row.level_cn.x - shell_row.level_cn.y * row_cn;
            let level_col = shell_col.level_cn.x - shell_col.level_cn.y * col_cn;
            let hscale = hscale_rows[select(group.atom_meta.w == 0u, owner * 4u, 0u) + local_row][local_col];
            h0_accum[element] += scaled_overlap * (0.5 * (level_row + level_col) * hscale * polynomial);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (var element = lane; element < element_count; element += 64u)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        let global_row = group.ao_meta.x + row;
        let global_col = group.ao_meta.y + col;
        var value = h0_accum[element];
        if (global_row == global_col)
        {
            let shell = eht_shells[row_shell_start + local_shell_from_ao(row)];
            let coefficient = float2(shell.level_cn.y, shell.polynomial.w);
            let cn = float2(row_cn, periodic_data[row_position + 1u].w);
            let level = padd(shell.level_cn.xz, -pmul(coefficient, cn));
            value += pround(level.x + level.y);
        }
        dense_h_eht[global_row * params.nao + global_col] = value;
        if (group.atom_meta.z != 0u)
        {
            dense_h_eht[global_col * params.nao + global_row] = value;
        }
    }
}
