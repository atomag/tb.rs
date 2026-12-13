// SPDX-License-Identifier: LGPL-3.0-or-later
typedef float2 Float2Array5[5];
typedef float FloatArray70[70];
typedef float FloatArray30[30];
// Source: integral/multipole_grad.rs and gxtb_multipole_shell_pair_main.wgsl.
// Exact Gaussian raising/lowering derivative; no finite differences or CPU dI.
// Both center-local origins are evaluated. The derivative is with respect to the
// column center i at fixed row j, including motion of the column-local operator.
// Encode Cartesian then spherical passes. Bounded tiles are selected by offsets;
// no tensor dimension proportional to 3*nat is created.
// Jet = value, d/dR_i xyz, d/dqeff_i, d/dqeff_j, padding. Size 32 B.
// Channels: S,Di(x,y,z),Qi(xx,xy,yy,xz,yz,zz),Dj,Qj. Q is traceless in spherical output.
struct Jet
{
    float4 g;
    float4 q;
};

struct Params
{
    uint4 counts;
    float4 values;
    float4 cell0;
    float4 cell1;
    float4 cell2;
}; // pair,shell,atom,primitive; intcut,cart stride,spherical stride,role
struct Shell
{
    uint4 indices;
}; // owner,primitive offset/count,angular
struct Pair
{
    uint4 info;
    int4 image_scale;
}; // row shell,column shell,mode,multiplicity bits; image xyz,hscale bits
[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(2, 0)]] StructuredBuffer<Shell> shells;
[[vk::binding(3,
              0)]] StructuredBuffer<float4> primitives; // exponent,coefficient,dc/dqeff,0 (device-prepared)
[[vk::binding(4, 0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(5, 0)]] RWStructuredBuffer<Jet> cartesian;
[[vk::binding(6, 0)]] RWStructuredBuffer<Jet> spherical;
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint cartesian_length()
{
    uint count, stride;
    cartesian.GetDimensions(count, stride);
    return count;
}

uint pairs_length()
{
    uint count, stride;
    pairs.GetDimensions(count, stride);
    return count;
}

uint positions_length()
{
    uint count, stride;
    positions.GetDimensions(count, stride);
    return count;
}

uint primitives_length()
{
    uint count, stride;
    primitives.GetDimensions(count, stride);
    return count;
}

uint shells_length()
{
    uint count, stride;
    shells.GetDimensions(count, stride);
    return count;
}

uint spherical_length()
{
    uint count, stride;
    spherical.GetDimensions(count, stride);
    return count;
}

static const FloatArray30 D_TRAFO = FloatArray30(
    0.0, 0.0, 0.0, 1.7320508, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7320508, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.7320508, 0.0, 0.8660254, -0.8660254, 0.0, 0.0, 0.0, 0.0);
static const FloatArray70 F_TRAFO =
    FloatArray70(0.0, -0.7905694, 0.0, 2.3717082, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0, 0.0, 3.8729835, 0.0, -0.61237246, 0.0, -0.61237246, 0.0, 0.0, 0.0, 0.0,
                 2.4494898, 0.0, 0.0, 0.0, 1.0, 0.0, -1.5, 0.0, -1.5, 0.0, 0.0, 0.0, -0.61237246, 0.0, 0.0,
                 0.0, 0.0, -0.61237246, 0.0, 2.4494898, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9364917, 0.0,
                 -1.9364917, 0.0, 0.0, 0.0, 0.7905694, 0.0, 0.0, 0.0, 0.0, -2.3717082, 0.0, 0.0, 0.0, 0.0);

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

uint ncart(uint l)
{
    return (l + 1u) * (l + 2u) / 2u;
}

uint nsph(uint l)
{
    return 2u * l + 1u;
}

uint3 powers(uint l, uint i)
{
    if (l == 0u)
    {
        return uint3(0u);
    }
    if (l == 1u)
    {
        if (i == 0u)
        {
            return uint3(0u, 1u, 0u);
        }
        if (i == 1u)
        {
            return uint3(0u, 0u, 1u);
        }
        return uint3(1u, 0u, 0u);
    }
    if (l == 2u)
    {
        switch (i)
        {
        case 0u: {
            return uint3(2u, 0u, 0u);
        }
        case 1u: {
            return uint3(0u, 2u, 0u);
        }
        case 2u: {
            return uint3(0u, 0u, 2u);
        }
        case 3u: {
            return uint3(1u, 1u, 0u);
        }
        case 4u: {
            return uint3(1u, 0u, 1u);
        }
        default: {
            return uint3(0u, 1u, 1u);
        }
        }
    }
    switch (i)
    {
    case 0u: {
        return uint3(3u, 0u, 0u);
    }
    case 1u: {
        return uint3(0u, 3u, 0u);
    }
    case 2u: {
        return uint3(0u, 0u, 3u);
    }
    case 3u: {
        return uint3(2u, 1u, 0u);
    }
    case 4u: {
        return uint3(2u, 0u, 1u);
    }
    case 5u: {
        return uint3(1u, 2u, 0u);
    }
    case 6u: {
        return uint3(0u, 2u, 1u);
    }
    case 7u: {
        return uint3(1u, 0u, 2u);
    }
    case 8u: {
        return uint3(0u, 1u, 2u);
    }
    default: {
        return uint3(1u);
    }
    }
}

float transform(uint l, uint s, uint c)
{
    if (l < 2u)
    {
        return select(s == c, 1.0, 0.0);
    }
    if (l == 2u)
    {
        return D_TRAFO[s * 6u + c];
    }
    return F_TRAFO[s * 10u + c];
}

// Normalized Gaussian moment I(a,b): raise the column power, then the row.
// s/p/d/f plus a quadratic operator and one derivative require at most 7*6 values.
Float2Array5 axis_moments(uint li, uint lj, float r, float ai, float aj, uint order)
{
    let inverse = 1.0 / (ai + aj);
    let half = 0.5 * inverse;
    let pa = -r * aj * inverse;
    let pb = r * ai * inverse;
    float moments[42] = {};
    moments[0] = 1.0;
    for (var a = 1u; a <= li + 1u + order; a += 1u)
    {
        var v = pa * moments[(a - 1u) * 6u];
        if (a > 1u)
        {
            v += float(a - 1u) * half * moments[(a - 2u) * 6u];
        }
        moments[a * 6u] = v;
    }
    for (var b = 1u; b <= lj + order; b += 1u)
    {
        for (var a = 0u; a <= li + 1u + order; a += 1u)
        {
            var v = pb * moments[a * 6u + b - 1u];
            if (a > 0u)
            {
                v += float(a) * half * moments[(a - 1u) * 6u + b - 1u];
            }
            if (b > 1u)
            {
                v += float(b - 1u) * half * moments[a * 6u + b - 2u];
            }
            moments[a * 6u + b] = v;
        }
    }
    float2 values[5] = {};
    for (var channel = 0u; channel <= 2u * order; channel += 1u)
    {
        var a = li;
        var b = lj;
        if (channel <= 2u)
        {
            a += channel;
        }
        else
        {
            b += channel - 2u;
        }
        var derivative = 2.0 * ai * moments[(a + 1u) * 6u + b];
        if (a > 0u)
        {
            derivative -= float(a) * moments[(a - 1u) * 6u + b];
        }
        values[channel] = float2(moments[a * 6u + b], derivative);
    }
    return values;
}

uint3 moment_power(uint channel)
{
    let ch = select(channel >= 10u, channel - 9u, channel);
    if (ch == 0u)
    {
        return uint3(0u);
    }
    if (ch < 4u)
    {
        var v = uint3(0u);
        v[ch - 1u] = 1u;
        return v;
    }
    switch (ch)
    {
    case 4u: {
        return uint3(2u, 0u, 0u);
    }
    case 5u: {
        return uint3(1u, 1u, 0u);
    }
    case 6u: {
        return uint3(0u, 2u, 0u);
    }
    case 7u: {
        return uint3(1u, 0u, 1u);
    }
    case 8u: {
        return uint3(0u, 1u, 1u);
    }
    default: {
        return uint3(0u, 0u, 2u);
    }
    }
}

bool shell_valid(Shell s)
{
    return s.indices.w <= 3u && s.indices.x < params.counts.z && s.indices.z > 0u &&
           s.indices.y <= params.counts.w && s.indices.z <= params.counts.w - s.indices.y;
}

// Role zero is the full standalone integral. EHT and ACP consume only overlap.
uint channels()
{
    return select(params.values.w == 1.0 || params.values.w == 3.0, 1u, 19u);
}

bool skip_integral(uint flags)
{
    return flags == 0xffffffffu || (params.values.w == 1.0 && (flags & 1u) == 0u) ||
           (params.values.w == 2.0 && (flags & 18u) == 0u);
}

bool pair_valid(Pair pair, uint index)
{
    if (pair.info.x >= params.counts.y || pair.info.y >= params.counts.y)
    {
        return false;
    }
    let row = shells[pair.info.x];
    let col = shells[pair.info.y];
    if (!shell_valid(row) || !shell_valid(col))
    {
        return false;
    }
    let cart_stride = uint(params.values.y);
    let spherical_stride = uint(params.values.z);
    if (cart_stride == 0u || spherical_stride == 0u || index > 0xffffffffu / cart_stride ||
        index > 0xffffffffu / spherical_stride)
    {
        return false;
    }
    let cart_base = index * cart_stride;
    let spherical_base = index * spherical_stride;
    let cart_count = channels() * ncart(row.indices.w) * ncart(col.indices.w);
    let sph_count = channels() * nsph(row.indices.w) * nsph(col.indices.w);
    return cart_count <= cart_stride && sph_count <= spherical_stride &&
           cart_base <= cartesian_length() && spherical_base <= spherical_length() &&
           cart_count <= cartesian_length() - cart_base && sph_count <= spherical_length() - spherical_base;
}

bool layout_valid()
{
    return params.counts.x <= pairs_length() && params.counts.y <= shells_length() &&
           params.counts.z <= positions_length() && params.counts.w <= primitives_length() &&
           finite4(params.values) && params.values.x > 0.0 && params.values.y >= 1.0 &&
           params.values.z >= 1.0;
}

// The stride counts Jets. Each invocation owns all channels of one element.
uint2 integral_element(uint3 group, uint3 grid, uint lane, float stride)
{
    let block = group.x + group.y * grid.x;
    // Padding in the last grid row must not wrap back to the first pair.
    if (params.counts.x == 0u || block > 0xffffffffu / 64u)
    {
        return uint2(params.counts.x, 0u);
    }
    if (!layout_valid())
    {
        status[0].or (1u);
        return uint2(params.counts.x, 0u);
    }
    // Round up so that even a short stride reaches the skip and validity checks.
    let elements = 1u + (uint(stride) - 1u) / channels();
    let slot = block * 64u + lane;
    return uint2(slot / elements, slot % elements);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_integral_cartesian_packed_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                           uint lane : SV_GroupIndex)
{
    let task = integral_element(group, grid, lane, params.values.y);
    let index = task.x;
    let element = task.y;
    if (index >= params.counts.x)
    {
        return;
    }
    let pair = pairs[index];
    if (skip_integral(pair.info.z))
    {
        return;
    }
    if (!pair_valid(pair, index))
    {
        status[0].or (1u);
        return;
    }
    let sj = shells[pair.info.x];
    let si = shells[pair.info.y];
    let nj = ncart(sj.indices.w);
    let ni = ncart(si.indices.w);
    let width = channels();
    let order = select(width == 1u, 0u, 2u);
    let cart_base = index * uint(params.values.y);
    if (element < ni * nj)
    {
        var r = asfloat(pair.image_scale.xyz);
        if ((pair.info.z & 32u) == 0u)
        {
            let image = float3(pair.image_scale.xyz);
            r = positions[si.indices.x].xyz - positions[sj.indices.x].xyz - params.cell0.xyz * image.x -
                params.cell1.xyz * image.y - params.cell2.xyz * image.z;
        }
        if (!finite4(float4(r, params.values.x)) || params.values.x <= 0.0)
        {
            status[0].or (4u);
            for (var ch = 0u; ch < width; ch += 1u)
            {
                cartesian[cart_base + width * element + ch] = (Jet)0;
            }
            return;
        }
        let li = powers(si.indices.w, element % ni);
        let lj = powers(sj.indices.w, element / ni);
        Jet sums[19] = {};
        Jet errors[19] = {};
        for (var ip = 0u; ip < si.indices.z; ip += 1u)
        {
            let pi = primitives[si.indices.y + ip];
            for (var jp = 0u; jp < sj.indices.z; jp += 1u)
            {
                let pj = primitives[sj.indices.y + jp];
                if (!finite4(pi) || !finite4(pj) || pi.x <= 0.0 || pj.x <= 0.0)
                {
                    status[0].or (4u);
                    continue;
                }
                let p = pi.x + pj.x;
                let est = pi.x * pj.x / p * dot(r, r);
                if (est > params.values.x)
                {
                    continue;
                }
                let pre = 5.568327996831708 * exp(-est) / (p * sqrt(p));
                let cc = pre * pi.y * pj.y;
                let cq = pre * float4(pi.z * pj.y, pi.y * pj.z, 0.0, 0.0);
                let xm = axis_moments(li.x, lj.x, r.x, pi.x, pj.x, order);
                let ym = axis_moments(li.y, lj.y, r.y, pi.x, pj.x, order);
                let zm = axis_moments(li.z, lj.z, r.z, pi.x, pj.x, order);
                for (var ch = 0u; ch < width; ch += 1u)
                {
                    let power = moment_power(ch);
                    let row_origin = ch >= 10u;
                    let x = xm[power.x + select(row_origin && power.x > 0u, 2u, 0u)];
                    let y = ym[power.y + select(row_origin && power.y > 0u, 2u, 0u)];
                    let z = zm[power.z + select(row_origin && power.z > 0u, 2u, 0u)];
                    let value = float4(x.x * y.x * z.x, x.y * y.x * z.x, x.x * y.y * z.x, x.x * y.x * z.y);
                    let vg = cc * value - errors[ch].g;
                    let ng = sums[ch].g + vg;
                    errors[ch].g = (ng - sums[ch].g) - vg;
                    sums[ch].g = ng;
                    let vq = cq * value.x - errors[ch].q;
                    let nq = sums[ch].q + vq;
                    errors[ch].q = (nq - sums[ch].q) - vq;
                    sums[ch].q = nq;
                }
            }
        }
        for (var ch = 0u; ch < width; ch += 1u)
        {
            let v = Jet(sums[ch].g - errors[ch].g, sums[ch].q - errors[ch].q);
            if (!finite4(v.g) || !finite4(v.q))
            {
                status[0].or (8u);
                cartesian[cart_base + width * element + ch] = (Jet)0;
            }
            else
            {
                cartesian[cart_base + width * element + ch] = v;
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_integral_spherical_packed_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                           uint lane : SV_GroupIndex)
{
    let task = integral_element(group, grid, lane, params.values.z);
    let index = task.x;
    let element = task.y;
    if (index >= params.counts.x)
    {
        return;
    }
    let pair = pairs[index];
    if (skip_integral(pair.info.z))
    {
        return;
    }
    if (!pair_valid(pair, index))
    {
        status[0].or (1u);
        return;
    }
    let sj = shells[pair.info.x];
    let si = shells[pair.info.y];
    let nr = nsph(sj.indices.w);
    let nc = nsph(si.indices.w);
    let width = channels();
    let cart_base = index * uint(params.values.y);
    let spherical_base = index * uint(params.values.z);
    if (element < nr * nc)
    {
        Jet values[19] = {};
        for (var r = 0u; r < ncart(sj.indices.w); r += 1u)
        {
            let cr = transform(sj.indices.w, element / nc, r);
            if (cr == 0.0)
            {
                continue;
            }
            for (var c = 0u; c < ncart(si.indices.w); c += 1u)
            {
                let coeff = cr * transform(si.indices.w, element % nc, c);
                if (coeff == 0.0)
                {
                    continue;
                }
                for (var ch = 0u; ch < width; ch += 1u)
                {
                    let v = cartesian[cart_base + width * (r * ncart(si.indices.w) + c) + ch];
                    values[ch].g += coeff * v.g;
                    values[ch].q += coeff * v.q;
                }
            }
        }
        for (var origin = 0u; origin < 2u && width == 19u; origin += 1u)
        {
            let base = 4u + 9u * origin;
            let tr = Jet(values[base].g + values[base + 2u].g + values[base + 5u].g,
                         values[base].q + values[base + 2u].q + values[base + 5u].q);
            for (var ch = 0u; ch < 6u; ch += 1u)
            {
                values[base + ch].g *= 1.5;
                values[base + ch].q *= 1.5;
                if (ch == 0u || ch == 2u || ch == 5u)
                {
                    values[base + ch].g -= 0.5 * tr.g;
                    values[base + ch].q -= 0.5 * tr.q;
                }
            }
        }
        for (var ch = 0u; ch < width; ch += 1u)
        {
            let v = values[ch];
            if (!finite4(v.g) || !finite4(v.q))
            {
                status[0].or (8u);
            }
            spherical[spherical_base + width * element + ch] = v;
        }
    }
}
