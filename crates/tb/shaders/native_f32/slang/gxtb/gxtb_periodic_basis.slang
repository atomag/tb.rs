struct Terms
{
    float4 high;
    float4 low;
};

struct Atom
{
    float4 charge_cn;
    float4 k;
};

[[vk::binding(0, 0)]] ConstantBuffer<uint4> dims;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> shells;
[[vk::binding(3, 0)]] StructuredBuffer<uint2> templates;
[[vk::binding(4, 0)]] StructuredBuffer<Terms> grams;
[[vk::binding(5, 0)]] StructuredBuffer<Terms> raw;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> forward;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> response;
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> status;

float pround(float value)
{
    return asfloat(asuint(value) ^ dims.w);
}
#include "common/periodic_twofold.slang"

bool finite(float4 value)
{
    return all((asuint(value) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

[[vk::binding(9, 0)]] RWStructuredBuffer<Terms> normalized;
[[vk::binding(10, 0)]] RWStructuredBuffer<Terms> scaled;
[[vk::binding(11, 0)]] RWStructuredBuffer<Terms> moments;
[[vk::binding(12, 0)]] RWStructuredBuffer<float4> bounds;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint4> repulsion;

float2 radial_power(float2 x, uint l)
{
    var power = pmul(x, psqrt(x));
    for (var i = 0u; i < l; i++)
    {
        power = pmul(power, x);
    }
    return power;
}

float2 overlap_factor(uint l)
{
    let factor = float4(1.0, 0.5, 0.75, 1.875)[l];
    return pmul(float2(5.568328, 9.3084147e-8), float2(factor, 0.0));
}

float2 primitive_norm(float2 exponent, uint l)
{
    return psqrt(pmul(radial_power(2.0 * exponent, l), pinv(overlap_factor(l))));
}

float2 smaller(float2 a, float2 b)
{
    return select(a.x < b.x || (a.x == b.x && a.y < b.y), a, b);
}

// BasisSet::realspace_cutoff caps the radius at 40 Bohr. The lower bound
// is one binary64 spacing at the squared cutoff.
float4 support(float2 minimum, float cutoff)
{
    let square = smaller(float2(1600.0, 0.0), pmul(float2(2.0 * cutoff, 0.0), pinv(minimum)));
    var power = asuint(square.x) & 0x7f800000u;
    if (square.x == asfloat(power) && square.y < 0.0)
    {
        power -= 1u << 23u;
    }
    return float4(square, asfloat(power - (52u << 23u)), 0.0);
}

// Each invocation owns a disjoint species shell. Uniform exponent scaling
// cancels between primitive normalization and overlap in all three Gram terms.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_basis_templates_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= dims.x)
    {
        return;
    }
    if (index == 0u)
    {
        var minimum = float2(3.402823466e38, 0.0);
        var h0_minimum = minimum;
        for (var p = 0u; p < dims.y; p++)
        {
            let row = raw[p];
            let exponent = float2(row.high.x, row.low.x);
            minimum = smaller(minimum, exponent);
            h0_minimum = smaller(h0_minimum, pmul(exponent, float2(row.high.w, row.low.w)));
        }
        bounds[0] = support(minimum, asfloat(dims.z));
        bounds[1] = support(h0_minimum, asfloat(shells[0].w));
        let radius = asfloat(repulsion[1].xy);
        repulsion[1] = uint4(asuint(pmul(radius, radius)), 1u, 0u);
    }
    let shell = shells[index];
    let first = raw[shell.x];
    let scale = float2(first.high.w, first.low.w);
    let gain = psqrt(radial_power(scale, shell.z));
    let factor = overlap_factor(shell.z);
    var cc = float2(0.0);
    var cd = float2(0.0);
    var dd = float2(0.0);
    for (var i = shell.x; i < shell.x + shell.y; i++)
    {
        let row = raw[i];
        let a = float2(row.high.x, row.low.x);
        let base = float2(row.high.y, row.low.y);
        let charge = float2(row.high.z, row.low.z);
        let norm = primitive_norm(a, shell.z);
        let b = pmul(base, norm);
        let c = pmul(charge, norm);
        let x = pmul(a, scale);
        let y = pmul(b, gain);
        let z = pmul(c, gain);
        if (!(a.x > 0.0 && x.x > 0.0) || !finite(float4(b, c)) || !finite(float4(y, z)))
        {
            status[0].or (8u);
            return;
        }
        normalized[i] = Terms(float4(a.x, b.x, c.x, 0.0), float4(a.y, b.y, c.y, 0.0));
        scaled[i] = Terms(float4(x.x, y.x, z.x, 0.0), float4(x.y, y.y, z.y, 0.0));
        cc = padd(cc, pmul(base, base));
        cd = padd(cd, pmul(base, charge));
        dd = padd(dd, pmul(charge, charge));
        for (var j = shell.x; j < i; j++)
        {
            let prior = normalized[j];
            let sum = padd(a, float2(prior.high.x, prior.low.x));
            let overlap = pmul(factor, pinv(radial_power(sum, shell.z)));
            let u = float2(prior.high.y, prior.low.y);
            let v = float2(prior.high.z, prior.low.z);
            cc = padd(cc, pmul(pmul(2.0 * overlap, b), u));
            cd = padd(cd, pmul(overlap, padd(pmul(b, v), pmul(c, u))));
            dd = padd(dd, pmul(pmul(2.0 * overlap, c), v));
        }
    }
    moments[index] = Terms(float4(cc.x, cd.x, dd.x, 0.0), float4(cc.y, cd.y, dd.y, 0.0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_acp_templates_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= dims.x)
    {
        return;
    }
    let shell = shells[dims.y + index];
    let exponent = response[shell.x].xy;
    let norm = primitive_norm(exponent, shell.z);
    if (!(exponent.x > 0.0) || !finite(float4(exponent, norm)))
    {
        status[0].or (8u);
        return;
    }
    response[shell.x] = float4(exponent.x, norm.x, 0.0, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_basis_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= dims.x || status[0].load() != 0u)
    {
        return;
    }
    let shell = shells[index];
    let slot = templates[index];
    let atom = atoms[shell.w];
    let c = atom.charge_cn;
    let k = atom.k;
    var q = float2(c.w, 0.0);
    if (dims.y == 0u)
    {
        q.x = k.x * (c.x - k.y * c.x * c.x) + k.z * (sqrt(c.y + 1.0e-12) - 1.0e-6) + k.w * c.y * c.z;
    }
    let gram = grams[slot.y];
    let cc = float2(gram.high.x, gram.low.x);
    let cd = float2(gram.high.y, gram.low.y);
    let dd = float2(gram.high.z, gram.low.z);
    let slope = padd(cd, pmul(q, dd));
    let norm2 = padd(cc, pmul(q, padd(cd, slope)));
    if (!(norm2.x > 0.0))
    {
        status[0].or (8u);
        return;
    }
    let norm = pinv(psqrt(norm2));
    let dnorm = -pmul(norm, pmul(slope, pinv(norm2)));
    for (var offset = 0u; offset < shell.y; offset++)
    {
        let source = raw[slot.x + offset];
        let charge = float2(source.high.z, source.low.z);
        let coeff = padd(float2(source.high.y, source.low.y), pmul(q, charge));
        let value = pmul(norm, coeff);
        let deriv = padd(pmul(dnorm, coeff), pmul(norm, charge));
        if (!finite(float4(value, deriv)))
        {
            status[0].or (8u);
            return;
        }
        forward[shell.x + offset] = float4(source.high.x, value.x, source.low.x, value.y);
        response[shell.x + offset] = float4(source.high.x, value.x, deriv.x, 0.0);
    }
}
