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
    let q =
        float2(k.x * (c.x - k.y * c.x * c.x) + k.z * (sqrt(c.y + 1.0e-12) - 1.0e-6) + k.w * c.y * c.z, 0.0);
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
