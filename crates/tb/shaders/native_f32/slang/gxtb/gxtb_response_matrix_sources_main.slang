// Source ownership: final_derivatives.rs charge_xmat.plus(overlap adjoint).
// The accepted P and W remain read-only. Every source slot has one writer.
struct Params
{
    uint4 counts;   // nao, nsh, nat, source count
    uint4 offsets0; // P, W, scalar potential, dipole potential
    uint4 offsets1; // quadrupole potential, qsh, qsh^2, switched qsh
    uint4 offsets2; // qat, dipole, quadrupole, repulsion factor
    uint4 offsets3; // reserved repulsion CN, D4 factor, reserved D4 CN, zero mask
    float4 switch_values;
    uint4 magnetic_fields;
    uint4 magnetic_state;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> density;
[[vk::binding(2, 0)]] StructuredBuffer<float> weighted_density;
[[vk::binding(3, 0)]] StructuredBuffer<float2> overlap_adjoint;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> sources;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(6, 0)]] StructuredBuffer<float> beta_density;
[[vk::binding(7, 0)]] StructuredBuffer<float> beta_weighted;

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.offsets3.w);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return float2(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

bool finite(float2 value)
{
    return all((asuint(value) & uint2(0x7f800000u)) != uint2(0x7f800000u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_matrix_sources_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = gid.x + gid.y * grid.x * 64u;
    if (index >= params.counts.x * params.counts.x)
    {
        return;
    }
    var p = float2(density[index], 0.0);
    var energy_density = float2(weighted_density[index], 0.0);
    if (params.magnetic_fields.x != 0u)
    {
        let beta = beta_density[index];
        let magnet = two_sum(p.x, -beta);
        sources[params.magnetic_fields.x + index] = magnet;
        p = two_sum(p.x, beta);
        energy_density = two_sum(energy_density.x, beta_weighted[index]);
        if (!finite(magnet))
        {
            status[0].or (1u);
        }
    }
    let adjoint = overlap_adjoint[index];
    let hi = two_sum(energy_density.x, adjoint.x);
    let w = two_sum(hi.x, rounded(rounded(hi.y + energy_density.y) + adjoint.y));
    sources[params.offsets0.x + index] = p;
    sources[params.offsets0.y + index] = w;
    if (!finite(p) || !finite(w))
    {
        status[0].or (1u);
    }
}
