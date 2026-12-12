// 0.5 Tr(K o P), with high/low output kept through the host f64 energy boundary.
// TwoSum and FMA product residual: Ogita, Rump, Oishi, DOI 10.1137/030601818.
struct KfockParams
{
    uint n;
    uint shell_count;
    uint atom_count;
    uint nspin;
    float spin_scale;
    float r0;
    float r1;
    float r2;
};

[[vk::binding(0, 0)]] ConstantBuffer<KfockParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> fock;
[[vk::binding(2, 0)]] StructuredBuffer<float> density;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> energy;
groupshared float2 partial[256];

// The host supplies r0=0. A uniform-dependent bit operation materializes each
// rounding boundary; Metal fast-math otherwise cancels the error-free transform.

float rounded(float value)
{
    return asfloat(asuint(value) ^ asuint(params.r0));
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return float2(sum, rounded(a_error + b_error));
}

float2 add_pair(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_kfock_energy_pair_main(uint3 local_id : SV_GroupThreadID)
{
    let lane = local_id.x;
    let square = params.n * params.n;
    var value = float2(0.0);
    for (var index = lane; index < square; index = index + 256u)
    {
        let left = 0.5 * fock[index];
        let right = density[index];
        let product = rounded(left * right);
        value = add_pair(value, float2(product, fma(left, right, -product)));
    }
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 128u; stride > 0u; stride = stride / 2u)
    {
        if (lane < stride)
        {
            partial[lane] = add_pair(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        var result = partial[0];
        if (params.r1 != 0.0)
        {
            result = add_pair(float2(energy[0], energy[1]), result);
        }
        energy[0] = result.x;
        energy[1] = result.y;
    }
}
