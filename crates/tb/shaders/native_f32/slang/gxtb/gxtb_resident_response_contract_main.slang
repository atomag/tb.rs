// Analytical geometry coefficients contracted with resident electronic sources.
// One workgroup owns one output row: no floating-point atomics or host reduction.
struct Params
{
    uint rows;
    uint accumulate;
    uint source_count;
    uint rounding_mask;
};

struct Term
{
    uint2 sources;
    float2 coefficient;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets;
[[vk::binding(2, 0)]] StructuredBuffer<Term> terms;
[[vk::binding(3, 0)]] StructuredBuffer<float2> sources;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> result;
groupshared float2 partial[64];

// Same opaque-zero rounding barriers as the maintained resident energy owner.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.rounding_mask);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return float2(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

float2 add_ds(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

float2 mul_scalar(float2 a, float b)
{
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + a.y * b));
}

float2 mul_ds(float2 a, float2 b)
{
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_resident_response_contract_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let row = group.x;
    if (row >= params.rows)
    {
        return;
    }
    var sum = float2(0.0);
    for (var index = offsets[row] + lane; index < offsets[row + 1u]; index += 64u)
    {
        let term = terms[index];
        sum =
            add_ds(sum, mul_ds(term.coefficient, mul_ds(sources[term.sources.x], sources[term.sources.y])));
    }
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    var stride = 32u;
    while (true)
    {
        if (stride == 0u)
        {
            break;
        }
        if (lane < stride)
        {
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
        stride /= 2u;
    }
    if (lane == 0u)
    {
        if (params.accumulate == 0u)
        {
            result[row] = partial[0];
        }
        else
        {
            result[row] = add_ds(result[row], partial[0]);
        }
    }
}
