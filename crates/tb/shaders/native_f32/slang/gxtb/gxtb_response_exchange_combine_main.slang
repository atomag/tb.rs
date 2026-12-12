// A = C + S*D. Each invocation updates its own element after the matrix pass.
struct Params
{
    uint n;
    uint rounding_mask;
    float scale;
    uint reserved;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> product;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> accumulator;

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

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_exchange_combine_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    if (i < params.n * params.n)
    {
        accumulator[i] = add_ds(accumulator[i], product[i]);
    }
}
