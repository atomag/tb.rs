// Row-major double-single matrix product. Tail lanes participate in every barrier.
struct Params
{
    uint n;
    uint rounding_mask;
    float scale;
    uint reserved;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> left;
[[vk::binding(2, 0)]] StructuredBuffer<float2> right;
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> output;
groupshared float2 tile_left[64];
groupshared float2 tile_right[64];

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
    return two_sum(product, rounded(fma(a.x, b, -product) + rounded(a.y * b)));
}

float2 mul_ds(float2 a, float2 b)
{
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_response_matmul_main(uint3 gid : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID)
{
    let row = gid.y;
    let col = gid.x;
    let lane = lid.y * 8u + lid.x;
    var sum = float2(0.0);
    for (var base = 0u; base < params.n; base += 8u)
    {
        var a = float2(0.0);
        var b = float2(0.0);
        if (row < params.n && base + lid.x < params.n)
        {
            a = left[row * params.n + base + lid.x];
        }
        if (col < params.n && base + lid.y < params.n)
        {
            b = right[(base + lid.y) * params.n + col];
        }
        tile_left[lane] = a;
        tile_right[lane] = b;
        GroupMemoryBarrierWithGroupSync();
        for (var k = 0u; k < 8u; k += 1u)
        {
            sum = add_ds(sum, mul_ds(tile_left[lid.y * 8u + k], tile_right[k * 8u + lid.x]));
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < params.n && col < params.n)
    {
        output[row * params.n + col] = sum;
    }
}
