// Capture accepted electronic input on the device; never modify the SCF owners.
struct Params
{
    uint n;
    uint rounding_mask;
    float scale;
    uint reserved;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> density;
[[vk::binding(2, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> packed_density;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> packed_overlap;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_exchange_copy_main(uint3 gid : SV_DispatchThreadID)
{
    let i = gid.x;
    if (i >= params.n * params.n)
    {
        return;
    }
    let values = float2(density[i], overlap[i]);
    packed_density[i] = float2(values.x, 0.0);
    packed_overlap[i] = float2(values.y, 0.0);
    if (any((asuint(values) & uint2(0x7f800000u)) == uint2(0x7f800000u)))
    {
        status[0].or (4u);
    }
}
