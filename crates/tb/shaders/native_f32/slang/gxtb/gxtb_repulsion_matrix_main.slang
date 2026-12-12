// Finite get_repulsion_matrix_.V boundary: symmetric off-diagonal writes,
// cutoff^2 exclusion and r^2 < 1e-12 exclusion. The pair kernel is unchanged.
// Released capture SHA256: 7c50156d6a8622d9908bedbe876400adc8365ae7e1a69dd01b3a5f4d5bbc0e33.
struct Params
{
    uint atom_count;
    uint pair_count;
    float cutoff_squared;
    float minimum_squared;
};

struct PairOutput
{
    float4 energy_charge;
    float4 kernel_data;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> pairs;
[[vk::binding(3, 0)]] StructuredBuffer<PairOutput> pair_output;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> matrix_value;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_repulsion_matrix_main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pair_count)
    {
        return;
    }
    let pair = pairs[id.x];
    let displacement = positions[pair.x].xyz - positions[pair.y].xyz;
    let r2 = dot(displacement, displacement);
    var value = 0.0;
    if (r2 >= params.minimum_squared && r2 <= params.cutoff_squared)
    {
        value = pair_output[id.x].kernel_data.x;
    }
    matrix_value[pair.x * params.atom_count + pair.y] = value;
    matrix_value[pair.y * params.atom_count + pair.x] = value;
}
