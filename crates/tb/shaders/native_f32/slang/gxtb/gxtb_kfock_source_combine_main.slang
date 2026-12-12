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
[[vk::binding(1, 0)]] StructuredBuffer<float> overlap_density_terms;
[[vk::binding(2, 0)]] StructuredBuffer<float> overlap_product_source;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(4, 0)]] StructuredBuffer<float4> onsite_vectors;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> source_accumulator;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_source_combine_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if (index >= square)
    {
        return;
    }
    let col = index % params.n;
    source_accumulator[index] = overlap_density_terms[index] + 0.5 * overlap_product_source[index] +
                                0.25 * onsite_vectors[col].x * overlap[index];
}
