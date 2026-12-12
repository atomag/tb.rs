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
[[vk::binding(1, 0)]] StructuredBuffer<float> sandwiched_density_terms;
[[vk::binding(2, 0)]] StructuredBuffer<float> source_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(4, 0)]] StructuredBuffer<float4> onsite_vectors;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> kfock;

float raw_value(uint row, uint col)
{
    let i = row * params.n + col;
    var v = sandwiched_density_terms[i] + source_overlap[i] + 0.5 * onsite_vectors[row].y * overlap[i];
    if (row == col)
    {
        v = v + 0.25 * onsite_vectors[row].z;
    }
    return v;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_finalize_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if (index >= square)
    {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    if (row == col)
    {
        kfock[index] = -0.5 * params.spin_scale * raw_value(row, col);
    }
    else
    {
        kfock[index] = -0.25 * params.spin_scale * (raw_value(row, col) + raw_value(col, row));
    }
}
