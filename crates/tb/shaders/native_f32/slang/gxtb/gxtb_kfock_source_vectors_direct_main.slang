// Per-AO source vectors from P, S, and P*S for finite g-xTB KFOCK.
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
[[vk::binding(1, 0)]] StructuredBuffer<float> density;
[[vk::binding(2, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float> density_overlap;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> source_vectors;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_source_vectors_direct_main(uint3 gid : SV_DispatchThreadID)
{
    let col = gid.x;
    if (col >= params.n)
    {
        return;
    }
    var product_row_sum = 0.0;
    for (var row = 0u; row < params.n; row = row + 1u)
    {
        let index = row * params.n + col;
        product_row_sum = fma(density_overlap[index], overlap[index], product_row_sum);
    }
    source_vectors[col] = float4(density[col * params.n + col], density_overlap[col * params.n + col],
                                 product_row_sum, 0.0);
}
