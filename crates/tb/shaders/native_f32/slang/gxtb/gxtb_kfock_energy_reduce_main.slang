// Deterministic one-workgroup reduction of 0.5 * Tr(K o P).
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
groupshared float partial[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_kfock_energy_reduce_main(uint3 local_id : SV_GroupThreadID)
{
    let lane = local_id.x;
    let square = params.n * params.n;
    var value = 0.0;
    var index = lane;
    while (index < square)
    {
        value = fma(0.5 * fock[index], density[index], value);
        index = index + 256u;
    }
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    var stride = 128u;
    while (stride > 0u)
    {
        if (lane < stride)
        {
            partial[lane] = partial[lane] + partial[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
        stride = stride / 2u;
    }
    if (lane == 0u)
    {
        energy[0] = partial[0];
    }
}
