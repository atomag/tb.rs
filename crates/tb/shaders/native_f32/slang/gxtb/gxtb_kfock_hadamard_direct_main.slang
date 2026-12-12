// Direct prepared-coefficient Hadamard clusters for finite g-xTB KFOCK.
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
[[vk::binding(2, 0)]] StructuredBuffer<float> density_overlap;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap_density_overlap;
[[vk::binding(4, 0)]] StructuredBuffer<float> invariant_scale;
[[vk::binding(5, 0)]] StructuredBuffer<float> local_correction_scale_fields;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> product_source;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> overlap_density_terms;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> sandwiched_density_terms;
[[vk::binding(9, 0)]] StructuredBuffer<float> onsite_lambda;
[[vk::binding(10, 0)]] StructuredBuffer<uint> ao_shell;
[[vk::binding(11, 0)]] StructuredBuffer<float2> shell_scales;

void apply_pair(uint index, uint reverse, uint coefficient, float2 scales)
{
    let invariant = invariant_scale[coefficient];
    product_source[index] = invariant * density[index];
    overlap_density_terms[index] =
        scales.x * density_overlap[reverse] + (0.5 * scales.y) * density_overlap[index];
    sandwiched_density_terms[index] = 0.5 * invariant * overlap_density_overlap[index];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_hadamard_direct_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if (index >= square)
    {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    apply_pair(index, col * params.n + row, index,
               float2(local_correction_scale_fields[index], onsite_lambda[index]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_kfock_hadamard_shell_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    if (index >= params.n * params.n)
    {
        return;
    }
    let row = index / params.n;
    let col = index % params.n;
    let coefficient = ao_shell[row] * params.shell_count + ao_shell[col];
    apply_pair(index, col * params.n + row, coefficient, shell_scales[coefficient]);
}
