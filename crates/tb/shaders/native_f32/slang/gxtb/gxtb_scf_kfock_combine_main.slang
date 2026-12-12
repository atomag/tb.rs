// Combine the resident base Fock with the released raw KFOCK AO cache and
// its shell-potential lowering. The output is the complete restricted Fock.

struct KfockParams
{
    uint n;
    uint shell_count;
    uint atom_count;
    uint nspin;
    float spin_scale;
    float reserved0;
    float reserved1;
    float reserved2;
};

[[vk::binding(0, 0)]] ConstantBuffer<KfockParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> base_fock;
[[vk::binding(2, 0)]] StructuredBuffer<float> raw_kfock;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap;
[[vk::binding(4, 0)]] StructuredBuffer<uint> ao_to_shell;
[[vk::binding(5, 0)]] StructuredBuffer<float> scalar_response;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> combined_fock;

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_scf_kfock_combine_main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if (index >= square)
    {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    // Match the established host upper-triangle canonicalizer before DIIS.
    // Both output entries use the same physical input and operation order.
    let canonical_row = min(row, col);
    let canonical_col = max(row, col);
    let canonical_index = canonical_row * params.n + canonical_col;
    let row_shell = ao_to_shell[canonical_row];
    let col_shell = ao_to_shell[canonical_col];
    let lowering =
        0.5 * overlap[canonical_index] * (scalar_response[row_shell] + scalar_response[col_shell]);
    combined_fock[index] = base_fock[canonical_index] + raw_kfock[canonical_index] - lowering;
}
